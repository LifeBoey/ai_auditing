"""
Transcribe a directory of audio files with one ASR model and write a CSV:

    file_name,annotation
    5338-284437-0033.flac,I'LL LOOK IN THE GREAT BOOK FIRST

Phase 1 of a multi-model ROVER ensemble: call transcribe_audio_files() once per
model, each writing its own CSV. Every run scans the same directory in the same
sorted order, so the CSVs line up row-for-row (and can also be joined on
file_name, which matches the ground-truth CSVs like LibriSpeech_by_speaker.csv).

Audio comes from a local folder or an S3 / MinIO prefix: --audio-dir
s3://audio-datasets/nsc_test/ streams it from the bucket (see audio_source.py
for the endpoint and credential settings).

Models come from one of three places:

    --gateway URL --model NAME     a model in a model catalogue gateway (Concord's,
                                   or mock_gateway.py locally): each clip is sent to
                                   its OpenAI-style /v1/audio/transcriptions as a
                                   16 kHz mono WAV. NAME is the registered model id.
                                   --language is passed on (dropped if the model
                                   refuses it); --concurrency clips are in flight.
                                   ASR_GATEWAY sets the default gateway.
    --model http(s)://...          a model_server.py server (/predict, .npz batches)
    --model <HF id or folder>      a Hugging Face model run on this machine

--device, --fp16 and --chunk-length-s only affect local models.

Example (local, one model after another):

    from transcribe import transcribe_audio_files

    for name, model in [
        ("wav2vec2", "facebook/wav2vec2-base-960h"),
        ("whisper",  "openai/whisper-small"),
    ]:
        transcribe_audio_files(model, "LibriSpeech_by_speaker_flat",
                               f"transcripts/{name}.csv")

Text is written raw (no normalization); normalize at scoring/ROVER time.
"""

import gc
import io
import os
import sys
import csv
import argparse

import numpy as np
import requests

# PyTorch only: with TensorFlow + Keras 3 installed, transformers otherwise tries to
# import its TF model classes and fails ("Keras 3 ... not yet supported"). Set
# before transformers is imported (lazily, below), so it also covers translate.py
# and model_server.py, which import this module.
os.environ.setdefault("USE_TF", "0")

from audio_source import AUDIO_EXTS, list_audio  # noqa: E402
from audio_source import load_audio as _load_audio

TARGET_SR = 16000


def find_audio_files(audio_dir, extensions=AUDIO_EXTS, recursive=True):
    """
    Sorted list of audio files (audio_source.AudioFile, each with a .name) under a
    local folder or an s3://bucket/prefix (sorted for stable row order). Raises if
    none are found or two share a file name.
    """
    return list_audio(audio_dir, extensions, recursive, strict=True)


def load_audio(path, target_sr=TARGET_SR):
    """Read an audio file (local or s3://) as a mono float32 waveform at target_sr."""
    return _load_audio(path, target_sr)


# ---------------------------------------------------------------------------
# Model -> transcriber: a callable (list of waveforms, sampling_rate) -> texts.
# ---------------------------------------------------------------------------

def _api_transcriber(base_url, timeout=300):
    """POST batches to an app.py-style API (/predict taking an .npz batch)."""
    base_url = base_url.rstrip("/")
    resp = requests.get(f"{base_url}/health", timeout=10)
    resp.raise_for_status()

    def transcribe(audio_list, sampling_rate):
        buffer = io.BytesIO()
        arrays = {f"audio_{i}": np.asarray(a, dtype=np.float32)
                  for i, a in enumerate(audio_list)}
        np.savez(buffer, sampling_rate=np.int64(sampling_rate), **arrays)
        buffer.seek(0)
        resp = requests.post(
            f"{base_url}/predict",
            files={"file": ("batch.npz", buffer, "application/octet-stream")},
            timeout=timeout,
        )
        resp.raise_for_status()
        return resp.json()["predictions"]

    return transcribe


class GatewayError(RuntimeError):
    """The gateway refused or failed a request, with its message."""


def _gateway_message(resp):
    try:
        body = resp.json()
        err = body.get("error") if isinstance(body, dict) else None
        if isinstance(err, dict):
            return err.get("message") or str(err)
        return str(err or body.get("detail") or body)
    except ValueError:
        return resp.text[:300]


def _gateway_transcriber(gateway, model, language=None, concurrency=4, timeout=900,
                         retries=4):
    """
    Transcribe through a model catalogue gateway's OpenAI-style route, one clip per
    request (the catalogue's contract), `concurrency` at a time.

    The gateway starts a model on its first call and swaps GPU models one at a time,
    so the first request can take minutes: the read timeout is long, and timeouts,
    connection errors and 5xx answers are retried with a growing pause.
    """
    import time
    import soundfile as sf
    from concurrent.futures import ThreadPoolExecutor

    gateway = gateway.rstrip("/")
    if gateway.endswith("/v1"):
        gateway = gateway[:-3]
    try:
        info = requests.get(f"{gateway}/api/models/{model}", timeout=30)
    except requests.RequestException as e:
        raise GatewayError(f"Can't reach the model gateway at {gateway}: {e}") from e
    if info.status_code == 404:
        try:
            names = [m["id"] for m in requests.get(f"{gateway}/v1/models", timeout=30).json()["data"]]
        except Exception:  # noqa: BLE001
            names = []
        raise GatewayError(f"{model!r} is not registered in the gateway at {gateway}."
                           + (f" Registered: {', '.join(names)}." if names else ""))
    if info.ok:
        status = ((info.json() or {}).get("capabilities") or {}).get("status")
        if status == "failed":
            raise GatewayError(f"{model} failed the gateway's verification; see "
                               f"{gateway}/api/models/{model}.")
        if status and status != "verified":
            print(f"Note: {model} is {status!r} in the gateway, not verified.")
    state = {"language": language}

    def wav_bytes(audio, sampling_rate):
        buf = io.BytesIO()
        sf.write(buf, np.asarray(audio, dtype=np.float32), sampling_rate,
                 format="WAV", subtype="PCM_16")
        return buf.getvalue()

    def one(audio, sampling_rate):
        payload = wav_bytes(audio, sampling_rate)
        pause = 5
        for attempt in range(retries + 1):
            data = {"model": model, "response_format": "json"}
            if state["language"]:
                data["language"] = state["language"]
            try:
                resp = requests.post(f"{gateway}/v1/audio/transcriptions", data=data,
                                     files={"file": ("clip.wav", payload, "audio/wav")},
                                     timeout=(10, timeout))
            except (requests.ConnectionError, requests.Timeout) as e:
                if attempt == retries:
                    raise GatewayError(f"{model}: no answer from {gateway} after "
                                       f"{retries + 1} tries ({e}).") from e
                time.sleep(pause)
                pause *= 2
                continue
            if resp.status_code >= 500 or resp.status_code == 429:
                if attempt == retries:
                    raise GatewayError(f"{model}: the gateway failed ({resp.status_code}): "
                                       f"{_gateway_message(resp)}")
                time.sleep(pause)
                pause *= 2
                continue
            if resp.status_code >= 400:
                message = _gateway_message(resp)
                if state["language"] and "language" in message.lower():
                    print(f"Note: {model} refused language={state['language']!r} "
                          f"({message}); continuing without it.")
                    state["language"] = None
                    continue
                raise GatewayError(f"{model}: the gateway refused the request "
                                   f"({resp.status_code}): {message}")
            if "json" in resp.headers.get("content-type", ""):
                body = resp.json()
                return body.get("text", "") if isinstance(body, dict) else str(body)
            return resp.text
        raise GatewayError(f"{model}: gave up after {retries + 1} tries.")

    pool = ThreadPoolExecutor(max_workers=max(1, int(concurrency)))
    warmed = {"done": False}

    def transcribe(audio_list, sampling_rate):
        audio_list = list(audio_list)
        texts = []
        if not warmed["done"] and audio_list:   # one request first: it waits for the model to start
            print(f"Sending the first clip to {model} (the gateway may need to start it)...")
            texts.append(one(audio_list.pop(0), sampling_rate))
            warmed["done"] = True
        texts += list(pool.map(lambda a: one(a, sampling_rate), audio_list))
        return texts

    return transcribe


def _hf_transcriber(model, device=None, batch_size=8, pipeline_kwargs=None,
                    generate_kwargs=None, fp16=False):
    """Hugging Face ASR pipeline: works for wav2vec2, HuBERT, Whisper, etc."""
    import torch
    from transformers import pipeline

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            f"device={device!r} requested but torch cannot see a GPU "
            f"(torch {torch.__version__}). Check the Python environment."
        )
    pipeline_kwargs = dict(pipeline_kwargs or {})
    if fp16:
        pipeline_kwargs.setdefault("dtype", torch.float16)
    print(f"Loading {model} on {device}"
          + (f" ({torch.cuda.get_device_name(device)})" if str(device).startswith("cuda") else ""))
    pipe = pipeline(
        "automatic-speech-recognition",
        model=model,
        device=device,
        **pipeline_kwargs,
    )

    def transcribe(audio_list, sampling_rate):
        inputs = [{"raw": a, "sampling_rate": sampling_rate} for a in audio_list]
        call_kwargs = {"batch_size": batch_size}
        if generate_kwargs:
            call_kwargs["generate_kwargs"] = generate_kwargs
        return [out["text"] for out in pipe(inputs, **call_kwargs)]

    return transcribe


def _free_memory():
    """Drop unreferenced models and return cached GPU memory, if torch is loaded."""
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def build_transcriber(model, device=None, batch_size=8, pipeline_kwargs=None,
                      generate_kwargs=None, api_timeout=300, fp16=False, gateway=None,
                      concurrency=4):
    """
    Resolve the `model` argument into a transcriber callable:

        gateway given                -> that model in a catalogue gateway
        "http://..." / "https://..." -> model API (app.py contract)
        any other string / Path      -> HF Hub id or local model directory
        callable                     -> used as-is: fn(audio_list, sr) -> texts
    """
    if callable(model):
        return model
    model = str(model)
    if gateway:
        language = (generate_kwargs or {}).get("language")
        return _gateway_transcriber(gateway, model, language=language, concurrency=concurrency)
    if model.startswith(("http://", "https://")):
        return _api_transcriber(model, timeout=api_timeout)
    return _hf_transcriber(model, device=device, batch_size=batch_size,
                           pipeline_kwargs=pipeline_kwargs,
                           generate_kwargs=generate_kwargs, fp16=fp16)


def transcribe_audio_files(model, audio_dir, output_csv, batch_size=8,
                           device=None, recursive=True, extensions=AUDIO_EXTS,
                           target_sr=TARGET_SR, pipeline_kwargs=None,
                           generate_kwargs=None, api_timeout=300, fp16=False, gateway=None,
                           concurrency=4):
    """
    Transcribe every audio file under audio_dir with one model and write
    output_csv with columns file_name,annotation.

    Args:
        model: HF Hub id or local model dir (e.g. "facebook/wav2vec2-base-960h"),
            an API base URL (e.g. "http://localhost:6969"), or a callable
            fn(list_of_waveforms, sampling_rate) -> list_of_texts.
        audio_dir: Local folder or s3://bucket/prefix/ with the audio files.
        output_csv: Path of the CSV to write (parent dirs are created).
        batch_size: Clips per model call.
        device: "cuda"/"cpu" for HF models; auto-detected when None.
        recursive: Also search subdirectories (LibriSpeech nests speaker/chapter).
        extensions: Audio file extensions to include.
        target_sr: Sampling rate audio is resampled to before transcription.
        pipeline_kwargs: Extra kwargs for transformers.pipeline(...).
        generate_kwargs: Generation kwargs for seq2seq models, e.g.
            {"language": "en", "task": "transcribe"} for Whisper.
        api_timeout: Per-request timeout in seconds for API models.
        fp16: Load HF models in float16 (GPU only; ~half the memory, faster).
        gateway: Base URL of a model catalogue gateway; `model` is then the
            registered model name there.
        concurrency: Clips in flight at once to a gateway.

    Returns:
        list[dict]: rows of {"file_name", "annotation"} in written order.
    """
    files = find_audio_files(audio_dir, extensions, recursive)
    transcribe = build_transcriber(model, device=device, batch_size=batch_size,
                                   pipeline_kwargs=pipeline_kwargs,
                                   generate_kwargs=generate_kwargs,
                                   api_timeout=api_timeout, fp16=fp16, gateway=gateway,
                                   concurrency=concurrency)
    if gateway:   # requests go one clip at a time: read a few batches' worth of audio ahead
        batch_size = max(batch_size, 4 * int(concurrency))

    model_label = (f"{model} via {gateway}" if gateway else
                   model if isinstance(model, str) else getattr(model, "__name__", "callable"))
    print(f"Transcribing {len(files)} files from {audio_dir} with {model_label}")

    rows = []
    for start in range(0, len(files), batch_size):
        batch_files = files[start:start + batch_size]
        audio = [load_audio(p, target_sr) for p in batch_files]
        texts = transcribe(audio, target_sr)
        if len(texts) != len(batch_files):
            raise RuntimeError(
                f"Model returned {len(texts)} transcripts for {len(batch_files)} clips."
            )
        rows.extend(
            {"file_name": p.name, "annotation": t.strip()}
            for p, t in zip(batch_files, texts)
        )
        print(f"  {len(rows)}/{len(files)}")

    # Release the model so the next call (next model) starts with free memory.
    del transcribe
    _free_memory()

    os.makedirs(os.path.dirname(str(output_csv)) or ".", exist_ok=True)
    with open(output_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["file_name", "annotation"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {output_csv}")
    return rows


def parse_args():
    parser = argparse.ArgumentParser(
        description="Transcribe a directory of audio files to file_name,annotation CSV."
    )
    parser.add_argument("--model", required=True,
                        help="Model name in the gateway (with --gateway), HF model id, local "
                             "model dir, or a model_server.py URL.")
    parser.add_argument("--gateway", default=os.environ.get("ASR_GATEWAY") or None,
                        help="Model catalogue gateway base URL, e.g. http://192.168.100.23:8700 "
                             "(default: $ASR_GATEWAY).")
    parser.add_argument("--concurrency", type=int, default=4,
                        help="Gateway only: clips in flight at once.")
    parser.add_argument("--audio-dir", required=True,
                        help="Local folder, s3://bucket/prefix/ on the S3/MinIO endpoint, or "
                             "clearml://<dataset id>[/folder] (a ClearML dataset).")
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default=None,
                        help="e.g. cuda / cuda:0 / cpu (default: cuda if available).")
    parser.add_argument("--fp16", action="store_true",
                        help="Load the model in float16 (GPU only).")
    parser.add_argument("--no-recursive", action="store_true")
    parser.add_argument("--language", default=None,
                        help="Force the language, e.g. 'en' (Whisper-style local models; "
                             "passed to gateway models, dropped if one refuses it).")
    parser.add_argument("--chunk-length-s", type=float, default=None,
                        help="Split audio longer than this many seconds (Whisper: 30).")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    transcribe_audio_files(
        model=args.model,
        audio_dir=args.audio_dir,
        output_csv=args.output_csv,
        batch_size=args.batch_size,
        device=args.device,
        recursive=not args.no_recursive,
        fp16=args.fp16,
        gateway=args.gateway,
        concurrency=args.concurrency,
        pipeline_kwargs=(
            {"chunk_length_s": args.chunk_length_s} if args.chunk_length_s else None
        ),
        generate_kwargs=(
            {"language": args.language, "task": "transcribe"} if args.language else None
        ),
    )
