"""
Translate a directory of speech audio into English with one speech-translation
model and write a CSV:

    file_name,language,translation
    german_001.mp3,german,Please take your shoes off outside.

The model hears the audio only; the source-language text is never given to it.
Run once per model, each writing its own CSV, for the translation audit
(detect_translation_errors.py).

Models:
    Whisper (openai/whisper-*)          task="translate"; the spoken language is
                                        passed from --languages-csv (auto-detected
                                        without it). Not whisper-large-v3-turbo,
                                        which was not trained to translate.
    SeamlessM4T (facebook/*seamless*)   speech-to-text into English; detects the
                                        spoken language itself. v1 and v2.
    "http://..." / "https://..."        a model server with the transcribe.py API
                                        contract (e.g. asr_testing/app_seamless.py)

--languages-csv (any CSV with file_name and language_code columns, e.g. the
ground truth) also restricts the run to the files it lists, so audio without a
reference (e.g. the Japanese clips) is skipped.
"""

import os
import csv
import argparse
from pathlib import Path

from transcribe import (AUDIO_EXTS, TARGET_SR, find_audio_files, load_audio,
                        _api_transcriber, _free_memory)


def read_languages(languages_csv):
    """file_name -> (language, language_code)."""
    with open(languages_csv, newline="", encoding="utf-8") as fh:
        return {r["file_name"]: (r.get("language", ""), r["language_code"])
                for r in csv.DictReader(fh)}


# ---------------------------------------------------------------------------
# Model -> translator: a callable (list of waveforms, sampling_rate,
# language_code or None) -> English texts.
# ---------------------------------------------------------------------------

def _check_device(device):
    import torch

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            f"device={device!r} requested but torch cannot see a GPU "
            f"(torch {torch.__version__}). Check the Python environment."
        )
    print(f"Loading on {device}"
          + (f" ({torch.cuda.get_device_name(device)})" if str(device).startswith("cuda") else ""))
    return device


def _whisper_translator(model, device=None, batch_size=8, fp16=False, num_beams=5,
                        chunk_length_s=None):
    import torch
    from transformers import pipeline

    device = _check_device(device)
    kwargs = {"dtype": torch.float16} if fp16 else {}
    if chunk_length_s:
        kwargs["chunk_length_s"] = chunk_length_s
    # framework="pt": with TensorFlow installed the pipeline may otherwise pick
    # the TF Whisper class, which fails under Keras 3.
    pipe = pipeline("automatic-speech-recognition", model=model, device=device,
                    framework="pt", **kwargs)

    def translate(audio_list, sampling_rate, language):
        generate_kwargs = {"task": "translate", "num_beams": num_beams}
        if language:
            generate_kwargs["language"] = language
        inputs = [{"raw": a, "sampling_rate": sampling_rate} for a in audio_list]
        out = pipe(inputs, batch_size=batch_size, generate_kwargs=generate_kwargs)
        return [o["text"] for o in out]

    return translate


def _seamless_translator(model, device=None, fp16=False, num_beams=5):
    import torch
    from transformers import AutoProcessor

    if "v2" in model.lower():
        from transformers import SeamlessM4Tv2ForSpeechToText as ModelClass
    else:
        from transformers import SeamlessM4TForSpeechToText as ModelClass

    device = _check_device(device)
    dtype = torch.float16 if fp16 else torch.float32
    processor = AutoProcessor.from_pretrained(model)
    net = ModelClass.from_pretrained(model, dtype=dtype).to(device).eval()

    @torch.no_grad()
    def translate(audio_list, sampling_rate, language):
        # The spoken language is detected by the model; only the target is set.
        inputs = processor(audio=audio_list, sampling_rate=sampling_rate,
                           return_tensors="pt", padding=True).to(device, dtype=dtype)
        tokens = net.generate(**inputs, tgt_lang="eng", num_beams=num_beams)
        return processor.batch_decode(tokens, skip_special_tokens=True)

    return translate


def build_translator(model, device=None, batch_size=8, fp16=False, num_beams=5,
                     chunk_length_s=None, api_timeout=300):
    """
    Resolve the `model` argument into a translator callable:

        "http://..." / "https://..." -> model API (the language is not sent)
        name containing "seamless"   -> SeamlessM4T (v1 or v2) speech-to-text
        any other string / Path      -> HF ASR pipeline with task="translate" (Whisper)
        callable                     -> used as-is: fn(audio_list, sr, language) -> texts
    """
    if callable(model):
        return model
    model = str(model)
    if model.startswith(("http://", "https://")):
        api = _api_transcriber(model, timeout=api_timeout)
        return lambda audio_list, sampling_rate, language: api(audio_list, sampling_rate)
    if "seamless" in model.lower():
        return _seamless_translator(model, device=device, fp16=fp16, num_beams=num_beams)
    return _whisper_translator(model, device=device, batch_size=batch_size, fp16=fp16,
                               num_beams=num_beams, chunk_length_s=chunk_length_s)


def translate_audio_files(model, audio_dir, output_csv, languages_csv=None, batch_size=8,
                          device=None, fp16=False, num_beams=5, chunk_length_s=None,
                          recursive=True, extensions=AUDIO_EXTS, target_sr=TARGET_SR,
                          api_timeout=300):
    """
    Translate every audio file under audio_dir (only those listed in
    languages_csv, if given) into English with one model and write output_csv
    with columns file_name,language,translation.

    Files are batched per language, so Whisper is told which language it hears.

    Returns:
        list[dict]: rows of {"file_name", "language", "translation"}, sorted by file_name.
    """
    files = find_audio_files(audio_dir, extensions, recursive)
    languages = read_languages(languages_csv) if languages_csv else {}
    if languages:
        unlisted = [p for p in files if p.name not in languages]
        files = [p for p in files if p.name in languages]
        missing = set(languages) - {p.name for p in files}
        if unlisted:
            print(f"Skipping {len(unlisted)} audio files not listed in {languages_csv}")
        if missing:
            print(f"WARNING: {len(missing)} files in {languages_csv} have no audio under {audio_dir}")
        if not files:
            raise RuntimeError(f"No audio under {audio_dir} is listed in {languages_csv}")

    groups = {}
    for p in files:
        groups.setdefault(languages.get(p.name, ("", None)), []).append(p)

    translate = build_translator(model, device=device, batch_size=batch_size, fp16=fp16,
                                 num_beams=num_beams, chunk_length_s=chunk_length_s,
                                 api_timeout=api_timeout)
    model_label = model if isinstance(model, str) else getattr(model, "__name__", "callable")
    print(f"Translating {len(files)} files from {audio_dir} with {model_label}")

    rows = []
    for (language, code), group in sorted(groups.items(), key=lambda kv: kv[0][0]):
        for start in range(0, len(group), batch_size):
            batch_files = group[start:start + batch_size]
            audio = [load_audio(p, target_sr) for p in batch_files]
            texts = translate(audio, target_sr, code)
            if len(texts) != len(batch_files):
                raise RuntimeError(
                    f"Model returned {len(texts)} translations for {len(batch_files)} clips."
                )
            rows.extend({"file_name": p.name, "language": language, "translation": t.strip()}
                        for p, t in zip(batch_files, texts))
            print(f"  {len(rows)}/{len(files)}" + (f"  ({language})" if language else ""))

    # Release the model so the next run starts with free memory.
    del translate
    _free_memory()

    rows.sort(key=lambda r: r["file_name"])
    os.makedirs(os.path.dirname(str(output_csv)) or ".", exist_ok=True)
    with open(output_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["file_name", "language", "translation"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {output_csv}")
    return rows


def parse_args():
    parser = argparse.ArgumentParser(
        description="Translate a directory of speech audio into English text "
                    "(file_name,language,translation CSV)."
    )
    parser.add_argument("--model", required=True,
                        help="HF model id (Whisper or SeamlessM4T), local model dir, or API base URL.")
    parser.add_argument("--audio-dir", required=True,
                        help="Local folder, s3://bucket/prefix/ on the S3/MinIO endpoint, or "
                             "clearml://<dataset id>[/folder] (a ClearML dataset).")
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--languages-csv", default=None,
                        help="CSV with file_name,language_code (e.g. the ground truth): gives "
                             "Whisper the spoken language and restricts the run to its files.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default=None,
                        help="e.g. cuda / cuda:0 / cpu (default: cuda if available).")
    parser.add_argument("--fp16", action="store_true",
                        help="Load the model in float16 (GPU only).")
    parser.add_argument("--num-beams", type=int, default=5)
    parser.add_argument("--chunk-length-s", type=float, default=None,
                        help="Whisper: split audio longer than this many seconds (30).")
    parser.add_argument("--no-recursive", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    translate_audio_files(
        model=args.model,
        audio_dir=args.audio_dir,
        output_csv=args.output_csv,
        languages_csv=args.languages_csv,
        batch_size=args.batch_size,
        device=args.device,
        fp16=args.fp16,
        num_beams=args.num_beams,
        chunk_length_s=args.chunk_length_s,
        recursive=not args.no_recursive,
    )
