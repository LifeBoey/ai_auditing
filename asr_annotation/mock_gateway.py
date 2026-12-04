"""
A stand-in for the Concord model catalogue gateway, for development on one machine.

It answers the parts of the catalogue's API the pipeline uses, the same way:

    GET  /api/health                     {"status": "ok", "services": N}
    GET  /api/models[?task=asr&tag=..]   registered models: id, display_name, task,
                                         tags, parent_id, capabilities.status, ...
    GET  /api/models/{id}                one model
    GET  /api/models/{id}/card           a short model card
    GET  /v1/models                      OpenAI-style list
    POST /v1/audio/transcriptions        OpenAI-style: multipart file + model
                                         (+ language, response_format, temperature)
                                         -> {"text": "..."}

and behaves like it where it matters:

    - a model is loaded on its first request (a cold start), not when listed;
    - only one model is on the GPU at a time: calling another unloads the current one
      (a swap), and requests wait their turn;
    - listing models and reading their status never loads anything.

The models are Hugging Face ASR models (the same transformers pipeline transcribe.py
uses for local models). The registry is MODELS
below; set MOCK_GATEWAY_MODELS to a JSON file with the same fields to change it.

Run it (from asr_annotation/):

    $PY -m uvicorn mock_gateway:app --host 127.0.0.1 --port 8700

or ./start_mock_gateway.sh. Settings: MOCK_GATEWAY_DEVICE (cuda / cpu, default cuda
if available), MOCK_GATEWAY_FP16 (1 = float16 on GPU, the default).
"""

import io
import os
import json
import threading
import time

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse

from transcribe import TARGET_SR, _free_memory  # sets USE_TF=0 before transformers loads

MODELS = [
    {"id": "wav2vec2-large-960h-lv60-self", "display_name": "wav2vec2 large (960h, LV-60 self-training)",
     "source": "facebook/wav2vec2-large-960h-lv60-self", "tags": ["asr", "en"],
     "languages": ["en"]},
    {"id": "hubert-large-ls960-ft", "display_name": "HuBERT large (LibriSpeech 960h)",
     "source": "facebook/hubert-large-ls960-ft", "tags": ["asr", "en"], "languages": ["en"]},
    {"id": "whisper-large-v3-turbo", "display_name": "Whisper large-v3 turbo",
     "source": "openai/whisper-large-v3-turbo", "tags": ["asr", "multilingual"],
     "languages": ["en", "zh", "ms", "ta", "de", "es", "ja", "ko"], "whisper": True},
]
if os.environ.get("MOCK_GATEWAY_MODELS"):
    with open(os.environ["MOCK_GATEWAY_MODELS"], encoding="utf-8") as fh:
        MODELS = json.load(fh)
BY_ID = {m["id"]: m for m in MODELS}

DEVICE = os.environ.get("MOCK_GATEWAY_DEVICE") or None
FP16 = os.environ.get("MOCK_GATEWAY_FP16", "1") == "1"

app = FastAPI(title="Model catalogue gateway (local stand-in)")

_gpu = threading.Lock()        # one request on the GPU at a time
_state = {"resident": None, "pipe": None, "loaded_at": None, "calls": {}}


def _record(m):
    """The catalogue's view of a registered model."""
    return {
        "id": m["id"], "display_name": m.get("display_name", m["id"]),
        "task": "asr", "tasks": ["asr"], "api": "openai",
        "contract": "openai.audio.transcriptions",
        "routes": {"transcribe": "/v1/audio/transcriptions"},
        "tags": m.get("tags", []), "parent_id": m.get("parent_id"),
        "capabilities": {"status": "verified", "languages": m.get("languages", [])},
        "resident": _state["resident"] == m["id"],
        "source": m.get("source"),
    }


def _model_or_404(model_id):
    m = BY_ID.get(model_id)
    if not m:
        raise HTTPException(404, f"Model {model_id!r} is not registered.")
    return m


@app.get("/api/health")
def health():
    return {"status": "ok", "services": len(MODELS), "resident": _state["resident"]}


@app.get("/api/models")
def list_models(task: list[str] | None = None, tag: list[str] | None = None):
    out = [_record(m) for m in MODELS]
    if task:
        out = [r for r in out if set(task) & set(r["tasks"])]
    if tag:
        out = [r for r in out if set(tag) <= set(r["tags"])]
    return out


@app.get("/api/models/{model_id}")
def get_model(model_id: str):
    return _record(_model_or_404(model_id))


@app.get("/api/models/{model_id}/card")
def model_card(model_id: str):
    m = _model_or_404(model_id)
    return {"id": m["id"], "source": m.get("source"), "license": "see source",
            "languages": m.get("languages", []),
            "parameters": ["language", "response_format", "temperature"],
            "example": f"curl -F model={m['id']} -F file=@clip.wav <gateway>/v1/audio/transcriptions"}


@app.get("/v1/models")
def openai_models():
    return {"object": "list",
            "data": [{"id": m["id"], "object": "model", "owned_by": "catalog"} for m in MODELS]}


def _error(status, message, kind="invalid_request_error"):
    return JSONResponse({"error": {"message": message, "type": kind}}, status_code=status)


def _load(m):
    """Make m the resident model (unloading the previous one), and return its HF pipeline."""
    if _state["resident"] == m["id"]:
        return _state["pipe"]
    if _state["pipe"] is not None:
        print(f"Swapping out {_state['resident']}", flush=True)
        _state.update(pipe=None, resident=None)
        _free_memory()
    import torch
    from transformers import pipeline

    device = DEVICE or ("cuda" if torch.cuda.is_available() else "cpu")
    kwargs = {"dtype": torch.float16} if FP16 and device != "cpu" else {}
    started = time.time()
    print(f"Loading {m['id']} ({m['source']}) on {device}", flush=True)
    pipe = pipeline("automatic-speech-recognition", model=m["source"], device=device, **kwargs)
    _state.update(resident=m["id"], pipe=pipe, loaded_at=time.time())
    print(f"Loaded {m['id']} in {time.time() - started:.1f} s", flush=True)
    return pipe


@app.post("/v1/audio/transcriptions")
def transcriptions(file: UploadFile = File(...), model: str = Form(...),
                   language: str | None = Form(None), response_format: str = Form("json"),
                   temperature: float = Form(0.0)):
    m = BY_ID.get(model)
    if not m:
        return _error(404, f"The model {model!r} does not exist or is not registered.")
    if language and m.get("languages") and language not in m["languages"]:
        return _error(400, f"language {language!r} is not supported by {model}.")
    if response_format not in ("json", "text", "verbose_json"):
        return _error(400, f"response_format {response_format!r} is not supported here.")
    import soundfile as sf
    try:
        audio, sr = sf.read(io.BytesIO(file.file.read()), dtype="float32")
    except Exception as e:  # noqa: BLE001
        return _error(400, f"Could not decode the audio file: {e}")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != TARGET_SR:
        import librosa
        audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SR)
    call = {}
    if m.get("whisper"):
        call["chunk_length_s"] = 30
        call["generate_kwargs"] = {"task": "transcribe", **({"language": language} if language else {}),
                                   **({"temperature": temperature} if temperature else {})}
    with _gpu:
        pipe = _load(m)
        text = pipe({"raw": audio, "sampling_rate": TARGET_SR}, **call)["text"].strip()
    _state["calls"][model] = _state["calls"].get(model, 0) + 1
    if response_format == "text":
        return PlainTextResponse(text)
    if response_format == "verbose_json":
        return {"text": text, "language": language, "duration": len(audio) / TARGET_SR,
                "segments": [{"id": 0, "start": 0.0, "end": len(audio) / TARGET_SR, "text": text}]}
    return {"text": text}
