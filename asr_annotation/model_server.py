"""
Serve one ASR model over HTTP, so transcribe.py can use it by URL:

    $PY transcribe.py --model http://localhost:7001 --audio-dir ... --output-csv ...

API (the contract transcribe.py's _api_transcriber and ../asr_testing/app.py use):

    GET  /health   -> {"status": "ok", "model": ..., "device": ...}
    POST /predict  multipart "file": an .npz with audio_0, audio_1, ... (1-D float32
                   waveforms) and sampling_rate -> {"predictions": ["text 0", ...]}

The model runs through transcribe.py's own Hugging Face pipeline, so a hosted
model gives the same transcripts as running it locally with the same settings.
Settings come from environment variables (one server process per model):

    ASR_MODEL            HF model id or local folder (required)
    ASR_DEVICE           cuda / cuda:0 / cpu (default: cuda if available)
    ASR_FP16             1 to load in float16 (default 1 on cuda)
    ASR_BATCH_SIZE       clips per forward pass (default 8)
    ASR_LANGUAGE         Whisper: force the language, e.g. en
    ASR_CHUNK_LENGTH_S   Whisper: split audio longer than this, e.g. 30

Start one with:

    ASR_MODEL=openai/whisper-large-v3-turbo ASR_LANGUAGE=en ASR_CHUNK_LENGTH_S=30 \\
        $PY -m uvicorn model_server:app --host 127.0.0.1 --port 7003

or all three pipeline models with ./start_model_servers.sh.
"""

import io
import os
import threading

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile

from transcribe import _hf_transcriber  # sets USE_TF=0 before transformers loads

MODEL = os.environ.get("ASR_MODEL")
if not MODEL:
    raise RuntimeError("Set ASR_MODEL to the HF model id or local model folder to serve.")

DEVICE = os.environ.get("ASR_DEVICE") or None
FP16 = os.environ.get("ASR_FP16", "1") == "1"
BATCH_SIZE = int(os.environ.get("ASR_BATCH_SIZE", "8"))
LANGUAGE = os.environ.get("ASR_LANGUAGE") or None
CHUNK_LENGTH_S = float(os.environ["ASR_CHUNK_LENGTH_S"]) if os.environ.get("ASR_CHUNK_LENGTH_S") else None

transcribe = _hf_transcriber(
    MODEL,
    device=DEVICE,
    batch_size=BATCH_SIZE,
    fp16=FP16 and DEVICE != "cpu",
    pipeline_kwargs={"chunk_length_s": CHUNK_LENGTH_S} if CHUNK_LENGTH_S else None,
    generate_kwargs={"language": LANGUAGE, "task": "transcribe"} if LANGUAGE else None,
)
# One request on the GPU at a time; the pipeline is not thread-safe.
_lock = threading.Lock()

app = FastAPI(title=f"ASR model server: {MODEL}")


def parse_npz_batch(raw_bytes):
    """The .npz payload -> (list of float32 waveforms in audio_i order, sampling rate)."""
    try:
        npz = np.load(io.BytesIO(raw_bytes), allow_pickle=False)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not parse .npz payload: {e}")
    keys = sorted((k for k in npz.files if k.startswith("audio_")),
                  key=lambda k: int(k.split("_", 1)[1]))
    if not keys:
        raise HTTPException(status_code=400,
                            detail="No audio arrays found (expected audio_0, audio_1, ...).")
    audio = [np.asarray(npz[k], dtype=np.float32) for k in keys]
    sampling_rate = int(npz["sampling_rate"]) if "sampling_rate" in npz.files else 16000
    return audio, sampling_rate


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL, "device": DEVICE or "auto",
            "fp16": FP16, "language": LANGUAGE, "chunk_length_s": CHUNK_LENGTH_S}


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    audio, sampling_rate = parse_npz_batch(file.file.read())
    with _lock:
        texts = transcribe(audio, sampling_rate)
    return {"predictions": [t.strip() for t in texts]}
