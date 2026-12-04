# Model AICore Catalog Usage

# Using the Model Catalog

This platform serves AI models as HTTP services behind one **gateway** — the catalog control plane.
You call a model through the gateway over plain HTTP; the catalog starts it on demand, forwards your
request, and streams the answer back. There is **no authentication** (the gateway binds to the LAN only).

- **Gateway:** `http://192.168.100.23:8700`
- **Interactive UI / docs:** open the gateway URL in a browser; API docs at `http://192.168.100.23:8700/docs`
- **Health check:** `curl http://192.168.100.23:8700/api/health`

> The gateway starts a model on its first call, so the **first request after an idle period can take
a while** (model load). Later calls are fast. Only one GPU model runs at a time, so a call to a
different GPU model may wait for the current one to swap out.
> 

---

## The two front doors

The gateway speaks two open protocols. Every model uses exactly one of them — the model’s `contract`
(see the tables below) tells you which.

### OpenAI `/v1/...` — model named in the request **body**

Used by all **ASR** (speech-to-text) models. Standard OpenAI routes, so any OpenAI-compatible client
works by pointing its base URL at `http://192.168.100.23:8700/v1`:

- `POST /v1/audio/transcriptions` — the `model` is a **form field** (multipart, alongside `file`)
- `GET /v1/models` — list the registered OpenAI models

The body `model` must be the **exact registered model name**.

### KServe OIP `/v2/...` — model named in the **path**

Used by **speaker embedding, VAD, and diarization** models (anything whose input isn’t plain text):

- `POST /v2/models/{id}/infer` — run inference
- `GET /v2/models/{id}` — the model’s input/output signature
- `GET /v2/models/{id}/ready` — whether it’s loaded

---

## 

---

## Calling an ASR model

**curl:**

```bash
curl http://192.168.100.23:8700/v1/audio/transcriptions \
  -F model=whisper-large-v3 \
  -F file=@call.wav \
  -F language=en
```

**Any OpenAI SDK** (point the base URL at the gateway; the API key is required by the SDK but unused):

```python
from openai import OpenAI

gw = OpenAI(base_url="http://192.168.100.23:8700/v1", api_key="unused")
result = gw.audio.transcriptions.create(
    model="whisper-large-v3",            # swap in any ASR model name
    file=open("call.wav", "rb"),
    language="en",                       # optional (see options below)
)
print(result.text)
```

### Useful transcription options

| Option | Values | Default | Notes |
| --- | --- | --- | --- |
| `language` | ISO-639-1 code: `en`, `zh`, `de`, `es`, `ja`, `ko`, `ms`, `ta`, … | auto-detect | Skip detection by naming the language. Supported set varies by model. |
| `response_format` | `json`, `text`, `verbose_json`, `srt`, `vtt` | `json` | `verbose_json` adds segment/word timings; `srt`/`vtt` return subtitles. |
| `temperature` | `0`–`1` | `0` | Sampling temperature for decoding. |
| `timestamp_granularities[]` | `segment`, `word` | `segment` | With `verbose_json`, ask for word- and/or segment-level timestamps. |

```bash
# Word-level timestamps as verbose JSON:
curl http://192.168.100.23:8700/v1/audio/transcriptions \
  -F model=parakeet-tdt-0-6b-v3 \
  -F file=@call.wav \
  -F response_format=verbose_json \
  -F 'timestamp_granularities[]=word'
```

---

## Calling an OIP model (speaker / VAD / diarization)

The KServe OIP v2 body is a list of named tensors. Audio travels as a plain JSON number array
(`AUDIO.data` is the full float32 waveform), so these are best built in code rather than by hand.

**curl** (waveform elided for readability):

```bash
curl http://192.168.100.23:8700/v2/models/silero-vad/infer \
  -H 'content-type: application/json' \
  -d '{
    "inputs": [
      {"name": "AUDIO",       "datatype": "FP32", "shape": [48000], "data": [0.0, 0.01, "..."]},
      {"name": "SAMPLE_RATE", "datatype": "INT32", "shape": [1],     "data": [16000]}
    ]
  }'
# → {"outputs": [{"name": "SEGMENTS", "datatype": "FP32", "shape": [k, 2], "data": [...]}]}
```

**Python** (standard library HTTP + numpy/soundfile to read the audio):

```python
import requests, soundfile as sf

audio, sr = sf.read("call.wav", dtype="float32")        # mono float32 waveform
body = {"inputs": [
    {"name": "AUDIO",       "datatype": "FP32",  "shape": [len(audio)], "data": audio.tolist()},
    {"name": "SAMPLE_RATE", "datatype": "INT32", "shape": [1],          "data": [sr]},
]}
r = requests.post("http://192.168.100.23:8700/v2/models/silero-vad/infer", json=body).json()
segments = r["outputs"][0]["data"]                       # flat [start, end, start, end, ...] in seconds
```

```python
# Diarization — who spoke when (same request shape, different model + outputs):
r = requests.post("http://192.168.100.23:8700/v2/models/nemotron-3-diarization/infer", json=body).json()
out = {t["name"]: t for t in r["outputs"]}
# out["SEGMENTS"] -> [start, end] pairs ; out["SPEAKERS"] -> a speaker id per segment
```

```python
# Speaker embedding — a 192-d vector you can compare (cosine) for verification:
r = requests.post("http://192.168.100.23:8700/v2/models/ecapa-tdnn-sv/infer", json=body).json()
embedding = r["outputs"][0]["data"]                      # 192 floats, L2-normalised
```

> For a batch in one call, send `AUDIO` as rows `[rows, samples]` (zero-padded) plus a `LENGTHS`
tensor `[rows]`; the single-clip form above is the common case.
> 

---

## Discovery and other useful calls

All of these are plain `GET`s under `/api` (no body, no auth):

| Call | Returns |
| --- | --- |
| `GET /api/health` | Gateway health and service count. |
| `GET /api/models` | Every registered model with its contract, api, and verification status. |
| `GET /api/models?task=asr` | Models that do a task — `asr`, `vad`, `diar`. Repeat `task=` to combine. |
| `GET /api/models?task=asr&tag=call-centre` | Filter by task **and** a tag. |
| `GET /api/models/{id}` | One model: contract, protocol routes, capabilities, timings. |
| `GET /api/models/{id}/card` | The model card — source, license, languages, callable parameters, example calls. |
| `GET /api/models/{id}/logs?tail=100` | The model container’s recent log lines (for debugging a start). |
| `GET /v1/models` | The registered OpenAI (ASR) models, OpenAI-style. |
| `GET /v2/models/{id}` | An OIP model’s input/output tensor signature. |

**Examples:**

```bash
# What ASR models can I call?
curl -s http://192.168.100.23:8700/api/models?task=asr | jq '.[].id'

# Is a model loaded and verified?
curl -s http://192.168.100.23:8700/api/models/whisper-large-v3 | jq '.capabilities.status'

# What exact tensors does a diarizer expect?
curl -s http://192.168.100.23:8700/v2/models/pyannote-community-1 | jq '.inputs, .outputs'
```

---

## Notes and limits

- **Exact names.** The `model` in an OpenAI body and the `{id}` in an OIP path must be the exact
registered name (the first column in the tables above), not a display name.
- **Upload size.** The gateway buffers request bodies; audio uploads up to ~128 MB are accepted.
Split longer recordings client-side.
- **Cold starts & swapping.** The first call starts the model (seconds to a couple of minutes). Only
one GPU model is resident at a time, so switching models may pause while one swaps out.
- **Mono float32 audio.** OIP audio inputs are mono float32 waveforms with their `SAMPLE_RATE`; most
speech models expect 16 kHz.
- **Live source of truth.** This list is a snapshot — `GET /api/models` always reflects what is
registered right now.