# Registering-models

# Registering models and finetunes

This is a step-by-step guide to two things in the Model Catalog:

1. **Register a model** — add a model that already has a platform manifest into the catalog, so apps can list and call it.
2. **Enrol a finetune** — add your own finetuned weights of a model already in the catalog, served exactly like its base.

Everything happens through the catalog web UI (with the equivalent API call shown alongside each step).

- **Catalog UI:** `http://192.168.100.23:8700`
- **No login** — the catalog is on the LAN only.

> **What “registered” gets you:** only registered models appear to apps (`GET /api/models`, `GET /v1/models`) and can be called through the gateway. Registering also **verifies** the model — it runs the contract conformance checks and a capability probe against the exact build.
> 

---

## Part A — Register a model

Use this when the model **already has a manifest** in `platform/services/*.yaml` (the catalog discovers manifests automatically; they show up as unregistered “Platform services”). If the model doesn’t have a manifest yet, that has to be authored first — this guide assumes it exists.

### Steps (UI)

1. Open `http://192.168.100.23:8700` and go to **Add model** (the crumb is **Models / Add model**; the page is at `/add`). From a specific service’s page you can also click **Add it**.
2. Keep the **Platform service** source selected (the default — “Runs here on the GPU, from `platform/services/*.yaml`”).
3. In the **Platform services** list on the left, search for and click the service you want. Already-registered ones carry an **added** chip.
4. *(Optional)* Fill in **Details**:
    - **Display name** — a friendly label (defaults to the service id).
    - **Tags** — how apps find the model (`GET /api/models?tag=…`), e.g. `asr`, `prod`.
    - **Derived from** — set a parent only if this model is a variant of another; usually leave blank.
5. Click **Add model and verify**.
6. Watch **Verification** (right panel). It takes a lease like any job, so it waits its turn and may start the model. Status goes **pending → running → verified** (or **failed**, with a report saying why).

### Equivalent API

```bash
# Register (idempotent). Queues verification automatically if this build has none.
curl -X POST http://192.168.100.23:8700/api/models/whisper-large-v3/register \
  -H 'content-type: application/json' \
  -d '{"display_name": "Whisper large-v3", "tags": ["asr", "prod"]}'

# Watch verification status:
curl -s http://192.168.100.23:8700/api/models/whisper-large-v3 | jq '.capabilities.status'

# Re-run verification on demand (e.g. after a rebuild):
curl -X POST http://192.168.100.23:8700/api/models/whisper-large-v3/verify

# If it fails, read the container logs:
curl -s "http://192.168.100.23:8700/api/models/whisper-large-v3/logs?tail=100" | jq -r '.lines[]'
```

`display_name`, `tags` and `parent_id` are all optional. Registering is idempotent — calling it again just updates the fields you pass.

### Editing or removing later

- **Change tags / display name:** on the model’s page, or `PATCH /api/models/{id}` with the same fields (`null` clears one).
- **Unregister** (keeps the manifest and records): the model’s page, or `DELETE /api/models/{id}/register`.

---

## Part B — Enrol a finetune

A finetune here is **just-different-weights**: it runs on the **same engine, args, contract, API and GPU budget** as its base, pointed at your checkpoint. It’s registered automatically with **Derived from** set to the base, and shows up nested under the base in the Models list.

### Before you start

- **Pick a base** that is already **registered** and has weights:
    - **Engine base** (vLLM / SGLang) — your checkpoint must be a Hugging Face folder (`config.json` + shards) and **match the base’s architecture, `model_type` and quantisation** (a mismatch is refused, because the base’s `gpu.util` and args are copied).
    - **Custom-server base** — accepts any non-empty checkpoint, including a single file such as a `.nemo` or `.onnx`.
    - Rule-based services (no weights) and hosted endpoints **can’t** be finetune bases.
- **Have the weights ready** one of two ways:
    - **Upload** the checkpoint folder from your machine, or
    - **Point at a folder already under `$AI_ASSETS`** on the host (no upload needed).
- **Choose a name** — kebab-case (lowercase letters, digits, single dashes), unique across services and aliases.

### Steps (UI)

1. In the left nav, click **Enrol finetune** (the page is at `/finetune`). *(You can also reach it from **Add model → Finetune of an enrolled model**.)*
2. In **Base model**, search for and select the registered base (the “architecture”).
3. Choose how to give the weights:
    - **Upload** — pick the checkpoint **folder**, or
    - **Host path** — enter a folder that already exists under `$AI_ASSETS`.
4. Enter the finetune **Name** (kebab-case), and optionally a **Display name** and **Tags**.
5. Submit. A floating dock tracks progress: **upload % → finalising → verifying**. You can leave the page; it keeps going.
6. When verification finishes, the finetune appears **under its base** in the Models list with **Derived from** set. It’s now callable like any model (same name you gave it).

### Equivalent API

**Simple case** — weights already on the host under `$AI_ASSETS` (no upload):

```bash
curl -X POST http://192.168.100.23:8700/api/finetunes \
  -F base=whisper-large-v3 \
  -F name=whisper-large-v3-mydata \
  -F 'tags=["asr"]' \
  -F host_path=finetunes/whisper-large-v3-mydata
# 201 with the record; verification is queued automatically.
```

**Uploading a checkpoint** — small checkpoints can go as `files` in the multipart body. Large ones (a browser can’t send a single body ≥ 4 GiB) use the **chunked** flow — three calls, which is exactly what the UI does for you:

```bash
# 1. Open the upload (validates base + name BEFORE any bytes):
curl -X POST http://192.168.100.23:8700/api/finetunes/uploads \
  -H 'content-type: application/json' \
  -d '{"base":"whisper-large-v3","name":"whisper-large-v3-mydata","files":[{"path":"model.safetensors","size":1234567}]}'
# → {"session_id": "...", "chunk_size": ...}

# 2. PUT each chunk in order (repeat per file, per offset):
curl -X PUT "http://192.168.100.23:8700/api/finetunes/uploads/<session_id>/data?path=model.safetensors&offset=0" \
  --data-binary @chunk0.bin

# 3. Commit — assembles, enrols and queues verification:
curl -X POST http://192.168.100.23:8700/api/finetunes/uploads/<session_id>/commit
```

### Removing a finetune

- The finetune’s page, or `DELETE /api/finetunes/{id}` (add `?weights=1` to also delete the uploaded weights under `$AI_ASSETS/finetunes/{id}`).

---

## Verification status reference

Whether you register a model or enrol a finetune, the result is the same verification lifecycle. The model’s page and `GET /api/models/{id}` (`capabilities.status`) show:

| Status | Meaning |
| --- | --- |
| `pending` | Queued; waiting for its turn (a lease). |
| `running` | Verifying now — conformance checks, then the capability probe. |
| `verified` | Passed. The model is usable and apps can call it. |
| `failed` | Didn’t pass; the report says why (check it, and the logs). |
| `stale` | A record exists but for an **earlier** build; the current build hasn’t been verified yet — re-verify it. |

What the probe does depends on the task — e.g. ASR transcribes a 10 s check clip (timing + WER); a segmenter is told VAD from diarisation by whether it returns speakers; an enhancer is scored on SI-SDR.

---

## Tips and gotchas

- **Verification needs a lease.** It may start the model and, for a GPU model, wait for another GPU model to swap out. The first run can take a while.
- **Exact, kebab-case names.** A finetune name must be unique across every service name and alias.
- **Engine finetune checkpoints must match the base.** Same `architectures`, `model_type` and quantisation as the base’s `config.json`, or enrolment is refused (the base’s args and GPU budget are reused).
- **Finetunes are an overlay.** They live in `run/finetunes/*.yaml` on the host and don’t touch the curated `services/` set; the catalog reloads and re-renders compose for them automatically.
- **Re-verify after a rebuild.** A new build shows `stale` until you verify it — on the model’s page, or `POST /api/models/{id}/verify`.
- **Live source of truth.** `GET /api/models` always reflects exactly what’s registered and its current status.