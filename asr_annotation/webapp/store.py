"""
The web app's saved state, all under asr_annotation/workspace/ (git-ignored):

    datasets.json          named datasets: where the audio is, and their CSVs
    connections.json       MinIO and ClearML connections (with secrets) and model catalogue gateways
    <dataset>/transcripts/ each model's transcript of that dataset, reused by runs
    <dataset>/<job>-<time>/ one run of a job: run.json and everything it wrote

A dataset has exactly one audio source:
    {"type": "local", "path": "DATA/nsc_test"}                    (relative to auditing/)
    {"type": "minio", "connection": "<id>", "bucket": "...", "prefix": "nsc_test/"}
    {"type": "clearml", "connection": "<id>", "dataset_id": "...", "folder": "",
     "title": "ASR datasets / nsc-test 1.0.0"}         (one dataset version, read in place)
and optional CSV files, each local or (for MinIO and ClearML datasets) in the same place:
    "labels":     the existing transcripts (file_name,annotation)
    "answer_key": the planted-error key, when errors were planted into the labels
    {"type": "local", "path": "DATA/nsc_test.csv"} or {"type": "minio", "key": "x/labels.csv"}
    or {"type": "clearml", "path": "nsc_test.csv"} (a file in the dataset)
"""

import os
import re
import json
import threading
from pathlib import Path

ASR = Path(__file__).resolve().parents[1]      # auditing/asr_annotation
ROOT = ASR.parent                              # auditing/ (all local data must be in here)
WORKSPACE = ASR / "workspace"

_lock = threading.RLock()


class StoreError(ValueError):
    """Invalid input; the message is shown to the user."""


def slugify(text, fallback="item"):
    slug = re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")
    return slug[:48] or fallback


def unique_id(name, taken):
    base = slugify(name)
    candidate, n = base, 2
    while candidate in taken:
        candidate, n = f"{base}-{n}", n + 1
    return candidate


def read_json(path, default):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    tmp.replace(path)


def local_path(rel):
    """A path typed relative to auditing/ -> absolute path, which must stay inside auditing/."""
    p = (ROOT / str(rel).strip().lstrip("/")).resolve()
    if p != ROOT and ROOT not in p.parents:
        raise StoreError(f"{rel}: only folders inside {ROOT} can be used.")
    return p


# ---------------------------------------------------------------------------
# Connections: MinIO stores, ClearML servers and model catalogue gateways
# ---------------------------------------------------------------------------

CONNECTIONS = WORKSPACE / "connections.json"


def _seed_connections():
    """One MinIO connection (from the environment or DATA/hosting), ClearML from
    ~/clearml.conf, and the model gateway ($ASR_GATEWAY, else the local stand-in)."""
    key, secret = os.environ.get("AWS_ACCESS_KEY_ID"), os.environ.get("AWS_SECRET_ACCESS_KEY")
    compose = ROOT / "DATA" / "hosting" / "docker-compose.yml"
    if not (key and secret) and compose.exists():
        text = compose.read_text(encoding="utf-8")
        user = re.search(r"MINIO_ROOT_USER:\s*(\S+)", text)
        password = re.search(r"MINIO_ROOT_PASSWORD:\s*(\S+)", text)
        key, secret = (user and user.group(1)), (password and password.group(1))
    endpoint = (os.environ.get("AWS_ENDPOINT_URL_S3") or os.environ.get("AWS_ENDPOINT_URL")
                or "http://localhost:9000")
    minio = [{"id": "local-minio", "name": "Local MinIO", "endpoint": endpoint,
              "access_key": key or "", "secret_key": secret or ""}]
    return {"minio": minio, "clearml": _seed_clearml(), "gateways": _seed_gateways()}


def _seed_gateways():
    url = os.environ.get("ASR_GATEWAY")
    if url:
        return [{"id": "gateway", "name": "Model catalogue", "url": url.rstrip("/")}]
    return [{"id": "local-gateway", "name": "Local catalogue (stand-in)",
             "url": "http://localhost:8700"}]


def _seed_clearml():
    """One ClearML connection from the environment or ~/clearml.conf, if either has one."""
    from clearml_source import env_config
    c = env_config()
    if not (c["api"] and c["access_key"]):
        return []
    return [{"id": "clearml", "name": "ClearML", "api": c["api"].rstrip("/"),
             "access_key": c["access_key"], "secret_key": c["secret_key"],
             "s3_endpoint": c["s3_endpoint"], "s3_access_key": c["s3_access_key"],
             "s3_secret_key": c["s3_secret_key"]}]


def connections():
    with _lock:
        data = read_json(CONNECTIONS, None)
        if data is None:
            data = _seed_connections()
            write_json(CONNECTIONS, data)
        if "clearml" not in data:   # saved before ClearML support
            data["clearml"] = _seed_clearml()
            write_json(CONNECTIONS, data)
        if "gateways" not in data:  # saved with model servers: the gateway replaces them
            data.pop("servers", None)
            data["gateways"] = _seed_gateways()
            write_json(CONNECTIONS, data)
        data.setdefault("minio", [])
        return data


def minio_connection(conn_id):
    conn = next((c for c in connections()["minio"] if c["id"] == conn_id), None)
    if not conn:
        raise StoreError(f"There is no MinIO connection {conn_id!r} (see Connections).")
    return conn


def clearml_connection(conn_id):
    conn = next((c for c in connections()["clearml"] if c["id"] == conn_id), None)
    if not conn:
        raise StoreError(f"There is no ClearML connection {conn_id!r} (see Connections).")
    return conn


def gateway(gateway_id):
    gw = next((g for g in connections()["gateways"] if g["id"] == gateway_id), None)
    if not gw:
        raise StoreError(f"There is no model catalogue {gateway_id!r} (see Connections).")
    return gw


def public_connections():
    """Connections as sent to the browser: secrets are never sent back."""
    data = connections()
    return {
        "minio": [{**{k: v for k, v in c.items() if k != "secret_key"},
                   "has_secret": bool(c.get("secret_key"))} for c in data["minio"]],
        "clearml": [{**{k: v for k, v in c.items() if k not in CLEARML_SECRETS},
                     "has_secret": bool(c.get("secret_key")),
                     "has_s3_secret": bool(c.get("s3_secret_key"))} for c in data["clearml"]],
        "gateways": data["gateways"],
    }


CLEARML_SECRETS = ("secret_key", "s3_secret_key")


def save_minio(conn_id, fields):
    """Create (conn_id None) or update a MinIO connection. An empty secret keeps the old one."""
    name = str(fields.get("name") or "").strip()
    endpoint = str(fields.get("endpoint") or "").strip().rstrip("/")
    if not name:
        raise StoreError("Give the connection a name.")
    if not endpoint.startswith(("http://", "https://")):
        raise StoreError("The endpoint must start with http:// or https://")
    with _lock:
        data = connections()
        items = data["minio"]
        if conn_id is None:
            conn = {"id": unique_id(name, {c["id"] for c in items})}
            items.append(conn)
        else:
            conn = next((c for c in items if c["id"] == conn_id), None)
            if conn is None:
                raise StoreError(f"No MinIO connection {conn_id!r}.")
        conn.update(name=name, endpoint=endpoint,
                    access_key=str(fields.get("access_key") or "").strip())
        secret = str(fields.get("secret_key") or "")
        if secret or "secret_key" not in conn:
            conn["secret_key"] = secret
        write_json(CONNECTIONS, data)
        return conn["id"]


def save_clearml(conn_id, fields):
    """Create (conn_id None) or update a ClearML connection. Empty secrets keep the old ones."""
    name = str(fields.get("name") or "").strip()
    api = str(fields.get("api") or "").strip().rstrip("/")
    s3 = str(fields.get("s3_endpoint") or "").strip().rstrip("/")
    if not name:
        raise StoreError("Give the connection a name.")
    if not api.startswith(("http://", "https://")):
        raise StoreError("The API server address must start with http:// or https://")
    if s3 and not s3.startswith(("http://", "https://")):
        raise StoreError("The S3 endpoint must start with http:// or https://")
    with _lock:
        data = connections()
        items = data["clearml"]
        if conn_id is None:
            conn = {"id": unique_id(name, {c["id"] for c in items})}
            items.append(conn)
        else:
            conn = next((c for c in items if c["id"] == conn_id), None)
            if conn is None:
                raise StoreError(f"No ClearML connection {conn_id!r}.")
        conn.update(name=name, api=api, access_key=str(fields.get("access_key") or "").strip(),
                    s3_endpoint=s3, s3_access_key=str(fields.get("s3_access_key") or "").strip())
        for key in CLEARML_SECRETS:
            secret = str(fields.get(key) or "")
            if secret or key not in conn:
                conn[key] = secret
        write_json(CONNECTIONS, data)
        return conn["id"]


def clean_gateway_url(url):
    url = str(url or "").strip().rstrip("/")
    if url.endswith("/v1"):           # the OpenAI base URL: the gateway is one level up
        url = url[:-3]
    if not url.startswith(("http://", "https://")):
        raise StoreError("The gateway URL must start with http:// or https://")
    return url


def save_gateway(gateway_id, fields):
    name = str(fields.get("name") or "").strip()
    if not name:
        raise StoreError("Give the gateway a name.")
    url = clean_gateway_url(fields.get("url"))
    with _lock:
        data = connections()
        items = data["gateways"]
        if gateway_id is None:
            gw = {"id": unique_id(name, {g["id"] for g in items})}
            items.append(gw)
        else:
            gw = next((g for g in items if g["id"] == gateway_id), None)
            if gw is None:
                raise StoreError(f"No model catalogue {gateway_id!r}.")
        gw.update(name=name, url=url)
        write_json(CONNECTIONS, data)
        return gw["id"]


def delete_connection(kind, item_id):
    with _lock:
        data = connections()
        if kind in ("minio", "clearml"):
            used = [d["name"] for d in datasets()
                    if d["source"].get("type") == kind and d["source"].get("connection") == item_id]
            if used:
                raise StoreError(f"Used by dataset(s): {', '.join(used)}. Change or delete them first.")
        before = len(data[kind])
        data[kind] = [c for c in data[kind] if c["id"] != item_id]
        if len(data[kind]) == before:
            raise StoreError("Not found.")
        write_json(CONNECTIONS, data)


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------

DATASETS = WORKSPACE / "datasets.json"


def _seed_datasets():
    def local(name, audio, labels=None, key=None, notes=""):
        return {"name": name, "notes": notes, "source": {"type": "local", "path": audio},
                "labels": labels and {"type": "local", "path": labels},
                "answer_key": key and {"type": "local", "path": key}}

    def minio(name, prefix, labels=None, key=None, notes=""):
        return {"name": name, "notes": notes,
                "source": {"type": "minio", "connection": "local-minio",
                           "bucket": "audio-datasets", "prefix": prefix},
                "labels": labels and {"type": "local", "path": labels},
                "answer_key": key and {"type": "local", "path": key}}

    seeds = [
        local("NSC clean", "DATA/nsc_test", "DATA/nsc_test.csv",
              notes="353 clean NSC utterances with their real transcripts."),
        local("NSC noisy", "DATA/nsc_noisy", "DATA/nsc_noisy.csv",
              notes="The NSC utterances with noise added."),
        local("NSC clean, planted errors", "DATA/nsc_test", "DATA/nscp_test.csv",
              "DATA/planted_errors_key_nscp.csv",
              notes="Clean NSC with 25 transcripts corrupted on purpose."),
        local("NSC noisy, planted errors", "DATA/nscp_noisy", "DATA/nscp_noisy.csv",
              "DATA/planted_errors_key_nscp_noisy.csv",
              notes="Noisy NSC with 25 transcripts corrupted on purpose."),
        local("LibriSpeech 250, planted errors", "DATA/LibriSpeech_250",
              "asr_annotation/ground_truth_transcribe_test.csv",
              "asr_annotation/planted_errors_key.csv",
              notes="250 LibriSpeech utterances with 25 transcripts corrupted on purpose."),
        minio("NSC clean", "nsc_test/", "DATA/nsc_test.csv",
              notes="The same audio as the local NSC clean, read from MinIO."),
        minio("NSC noisy", "nsc_noisy/", "DATA/nsc_noisy.csv",
              notes="The same audio as the local NSC noisy, read from MinIO."),
        minio("NSC noisy, planted errors", "nscp_noisy/", "DATA/nscp_noisy.csv",
              "DATA/planted_errors_key_nscp_noisy.csv"),
    ]
    out, taken = [], set()
    for d in seeds:
        d["id"] = unique_id(f"{d['name']} {d['source']['type']}", taken)
        taken.add(d["id"])
        out.append(d)
    return out


def datasets():
    with _lock:
        data = read_json(DATASETS, None)
        if data is None:
            data = _seed_datasets()
            write_json(DATASETS, data)
        return data


def dataset(dataset_id):
    d = next((d for d in datasets() if d["id"] == dataset_id), None)
    if not d:
        raise StoreError(f"There is no dataset {dataset_id!r}.")
    return d


def _clean_file(value, source_type, what):
    if not value or not (value.get("path") or value.get("key")):
        return None
    kind = value.get("type") or "local"
    if kind == "local":
        p = local_path(value["path"])
        if not p.is_file():
            raise StoreError(f"{what}: {value['path']} is not a file.")
        return {"type": "local", "path": p.relative_to(ROOT).as_posix()}
    if kind == "minio" and source_type == "minio":
        return {"type": "minio", "key": str(value["key"]).lstrip("/")}
    if kind == "clearml" and source_type == "clearml":
        return {"type": "clearml", "path": str(value["path"]).strip("/")}
    raise StoreError(f"{what}: a {kind} file can't be used with a {source_type} dataset.")


def _clean_source(src):
    kind = (src or {}).get("type")
    if kind == "local":
        p = local_path(src.get("path") or "")
        if not p.is_dir():
            raise StoreError(f"Audio folder {src.get('path')!r} doesn't exist.")
        return {"type": "local", "path": p.relative_to(ROOT).as_posix()}
    if kind == "minio":
        minio_connection(src.get("connection"))
        bucket = str(src.get("bucket") or "").strip()
        if not bucket:
            raise StoreError("Choose a bucket.")
        prefix = str(src.get("prefix") or "").strip().strip("/")
        return {"type": "minio", "connection": src["connection"], "bucket": bucket,
                "prefix": prefix + "/" if prefix else ""}
    if kind == "clearml":
        conn = clearml_connection(src.get("connection"))
        ds_id = str(src.get("dataset_id") or "").strip()
        if not ds_id:
            raise StoreError("Choose a ClearML dataset version.")
        from . import external
        title = external.clearml_title(conn, ds_id)   # also checks it exists and is finished
        return {"type": "clearml", "connection": conn["id"], "dataset_id": ds_id,
                "folder": str(src.get("folder") or "").strip().strip("/"), "title": title}
    raise StoreError("Choose where the audio is: a local folder, MinIO or ClearML.")


def save_dataset(dataset_id, fields):
    """Create (dataset_id None) or update a dataset. Returns (id, audio_changed)."""
    name = str(fields.get("name") or "").strip()
    if not name:
        raise StoreError("Give the dataset a name.")
    source = _clean_source(fields.get("source"))
    record = {"name": name, "notes": str(fields.get("notes") or "").strip(), "source": source,
              "labels": _clean_file(fields.get("labels"), source["type"], "Existing transcripts"),
              "answer_key": _clean_file(fields.get("answer_key"), source["type"], "Answer key")}
    if record["answer_key"] and not record["labels"]:
        raise StoreError("An answer key needs the transcripts the errors were planted into.")
    with _lock:
        items = datasets()
        if dataset_id is None:
            record["id"] = unique_id(f"{name} {source['type']}", {d["id"] for d in items})
            items.append(record)
            changed = False
        else:
            current = next((d for d in items if d["id"] == dataset_id), None)
            if current is None:
                raise StoreError(f"No dataset {dataset_id!r}.")
            changed = ({k: v for k, v in current["source"].items() if k != "title"}
                       != {k: v for k, v in source.items() if k != "title"})
            current.update(record)
            record = current
        write_json(DATASETS, items)
    if changed:  # the cached transcripts are of the old audio
        for f in (WORKSPACE / dataset_id / "transcripts").glob("*"):
            f.unlink()
    return record["id"], changed


def delete_dataset(dataset_id):
    with _lock:
        items = datasets()
        kept = [d for d in items if d["id"] != dataset_id]
        if len(kept) == len(items):
            raise StoreError("Not found.")
        write_json(DATASETS, kept)


def remembered_models(dataset_id):
    return read_json(WORKSPACE / dataset_id / "models.json", None)


def remember_models(dataset_id, models):
    write_json(WORKSPACE / dataset_id / "models.json", models)
