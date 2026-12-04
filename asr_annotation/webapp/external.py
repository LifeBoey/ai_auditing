"""
Things outside the app: MinIO and ClearML connections (browse, test, read
files), the audio of a dataset, and the model servers' health.
"""

import os
import time
import threading
from concurrent.futures import ThreadPoolExecutor

import requests

from audio_source import AUDIO_EXTS, list_audio, make_s3_client
from clearml_source import ClearMLClient, ClearMLError, make_url
from . import store
from .store import ROOT, StoreError

_clients, _clients_lock = {}, threading.Lock()


def client_for(conn):
    """A cached S3 client for one MinIO connection (rebuilt when its settings change)."""
    sig = (conn["endpoint"], conn.get("access_key"), conn.get("secret_key"))
    with _clients_lock:
        cached = _clients.get(conn["id"])
        if cached and cached[0] == sig:
            return cached[1]
        client = make_s3_client(*sig)
        _clients[conn["id"]] = (sig, client)
        return client


def s3_message(exc):
    """A plain sentence for the usual S3 failures."""
    from botocore.exceptions import (ClientError, EndpointConnectionError, NoCredentialsError,
                                     ConnectTimeoutError)
    if isinstance(exc, NoCredentialsError):
        return "No access key and secret are set for this connection."
    if isinstance(exc, (EndpointConnectionError, ConnectTimeoutError)):
        return "Can't reach the MinIO server. Is it running, and is the endpoint right?"
    if isinstance(exc, ClientError):
        code = exc.response.get("Error", {}).get("Code", "")
        return {"InvalidAccessKeyId": "The access key is wrong.",
                "SignatureDoesNotMatch": "The secret key is wrong.",
                "AccessDenied": "This key isn't allowed to read that.",
                "NoSuchBucket": "That bucket doesn't exist."}.get(code, f"MinIO said: {code or exc}")
    return str(exc)


def test_minio(fields):
    """Try a connection (saved or typed). Returns {ok, message, buckets}."""
    conn = dict(fields)
    if conn.get("id") and not conn.get("secret_key"):
        try:
            conn["secret_key"] = store.minio_connection(conn["id"]).get("secret_key", "")
        except StoreError:
            pass
    try:
        client = make_s3_client(conn.get("endpoint"), conn.get("access_key"), conn.get("secret_key"))
        buckets = [b["Name"] for b in client.list_buckets().get("Buckets", [])]
        return {"ok": True, "message": f"Connected. {len(buckets)} bucket(s).", "buckets": buckets}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "message": s3_message(e), "buckets": []}


def browse_minio(conn_id, bucket=None, prefix=""):
    """Buckets, or the folders and files directly under bucket/prefix."""
    conn = store.minio_connection(conn_id)
    client = client_for(conn)
    try:
        if not bucket:
            return {"buckets": [b["Name"] for b in client.list_buckets().get("Buckets", [])]}
        prefix = prefix.strip("/") + "/" if prefix.strip("/") else ""
        folders, audio, files = [], 0, []
        for page in client.get_paginator("list_objects_v2").paginate(
                Bucket=bucket, Prefix=prefix, Delimiter="/"):
            folders += [p["Prefix"] for p in page.get("CommonPrefixes", [])]
            for obj in page.get("Contents", []):
                name = obj["Key"][len(prefix):]
                if not name:
                    continue
                if os.path.splitext(name)[1].lower() in AUDIO_EXTS:
                    audio += 1
                elif name.lower().endswith(".csv"):
                    files.append({"name": name, "key": obj["Key"], "size": obj["Size"]})
        return {"bucket": bucket, "prefix": prefix, "folders": folders, "audio_files": audio,
                "files": files}
    except Exception as e:  # noqa: BLE001
        raise StoreError(s3_message(e)) from e


# ---------------------------------------------------------------------------
# ClearML
# ---------------------------------------------------------------------------

_cml, _cml_lock = {}, threading.Lock()
CLEARML_FIELDS = ("api", "access_key", "secret_key", "s3_endpoint", "s3_access_key",
                  "s3_secret_key")


def _make_clearml(conn):
    return ClearMLClient(*(conn.get(k) or "" for k in CLEARML_FIELDS))


def clearml_for(conn):
    """A cached ClearMLClient for one connection (rebuilt when its settings change)."""
    sig = tuple(conn.get(k) or "" for k in CLEARML_FIELDS)
    with _cml_lock:
        cached = _cml.get(conn["id"])
        if cached and cached[0] == sig:
            return cached[1]
        client = _make_clearml(conn)
        _cml[conn["id"]] = (sig, client)
        return client


def test_clearml(fields):
    """Try a ClearML connection (saved or typed). Returns {ok, message}."""
    conn = dict(fields)
    if conn.get("id"):
        try:
            saved = store.clearml_connection(conn["id"])
            for key in store.CLEARML_SECRETS:
                if not conn.get(key):
                    conn[key] = saved.get(key, "")
        except StoreError:
            pass
    if not str(conn.get("api") or "").startswith(("http://", "https://")):
        return {"ok": False, "message": "The API server address must start with http:// or https://"}
    try:
        return {"ok": True, "message": _make_clearml(conn).ping()}
    except ClearMLError as e:
        return {"ok": False, "message": str(e)}


def clearml_title(conn, ds_id):
    """"Project / name version" for a dataset version; raises StoreError if it can't be read."""
    try:
        ds = clearml_for(conn).dataset(ds_id)
    except ClearMLError as e:
        raise StoreError(str(e)) from e
    match = next((d for d in clearml_for(conn).list_datasets() if d["id"] == ds_id), None)
    project = match["project"] if match else ""
    return " / ".join(x for x in (project, f"{ds.name} {ds.version}".strip()) if x)


_save_plans = {}


def clearml_save_plan(ds, parent_id=None):
    """
    What Save to ClearML would do for a ClearML dataset (save_to_clearml.plan), building on
    parent_id (default: the dataset's version), checked at most every 15 s:
    {name, project, parent_version, version, newer, path, replaces}.
    """
    import save_to_clearml
    src = ds["source"]
    conn = store.clearml_connection(src["connection"])
    parent_id = parent_id or src["dataset_id"]
    key = (conn["id"], parent_id, src.get("folder", ""))
    hit = _save_plans.get(key)
    if hit and time.time() - hit[0] < 15:
        return hit[1]
    plan = save_to_clearml.plan(parent_id, src.get("folder", ""), allow_newer=True,
                                client=clearml_for(conn))
    plan = {k: plan[k] for k in ("name", "project", "parent_version", "version", "newer",
                                 "path", "replaces")}
    _save_plans[key] = (time.time(), plan)
    return plan


def forget_save_plan(ds):
    """A version was saved: every plan may be out of date."""
    _save_plans.clear()


def browse_clearml(conn_id, dataset_id=None, folder=""):
    """The connection's dataset versions, or the folders and files in one dataset folder."""
    conn = store.clearml_connection(conn_id)
    client = clearml_for(conn)
    try:
        if not dataset_id:
            return {"datasets": client.list_datasets()}
        ds = client.dataset(dataset_id)
        folder = folder.strip("/")
        files = [{"name": p.rsplit("/", 1)[-1], "path": p, "size": ds.files[p].get("size")}
                 for p in ds.list(folder, {".csv"}, recursive=False)]
        return {"dataset": {"id": ds.id, "name": ds.name, "version": ds.version},
                "folder": folder, "folders": ds.folders(folder),
                "audio_files": len(ds.list(folder, set(AUDIO_EXTS))), "files": files}
    except ClearMLError as e:
        raise StoreError(str(e)) from e


def browse_local(rel=""):
    """Folders and CSV files directly inside a folder of auditing/, with its audio count."""
    folder = store.local_path(rel or ".")
    if not folder.is_dir():
        raise StoreError(f"{rel} is not a folder.")
    folders, files, audio = [], [], 0
    for p in sorted(folder.iterdir(), key=lambda p: p.name.lower()):
        if p.name.startswith(".") or p.name in ("__pycache__", "node_modules"):
            continue
        if p.is_dir():
            folders.append(p.name)
        elif p.suffix.lower() in AUDIO_EXTS:
            audio += 1
        elif p.suffix.lower() == ".csv":
            files.append({"name": p.name, "path": p.relative_to(ROOT).as_posix(),
                          "size": p.stat().st_size})
    rel = "" if folder == ROOT else folder.relative_to(ROOT).as_posix()
    parent = None if folder == ROOT else ("" if folder.parent == ROOT
                                          else folder.parent.relative_to(ROOT).as_posix())
    return {"path": rel, "parent": parent, "folders": folders, "audio_files": audio,
            "files": files, "root": ROOT.name}


# ---------------------------------------------------------------------------
# A dataset's audio and files
# ---------------------------------------------------------------------------

def audio_dir(ds):
    """The --audio-dir the scripts get for a dataset."""
    src = ds["source"]
    if src["type"] == "local":
        return str(store.local_path(src["path"]))
    if src["type"] == "clearml":
        return make_url(src["dataset_id"], src.get("folder", ""))
    return f"s3://{src['bucket']}/{src['prefix']}"


def script_env(ds):
    """Environment for a script reading this dataset's audio: its MinIO or ClearML connection."""
    src = ds["source"]
    if src["type"] == "clearml":
        conn = store.clearml_connection(src["connection"])
        return {"CLEARML_API_HOST": conn["api"],
                "CLEARML_API_ACCESS_KEY": conn.get("access_key", ""),
                "CLEARML_API_SECRET_KEY": conn.get("secret_key", ""),
                "CLEARML_S3_ENDPOINT": conn.get("s3_endpoint", ""),
                "CLEARML_S3_ACCESS_KEY": conn.get("s3_access_key", ""),
                "CLEARML_S3_SECRET_KEY": conn.get("s3_secret_key", ""),
                "CLEARML_PROXY_BASE": f"/clearml/c/{conn['id']}"}
    if src["type"] != "minio":
        return {}
    conn = store.minio_connection(src["connection"])
    return {"AWS_ACCESS_KEY_ID": conn.get("access_key", ""),
            "AWS_SECRET_ACCESS_KEY": conn.get("secret_key", ""),
            "AWS_ENDPOINT_URL_S3": conn["endpoint"],
            "S3_PROXY_BASE": f"/s3/c/{conn['id']}"}


def count_audio(ds):
    """(number of audio files, problem or None) for a dataset's audio source."""
    try:
        if ds["source"]["type"] == "local":
            files = list_audio(audio_dir(ds), strict=False)
        elif ds["source"]["type"] == "clearml":
            conn = store.clearml_connection(ds["source"]["connection"])
            files = list_audio(audio_dir(ds), strict=False, client=clearml_for(conn))
        else:
            conn = store.minio_connection(ds["source"]["connection"])
            files = list_audio(audio_dir(ds), strict=False, client=client_for(conn))
        return len(files), (None if files else "No audio files found there.")
    except (StoreError, ClearMLError) as e:
        return 0, str(e)
    except Exception as e:  # noqa: BLE001
        return 0, s3_message(e)


def copy_file(ds, ref, target):
    """Copy one of a dataset's CSVs (local, in its bucket, or in its ClearML dataset) to target."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if ref["type"] == "local":
        target.write_bytes(store.local_path(ref["path"]).read_bytes())
        return
    if ref["type"] == "clearml":
        src = ds["source"]
        try:
            client = clearml_for(store.clearml_connection(src["connection"]))
            target.write_bytes(client.dataset(src["dataset_id"]).read(ref["path"]))
        except ClearMLError as e:
            raise StoreError(f"Couldn't read {ref['path']} from ClearML: {e}") from e
        return
    conn = store.minio_connection(ds["source"]["connection"])
    try:
        body = client_for(conn).get_object(Bucket=ds["source"]["bucket"], Key=ref["key"])["Body"]
        target.write_bytes(body.read())
    except Exception as e:  # noqa: BLE001
        raise StoreError(f"Couldn't read {ref['key']} from MinIO: {s3_message(e)}") from e


def count_rows(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return max(sum(1 for line in fh if line.strip()) - 1, 0)
    except OSError:
        return None


# ---------------------------------------------------------------------------
# Model catalogue gateways
# ---------------------------------------------------------------------------

_cat, _cat_lock = {}, threading.Lock()
CATALOGUE_TTL = 10


def _as_list(body):
    if isinstance(body, list):
        return body
    if isinstance(body, dict):
        for key in ("models", "data", "items", "results"):
            if isinstance(body.get(key), list):
                return body[key]
    return []


def _model_record(r):
    """One catalogue entry -> the fields the app uses (tolerant of the exact schema)."""
    caps = r.get("capabilities") if isinstance(r.get("capabilities"), dict) else {}
    tasks = r.get("tasks") or r.get("task") or []
    tasks = [tasks] if isinstance(tasks, str) else list(tasks)
    return {"id": r.get("id") or r.get("name"),
            "name": r.get("display_name") or r.get("id") or r.get("name"),
            "tags": [t for t in r.get("tags") or [] if isinstance(t, str)],
            "tasks": tasks,
            "status": caps.get("status") or r.get("status") or "",
            "parent": r.get("parent_id") or r.get("derived_from") or None,
            "languages": caps.get("languages") or r.get("languages") or []}


def gateway_catalogue(url, fresh=False):
    """{ok, message, models}: the gateway's speech (asr) models, cached a few seconds.
    Reads the catalogue only, so it never starts a model."""
    with _cat_lock:
        cached = _cat.get(url)
        if cached and not fresh and time.time() - cached[0] < CATALOGUE_TTL:
            return cached[1]
    try:
        r = requests.get(f"{url}/api/models", params={"task": "asr"}, timeout=5)
        r.raise_for_status()
        models = [_model_record(m) for m in _as_list(r.json()) if isinstance(m, dict)]
        models = [m for m in models if m["id"] and (not m["tasks"] or "asr" in m["tasks"])]
        result = {"ok": True, "models": models,
                  "message": f"Answering. {len(models)} speech model{'s' if len(models) != 1 else ''}."}
    except Exception as e:  # noqa: BLE001
        msg = ("Not answering. Is the gateway running, and is the address right?"
               if isinstance(e, requests.ConnectionError) else f"The gateway said: {str(e)[:160]}")
        result = {"ok": False, "models": [], "message": msg}
    with _cat_lock:
        _cat[url] = (time.time(), result)
    return result


def gateway_model(url, model_id):
    """(catalogue entry or None, catalogue result) for one model."""
    cat = gateway_catalogue(url)
    return next((m for m in cat["models"] if m["id"] == model_id), None), cat


_gpu = None


def gpu_available():
    """Whether local models can use an NVIDIA GPU (nvidia-smi lists one), checked once."""
    global _gpu
    if _gpu is None:
        import shutil
        import subprocess
        try:
            out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10)
            _gpu = out.returncode == 0 and "GPU" in out.stdout
        except (OSError, subprocess.SubprocessError):
            _gpu = bool(shutil.which("nvidia-smi")) and False
    return _gpu
