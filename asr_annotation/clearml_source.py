"""
Read a ClearML dataset in place: list its files and read any one of them,
without downloading the dataset.

A dataset is addressed as

    clearml://<dataset id>                   every file in the dataset version
    clearml://<dataset id>/<sub/folder>      only the files under that folder

ClearML keeps a dataset version as a file list (the "state" artifact) plus its
files packed into zip "chunks" (artifacts data, data_001, ...) on its file
server or in S3. A file is read by fetching just its bytes from the right zip
with HTTP range requests (or S3 ranged GETs): the zip's directory once per
chunk, then one request per file. Files added to a dataset as links
(add_external_files) are read from wherever the link points.

Credentials, in this order:
    the ClearMLClient arguments (the web app passes each connection's), else
    CLEARML_API_HOST, CLEARML_API_ACCESS_KEY, CLEARML_API_SECRET_KEY  (ClearML's
    standard variables), else ~/clearml.conf (or CLEARML_CONFIG_FILE).
Chunks in S3 / MinIO use CLEARML_S3_ENDPOINT, CLEARML_S3_ACCESS_KEY and
CLEARML_S3_SECRET_KEY if set, else boto3's usual chain (AWS_* variables).
Chunks anywhere else (gs://, azure://) fall back to ClearML's own download
(the clearml package, configured by clearml.conf).

Files read are also kept in a local cache with a size cap, so the same audio isn't
fetched again for every model or every replay, but a dataset bigger than the disk
still works (the least recently used files are dropped):

    CLEARML_AUDIO_CACHE_DIR   default ~/.cache/asr_annotation/clearml
    CLEARML_AUDIO_CACHE_GB    default 20; 0 turns the cache off

Cached files are named by their SHA-256 (ClearML's own file hash), so a file shared by
several dataset versions is stored once, and every file is checked against its hash.
"""

import io
import os
import re
import time
import zlib
import hashlib
import struct
import zipfile
import threading
from functools import lru_cache
from pathlib import Path, PurePosixPath
from urllib.parse import quote, urlparse

import requests

SCHEME = "clearml://"
TIMEOUT = (5, 60)


class ClearMLError(RuntimeError):
    """A ClearML failure, with a message fit to show a user."""


def is_clearml(path):
    return str(path).startswith(SCHEME)


def parse_url(url):
    """clearml://<id>/<folder> -> (id, "folder" or "")."""
    rest = str(url)[len(SCHEME):]
    ds_id, _, folder = rest.partition("/")
    if not ds_id:
        raise ValueError(f"{url}: expected clearml://<dataset id>[/<folder>]")
    return ds_id, folder.strip("/")


def make_url(ds_id, folder=""):
    folder = str(folder or "").strip("/")
    return f"{SCHEME}{ds_id}/{folder}" if folder else f"{SCHEME}{ds_id}"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def read_config_file(path=None):
    """{api, web, files, access_key, secret_key} from a clearml.conf (missing keys left out)."""
    path = Path(path or os.environ.get("CLEARML_CONFIG_FILE") or Path.home() / "clearml.conf")
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return {}
    out = {}
    for key, field in (("api_server", "api"), ("web_server", "web"), ("files_server", "files"),
                       ("access_key", "access_key"), ("secret_key", "secret_key")):
        m = re.search(rf'"?{key}"?\s*[:=]\s*"?([^"\s,}}]+)"?', text)
        if m:
            out[field] = m.group(1)
    return out


def env_config():
    """The scripts' connection: ClearML's environment variables, else ~/clearml.conf."""
    conf = read_config_file()
    return {"api": os.environ.get("CLEARML_API_HOST") or conf.get("api", ""),
            "access_key": os.environ.get("CLEARML_API_ACCESS_KEY") or conf.get("access_key", ""),
            "secret_key": os.environ.get("CLEARML_API_SECRET_KEY") or conf.get("secret_key", ""),
            "s3_endpoint": os.environ.get("CLEARML_S3_ENDPOINT", ""),
            "s3_access_key": os.environ.get("CLEARML_S3_ACCESS_KEY", ""),
            "s3_secret_key": os.environ.get("CLEARML_S3_SECRET_KEY", "")}


# ---------------------------------------------------------------------------
# Reading byte ranges from storage
# ---------------------------------------------------------------------------

def _s3_location(uri, endpoint=None):
    """s3://host:port/bucket/key (ClearML's form for MinIO) or s3://bucket/key -> (endpoint, bucket, key)."""
    parts = uri[len("s3://"):].split("/", 2)
    if len(parts) == 3 and (":" in parts[0] or "." in parts[0]):
        host, bucket, key = parts
        return endpoint or f"http://{host}", bucket, key
    bucket, _, key = uri[len("s3://"):].partition("/")
    return endpoint or None, bucket, key


class _Storage:
    """Fetches byte ranges of artifact and link URLs for one connection."""

    def __init__(self, client):
        self.client = client
        self._s3 = {}
        self._local = {}
        self._lock = threading.Lock()

    def _s3_client(self, endpoint):
        with self._lock:
            if endpoint not in self._s3:
                from audio_source import make_s3_client
                c = self.client
                self._s3[endpoint] = make_s3_client(endpoint, c.s3_access_key or None,
                                                    c.s3_secret_key or None)
            return self._s3[endpoint]

    def size(self, uri, auth):
        if uri.startswith(("http://", "https://")):
            r = self.client._http("HEAD", uri, auth)
            return int(r.headers["Content-Length"])
        if uri.startswith("s3://"):
            endpoint, bucket, key = _s3_location(uri, self.client.s3_endpoint)
            return self._s3_client(endpoint).head_object(Bucket=bucket, Key=key)["ContentLength"]
        return os.path.getsize(self._local_copy(uri))

    def read(self, uri, start=None, end=None, auth=False):
        """Bytes [start, end] (inclusive) of uri, or all of it."""
        rng = None if start is None else f"bytes={start}-{end}"
        if uri.startswith(("http://", "https://")):
            r = self.client._http("GET", uri, auth, headers={"Range": rng} if rng else {})
            return r.content
        if uri.startswith("s3://"):
            endpoint, bucket, key = _s3_location(uri, self.client.s3_endpoint)
            kwargs = {"Bucket": bucket, "Key": key, **({"Range": rng} if rng else {})}
            try:
                return self._s3_client(endpoint).get_object(**kwargs)["Body"].read()
            except Exception as e:  # noqa: BLE001
                raise ClearMLError(f"Couldn't read {uri} from S3: {e}") from e
        with open(self._local_copy(uri), "rb") as fh:
            if start is None:
                return fh.read()
            fh.seek(start)
            return fh.read(end - start + 1)

    def _local_copy(self, uri):
        """Any other storage: let ClearML download it (needs the clearml package and its config)."""
        if uri.startswith("file://"):
            return urlparse(uri).path
        with self._lock:
            if uri not in self._local:
                try:
                    from clearml import StorageManager
                except ImportError as e:
                    raise ClearMLError(f"{uri}: this storage needs the clearml package "
                                       "(pip install clearml).") from e
                path = StorageManager.get_local_copy(uri, extract_archive=False)
                if not path:
                    raise ClearMLError(f"ClearML couldn't download {uri}. Check the storage "
                                       "credentials in clearml.conf.")
                self._local[uri] = path
            return self._local[uri]


class _RangeFile(io.RawIOBase):
    """A read-only seekable file over a remote object, for zipfile to read the directory."""

    def __init__(self, storage, uri, auth):
        self.storage, self.uri, self.auth = storage, uri, auth
        self.size = storage.size(uri, auth)
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def readinto(self, buf):
        if self.pos >= self.size or not len(buf):
            return 0
        end = min(self.pos + len(buf), self.size) - 1
        data = self.storage.read(self.uri, self.pos, end, self.auth)
        buf[:len(data)] = data
        self.pos += len(data)
        return len(data)


class _Chunk:
    """One zip chunk of a dataset: its directory, read once, then one request per file."""

    def __init__(self, storage, uri, auth):
        self.storage, self.uri, self.auth = storage, uri, auth
        self._members = None
        self._lock = threading.Lock()

    def members(self):
        with self._lock:
            if self._members is None:
                raw = _RangeFile(self.storage, self.uri, self.auth)
                with zipfile.ZipFile(io.BufferedReader(raw, 1 << 16)) as z:
                    self._members = {i.filename: i for i in z.infolist()}
            return self._members

    def read(self, name):
        info = self.members().get(name)
        if info is None:
            raise ClearMLError(f"{name} is missing from {self.uri}.")
        # Local header (30 bytes + name + extra), then the data: fetch both in one request,
        # guessing the extra field is no longer than the central directory's copy + 256.
        guess = 30 + len(info.orig_filename.encode()) + len(info.extra) + 256
        start = info.header_offset
        blob = self.storage.read(self.uri, start, start + guess + info.compress_size - 1, self.auth)
        if blob[:4] != b"PK\x03\x04":
            raise ClearMLError(f"{self.uri}: bad zip entry for {name}.")
        name_len, extra_len = struct.unpack("<HH", blob[26:30])
        offset = 30 + name_len + extra_len
        data = blob[offset:offset + info.compress_size]
        if len(data) < info.compress_size:  # the extra field was longer than guessed
            data = self.storage.read(self.uri, start + offset,
                                     start + offset + info.compress_size - 1, self.auth)
        if info.compress_type == zipfile.ZIP_STORED:
            out = data
        elif info.compress_type == zipfile.ZIP_DEFLATED:
            out = zlib.decompressobj(-15).decompress(data)
        else:  # rare: let zipfile handle bzip2 / lzma
            raw = _RangeFile(self.storage, self.uri, self.auth)
            with zipfile.ZipFile(io.BufferedReader(raw, 1 << 16)) as z:
                out = z.read(name)
        if zlib.crc32(out) & 0xFFFFFFFF != info.CRC:
            raise ClearMLError(f"{name}: checksum mismatch reading {self.uri}.")
        return out


# ---------------------------------------------------------------------------
# Local cache of file contents, capped in size
# ---------------------------------------------------------------------------

class FileCache:
    """
    Files by SHA-256 under one folder, at most cap_bytes in all. Reading a file marks
    it recently used; when a write takes the total over the cap, the least recently
    used files are deleted until it is back under 90% of the cap. Several processes
    (the web app and its scripts) can share the folder: writes are atomic, and a file
    deleted by another process is simply a miss.
    """

    def __init__(self, folder, cap_bytes):
        self.folder = Path(folder)
        self.cap = int(cap_bytes)
        self._total = None          # this process's estimate of the folder's size
        self._lock = threading.Lock()

    @property
    def enabled(self):
        return self.cap > 0

    def _path(self, key):
        return self.folder / key[:2] / key

    def get(self, key):
        if not self.enabled or not key:
            return None
        path = self._path(key)
        try:
            data = path.read_bytes()
        except OSError:
            return None
        if hashlib.sha256(data).hexdigest() != key:    # damaged: drop it
            try:
                path.unlink()
            except OSError:
                pass
            return None
        try:
            os.utime(path)                             # mark as recently used
        except OSError:
            pass
        return data

    def put(self, key, data):
        if not self.enabled or not key or len(data) > self.cap:
            return
        if hashlib.sha256(data).hexdigest() != key:
            return                                      # not what the dataset says: don't keep it
        path = self._path(key)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f".{key}.{os.getpid()}.{threading.get_ident()}.tmp")
            tmp.write_bytes(data)
            tmp.replace(path)
        except OSError:
            return
        with self._lock:
            if self._total is None:
                self._total = self.size()
            else:
                self._total += len(data)
            if self._total > self.cap:
                self._total = self.evict(int(self.cap * 0.9))

    def _files(self):
        out = []
        if not self.folder.is_dir():
            return out
        for sub in self.folder.iterdir():
            if not sub.is_dir():
                continue
            for f in sub.iterdir():
                if f.name.startswith("."):
                    if time.time() - f.stat().st_mtime > 3600:   # an abandoned write
                        try:
                            f.unlink()
                        except OSError:
                            pass
                    continue
                try:
                    st = f.stat()
                except OSError:
                    continue
                out.append((st.st_mtime, st.st_size, f))
        return out

    def size(self):
        return sum(size for _, size, _ in self._files())

    def evict(self, target):
        """Delete the least recently used files until the cache is at most target bytes."""
        files = sorted(self._files())
        total = sum(size for _, size, _ in files)
        for _, size, f in files:
            if total <= target:
                break
            try:
                f.unlink()
                total -= size
            except OSError:
                pass
        return total

    def stats(self):
        files = self._files()
        return {"folder": str(self.folder), "cap_bytes": self.cap, "files": len(files),
                "bytes": sum(size for _, size, _ in files)}


def default_cache():
    folder = (os.environ.get("CLEARML_AUDIO_CACHE_DIR")
              or Path.home() / ".cache" / "asr_annotation" / "clearml")
    gb = float(os.environ.get("CLEARML_AUDIO_CACHE_GB", "20") or 0)
    return FileCache(folder, gb * 1024 ** 3)


# ---------------------------------------------------------------------------
# The API client and datasets
# ---------------------------------------------------------------------------

class Dataset:
    """One dataset version: its files (relative path -> entry) and how to read each."""

    def __init__(self, client, ds_id, task, files):
        self.client, self.id, self.task = client, ds_id, task
        self.files = files      # path -> {"size", "chunk": _Chunk, "link": url}
        self.name = task.get("name", ds_id)
        self.version = ((task.get("runtime") or {}).get("version")
                        or (((task.get("hyperparams") or {}).get("properties") or {})
                            .get("version") or {}).get("value") or "")

    def list(self, folder="", extensions=None, recursive=True):
        """Sorted relative paths under folder (optionally only these extensions)."""
        folder = folder.strip("/")
        prefix = folder + "/" if folder else ""
        out = []
        for path in self.files:
            if not path.startswith(prefix):
                continue
            rest = path[len(prefix):]
            if not recursive and "/" in rest:
                continue
            if extensions and os.path.splitext(path)[1].lower() not in extensions:
                continue
            out.append(path)
        return sorted(out)

    def folders(self, folder=""):
        """The subfolders directly under folder."""
        prefix = folder.strip("/") + "/" if folder.strip("/") else ""
        return sorted({p[len(prefix):].split("/", 1)[0] for p in self.files
                       if p.startswith(prefix) and "/" in p[len(prefix):]})

    def read(self, path):
        """A file's bytes: from the local cache if it's there, else from ClearML's storage."""
        entry = self.files.get(path)
        if entry is None:
            raise ClearMLError(f"{path} is not in dataset {self.name} ({self.id}).")
        cache = self.client.cache
        key = entry.get("hash")
        data = cache.get(key) if cache else None
        if data is not None:
            return data
        if entry.get("link"):
            data = self.client.storage.read(entry["link"], auth=self.client._is_ours(entry["link"]))
        else:
            data = entry["chunk"].read(path)
        if cache:
            cache.put(key, data)
        return data


class ClearMLClient:
    """The ClearML API for one server and key, with read access to its datasets."""

    def __init__(self, api, access_key, secret_key, s3_endpoint="", s3_access_key="",
                 s3_secret_key="", cache="default"):
        if not api:
            raise ClearMLError("No ClearML API server is set (CLEARML_API_HOST or clearml.conf).")
        self.api = api.rstrip("/")
        self.access_key, self.secret_key = access_key, secret_key
        self.s3_endpoint, self.s3_access_key, self.s3_secret_key = (
            s3_endpoint, s3_access_key, s3_secret_key)
        self.storage = _Storage(self)
        self.cache = default_cache() if cache == "default" else cache   # None: no cache
        self._token = None
        self._hosts = set()            # hosts that serve this server's artifacts (send the token)
        self._datasets = {}
        self._lock = threading.Lock()
        self._session = requests.Session()

    # --- HTTP ---------------------------------------------------------------

    def _login(self):
        try:
            r = self._session.post(f"{self.api}/auth.login", auth=(self.access_key, self.secret_key),
                                   timeout=TIMEOUT)
        except requests.RequestException as e:
            raise ClearMLError(f"Can't reach the ClearML API server at {self.api}. Is it running, "
                               "and is the address right?") from e
        if r.status_code in (401, 403):
            raise ClearMLError("ClearML refused the access key and secret.")
        if not r.ok:
            raise ClearMLError(f"ClearML login failed ({r.status_code}): {r.text[:200]}")
        self._token = r.json()["data"]["token"]
        return self._token

    def token(self):
        return self._token or self._login()

    def call(self, endpoint, body=None):
        for attempt in (1, 2):
            try:
                r = self._session.post(f"{self.api}/{endpoint}", json=body or {}, timeout=TIMEOUT,
                                       headers={"Authorization": f"Bearer {self.token()}"})
            except requests.RequestException as e:
                raise ClearMLError(f"Can't reach the ClearML API server at {self.api}.") from e
            if r.status_code == 401 and attempt == 1:
                self._token = None
                continue
            if not r.ok:
                try:
                    msg = r.json()["meta"]["result_msg"]
                except Exception:  # noqa: BLE001
                    msg = r.text[:200]
                raise ClearMLError(f"ClearML {endpoint}: {msg}")
            return r.json()["data"]

    def _is_ours(self, url):
        return urlparse(url).netloc in self._hosts

    def _http(self, method, url, auth, headers=None):
        for attempt in (1, 2):
            h = dict(headers or {})
            if auth:
                h["Authorization"] = f"Bearer {self.token()}"
            try:
                r = self._session.request(method, url, headers=h, timeout=TIMEOUT)
            except requests.RequestException as e:
                raise ClearMLError(f"Can't reach {urlparse(url).netloc} (ClearML file server?)") from e
            if r.status_code == 401 and auth and attempt == 1:
                self._token = None
                continue
            if r.status_code == 401:
                raise ClearMLError(f"The file server at {urlparse(url).netloc} refused the key.")
            if not r.ok:
                raise ClearMLError(f"{url}: HTTP {r.status_code}")
            return r

    # --- Browsing -------------------------------------------------------------

    def ping(self):
        """Log in and count the datasets; returns a message (raises ClearMLError on failure)."""
        n = len(self.list_datasets())
        return f"Connected. {n} dataset version{'s' if n != 1 else ''}."

    def list_datasets(self):
        """Every finished dataset version: [{id, name, project, version, files, size, status, updated}]."""
        tasks = self.call("tasks.get_all", {
            "system_tags": ["dataset"], "type": ["data_processing"], "search_hidden": True,
            "status": ["completed", "published"], "order_by": ["-last_update"],
            "only_fields": ["id", "name", "project", "runtime", "hyperparams", "status",
                            "last_update"]})["tasks"]
        ids = sorted({t["project"] for t in tasks if t.get("project")})
        names = {}
        if ids:
            for p in self.call("projects.get_all", {"id": ids, "search_hidden": True,
                                                    "only_fields": ["id", "name"]})["projects"]:
                names[p["id"]] = p["name"]
        out = []
        for t in tasks:
            rt = t.get("runtime") or {}
            project = names.get(t.get("project"), "")
            project = re.sub(r"/\.datasets(/.*)?$", "", project)   # "ASR/.datasets/x" -> "ASR"
            version = rt.get("version") or (((t.get("hyperparams") or {}).get("properties") or {})
                                            .get("version") or {}).get("value") or ""
            out.append({"id": t["id"], "name": t["name"], "project": project, "version": version,
                        "files": rt.get("ds_file_count"), "links": rt.get("ds_link_count"),
                        "size": rt.get("ds_total_size"), "status": t.get("status"),
                        "updated": t.get("last_update")})
        return out

    def versions(self, ds_id):
        """
        Every finished version of ds_id's dataset (same project and name), oldest first:
        [{id, version, status, updated, tags}].
        """
        task = self._task(ds_id)
        tasks = self.call("tasks.get_all", {
            "system_tags": ["dataset"], "type": ["data_processing"], "search_hidden": True,
            "project": [task.get("project")], "name": f"^{re.escape(task.get('name', ''))}$",
            "status": ["completed", "published"],
            "only_fields": ["id", "name", "runtime", "hyperparams", "status", "last_update",
                            "tags"]})["tasks"]
        out = []
        for t in tasks:
            if t.get("name") != task.get("name"):
                continue
            rt = t.get("runtime") or {}
            version = rt.get("version") or (((t.get("hyperparams") or {}).get("properties") or {})
                                            .get("version") or {}).get("value") or ""
            out.append({"id": t["id"], "version": version, "status": t.get("status"),
                        "updated": t.get("last_update"), "tags": t.get("tags") or []})
        return sorted(out, key=lambda v: (version_key(v["version"]), v["updated"] or ""))

    def _task(self, ds_id):
        try:
            return self.call("tasks.get_by_id", {"task": ds_id})["task"]
        except ClearMLError as e:
            raise ClearMLError(f"There is no ClearML dataset {ds_id}: {e}") from e

    def _artifacts(self, task):
        arts = {a["key"]: a["uri"] for a in (task.get("execution") or {}).get("artifacts") or []}
        for uri in arts.values():
            if uri.startswith(("http://", "https://")):
                self._hosts.add(urlparse(uri).netloc)
        return arts

    def dataset(self, ds_id):
        """The Dataset with this id (cached: a finished version never changes)."""
        with self._lock:
            if ds_id in self._datasets:
                return self._datasets[ds_id]
        task = self._task(ds_id)
        if "dataset" not in (task.get("system_tags") or []):
            raise ClearMLError(f"{ds_id} is a ClearML task, not a dataset.")
        if task.get("status") not in ("completed", "published"):
            raise ClearMLError(f"Dataset {task.get('name')} ({ds_id}) isn't finished "
                               f"(status: {task.get('status')}). Finalize it first.")
        arts = self._artifacts(task)
        if "state" not in arts:
            raise ClearMLError(f"Dataset {task.get('name')} has no file list (state artifact).")
        state = self._json(arts["state"])
        chunk_uris = {ds_id: arts}
        chunks = {}

        def chunk(parent_id, artifact_name):
            if parent_id not in chunk_uris:
                chunk_uris[parent_id] = self._artifacts(self._task(parent_id))
            uri = chunk_uris[parent_id].get(artifact_name)
            if not uri:
                raise ClearMLError(f"Dataset {parent_id} has no artifact {artifact_name}.")
            if uri not in chunks:
                chunks[uri] = _Chunk(self.storage, uri, self._is_ours(uri))
            return chunks[uri]

        files = {}
        for e in state.get("dataset_file_entries") or []:
            files[e["relative_path"]] = {
                "size": e.get("size"), "hash": e.get("hash"),
                "chunk": chunk(e.get("parent_dataset_id") or ds_id, e.get("artifact_name") or "data")}
        for e in state.get("dataset_link_entries") or []:
            files[e["relative_path"]] = {"size": e.get("size"), "hash": e.get("hash"),
                                         "link": e["link"]}
        ds = Dataset(self, ds_id, task, files)
        with self._lock:
            self._datasets[ds_id] = ds
        return ds

    def _json(self, uri):
        import json
        return json.loads(self.storage.read(uri, auth=self._is_ours(uri)))


def version_key(version):
    """A version string as a sortable tuple: "1.0.10" -> (1, 0, 10); not numeric -> ()."""
    try:
        return tuple(int(x) for x in str(version).split("."))
    except ValueError:
        return ()


def next_version(versions):
    """The patch after the highest of these version strings: 1.0.1 -> 1.0.2 (none: 1.0.0)."""
    nums = [version_key(v) for v in versions if version_key(v)]
    if not nums:
        return "1.0.0"
    top = list(max(nums)) + [0] * (3 - len(max(nums)))
    top[-1] += 1
    return ".".join(map(str, top))


@lru_cache(maxsize=1)
def default_client():
    """The scripts' client, from the environment or ~/clearml.conf."""
    c = env_config()
    return ClearMLClient(c["api"], c["access_key"], c["secret_key"], c["s3_endpoint"],
                         c["s3_access_key"], c["s3_secret_key"])


# ---------------------------------------------------------------------------
# What audio_source uses
# ---------------------------------------------------------------------------

def list_files(url, extensions=None, recursive=True, client=None):
    """Sorted clearml://<id>/<path> URLs of the files under a clearml:// folder."""
    ds_id, folder = parse_url(url)
    ds = (client or default_client()).dataset(ds_id)
    return [make_url(ds_id, p) for p in ds.list(folder, extensions, recursive)]


def read_file(url, client=None):
    ds_id, path = parse_url(url)
    return (client or default_client()).dataset(ds_id).read(path)


def proxy_base():
    """Where review pages point ClearML audio: the web app sets CLEARML_PROXY_BASE."""
    base = os.environ.get("CLEARML_PROXY_BASE", "").rstrip("/")
    return base or None


def proxy_url(url):
    base = proxy_base()
    if not base:
        return None
    ds_id, path = parse_url(url)
    return f"{base}/{ds_id}/{quote(path)}"


def relative(url):
    """clearml://<id>/<path> -> <path>, as a PurePosixPath."""
    return PurePosixPath(parse_url(url)[1])
