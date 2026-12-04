"""
Where the audio comes from: a local folder, an S3 / MinIO prefix, or a ClearML dataset.

Every script that takes --audio-dir accepts either:

    ../DATA/nsc_test                    a local folder (searched recursively)
    s3://audio-datasets/nsc_test/       a bucket and prefix on the S3 endpoint
    clearml://<dataset id>[/folder]     a ClearML dataset version, read in place
                                        (see clearml_source.py for its settings)

S3 settings come from the environment (boto3's usual credential chain):

    AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY   e.g. the MinIO root user
    AWS_ENDPOINT_URL_S3 or AWS_ENDPOINT_URL     default http://localhost:9000
                                                (DATA/hosting/docker-compose.yml)

Audio is streamed into memory; nothing is written to disk. boto3 is only
imported when an s3:// path is used, so local-only use does not need it.

The HTML review pages need a URL the browser can play. For S3 audio, audio_src()
gives either:

    proxy       /s3/<bucket>/<key>: played through the web app (webapp/), which
                fetches it from S3. Only works when the page is opened there.
    presigned   a signed URL straight to the S3 endpoint, valid for 7 days (the
                S3 maximum). Works anywhere the browser can reach the endpoint.

ClearML audio plays through the web app (CLEARML_PROXY_BASE, which it sets);
without it the audio is embedded in the page.

Clip names (the file_name column of every CSV): a clip is named by its bare file
name, unless two clips under the audio dir share one (train/0001.wav and
test/0001.wav); then every clip is named by its path below the audio dir
(train/0001.wav). Flat folders, and nested ones with unique names like LibriSpeech,
keep bare names. find_audio accepts either form.
"""

import io
import os
import base64
import mimetypes
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote

AUDIO_EXTS = (".flac", ".wav", ".mp3", ".ogg", ".m4a")
DEFAULT_ENDPOINT = "http://localhost:9000"
S3_LINK_MODES = ("presigned", "proxy")
PRESIGN_SECONDS = 7 * 24 * 3600


def is_s3(path):
    return str(path).startswith("s3://")


def is_clearml(path):
    return str(path).startswith("clearml://")


def is_remote(path):
    return is_s3(path) or is_clearml(path)


def parse_s3(url):
    """s3://bucket/some/prefix -> ("bucket", "some/prefix/"). The prefix is "" or ends in "/"."""
    rest = str(url)[len("s3://"):]
    bucket, _, prefix = rest.partition("/")
    if not bucket:
        raise ValueError(f"{url}: expected s3://<bucket>/<prefix>")
    prefix = prefix.strip("/")
    return bucket, (prefix + "/") if prefix else ""


def s3_endpoint():
    return (os.environ.get("AWS_ENDPOINT_URL_S3") or os.environ.get("AWS_ENDPOINT_URL")
            or DEFAULT_ENDPOINT)


def make_s3_client(endpoint=None, access_key=None, secret_key=None):
    """An S3 client for one endpoint; keys default to boto3's credential chain."""
    import boto3
    from botocore.config import Config

    return boto3.client(
        "s3",
        endpoint_url=endpoint or s3_endpoint(),
        aws_access_key_id=access_key or None,
        aws_secret_access_key=secret_key or None,
        region_name=os.environ.get("AWS_DEFAULT_REGION", "us-east-1"),
        config=Config(connect_timeout=5, read_timeout=60, retries={"max_attempts": 2},
                      signature_version="s3v4"),
    )


@lru_cache(maxsize=1)
def s3_client():
    """The client the scripts use: endpoint and keys from the environment."""
    return make_s3_client()


def s3_proxy_base():
    """Where --s3-links proxy points: the web app sets S3_PROXY_BASE per connection."""
    return os.environ.get("S3_PROXY_BASE", "/s3").rstrip("/")


def _s3_error(exc, url):
    """A readable message for the usual S3 failures."""
    from botocore.exceptions import ClientError, EndpointConnectionError, NoCredentialsError

    if isinstance(exc, NoCredentialsError):
        return RuntimeError(f"{url}: no S3 credentials. Set AWS_ACCESS_KEY_ID and "
                            "AWS_SECRET_ACCESS_KEY (for MinIO, its root user and password).")
    if isinstance(exc, EndpointConnectionError):
        return RuntimeError(f"{url}: cannot reach the S3 endpoint {s3_endpoint()}. Is MinIO "
                            "running? Set AWS_ENDPOINT_URL_S3 for another endpoint.")
    if isinstance(exc, ClientError):
        return RuntimeError(f"{url}: {exc.response.get('Error', {}).get('Code', '')} {exc}")
    return exc


class AudioFile:
    """
    One audio file, local, on S3 or in ClearML. `name` is its file_name in CSVs (see the
    module docstring); `path` is its path below the listed audio dir.
    """

    def __init__(self, location, name=None, path=None):
        self.location = location            # Path, "s3://bucket/key" or "clearml://<id>/<path>"
        self.name = name or (Path(location).name if not is_remote(location)
                             else str(location).rsplit("/", 1)[-1])
        self.path = path or self.name

    @property
    def is_s3(self):
        return is_s3(self.location)

    @property
    def is_clearml(self):
        return is_clearml(self.location)

    @property
    def is_remote(self):
        return is_remote(self.location)

    @property
    def bucket_key(self):
        bucket, _, key = str(self.location)[len("s3://"):].partition("/")
        return bucket, key

    def read_bytes(self):
        if self.is_clearml:
            import clearml_source
            return clearml_source.read_file(self.location)
        if not self.is_s3:
            return Path(self.location).read_bytes()
        bucket, key = self.bucket_key
        try:
            return s3_client().get_object(Bucket=bucket, Key=key)["Body"].read()
        except Exception as e:  # noqa: BLE001 - re-raised with a clearer message
            raise _s3_error(e, self.location) from e

    def __str__(self):
        return str(self.location)

    def __repr__(self):
        return f"AudioFile({str(self.location)!r})"


def _list_s3(url, extensions, recursive, client=None):
    bucket, prefix = parse_s3(url)
    kwargs = {"Bucket": bucket, "Prefix": prefix}
    if not recursive:
        kwargs["Delimiter"] = "/"
    files = []
    try:
        for page in (client or s3_client()).get_paginator("list_objects_v2").paginate(**kwargs):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                if os.path.splitext(key)[1].lower() in extensions:
                    files.append(AudioFile(f"s3://{bucket}/{key}"))
    except Exception as e:  # noqa: BLE001
        raise _s3_error(e, url) from e
    return sorted(files, key=lambda f: str(f.location))


def _list_clearml(url, extensions, recursive, client=None):
    import clearml_source
    return [AudioFile(u) for u in clearml_source.list_files(url, extensions, recursive, client)]


def _list_local(audio_dir, extensions, recursive):
    root = Path(audio_dir)
    pattern = "**/*" if recursive else "*"
    return [AudioFile(p) for p in sorted(root.glob(pattern))
            if p.is_file() and p.suffix.lower() in extensions]


def _below(f, audio_dir):
    """f's path below audio_dir, with / separators."""
    if f.is_s3:
        return f.bucket_key[1][len(parse_s3(audio_dir)[1]):]
    if f.is_clearml:
        import clearml_source
        folder = clearml_source.parse_url(audio_dir)[1].strip("/")
        path = clearml_source.parse_url(f.location)[1]
        return path[len(folder) + 1:] if folder else path
    return Path(f.location).relative_to(Path(audio_dir)).as_posix()


def name_clips(files, audio_dir):
    """Set each file's .path, and its .name: the bare name, or the path if bare names repeat."""
    for f in files:
        f.path = _below(f, audio_dir)
    bare = [f.path.rsplit("/", 1)[-1] for f in files]
    by_path = len(set(bare)) < len(bare)
    for f, b in zip(files, bare):
        f.name = f.path if by_path else b
    return files


def list_audio(audio_dir, extensions=AUDIO_EXTS, recursive=True, strict=True, client=None):
    """
    Sorted list of AudioFile under a local folder, s3:// prefix or clearml:// folder
    (sorted for a stable row order), each named as the module docstring says.
    strict: raise if none are found.
    client: the S3 client (or ClearMLClient, for clearml://) to list with (default: from
    the environment).
    """
    exts = {e.lower() for e in extensions}
    files = (_list_s3(audio_dir, exts, recursive, client) if is_s3(audio_dir)
             else _list_clearml(audio_dir, exts, recursive, client) if is_clearml(audio_dir)
             else _list_local(audio_dir, exts, recursive))
    if strict and not files:
        raise RuntimeError(f"No audio files {sorted(exts)} found under {audio_dir}")
    return name_clips(files, audio_dir)


def index_audio(files):
    """
    file_name -> AudioFile for listed files, under every name a CSV may use for them: the
    clip name, the path below the audio dir, and the bare file name where it is unique.
    """
    found, bare = {}, {}
    for f in files:
        bare.setdefault(f.path.rsplit("/", 1)[-1], []).append(f)
    for f in files:
        found.setdefault(f.name, f)
        found.setdefault(f.path, f)
    for b, fs in bare.items():
        if len(fs) == 1:
            found.setdefault(b, fs[0])
    return found


def find_audio(audio_dir, extensions=AUDIO_EXTS + (".opus",), client=None):
    """file name -> AudioFile for every audio file under audio_dir (see index_audio)."""
    return index_audio(list_audio(audio_dir, extensions, strict=False, client=client))


def audio_dir_exists(audio_dir):
    """True if a local folder exists, or an s3:// prefix or clearml:// folder holds a file."""
    if is_clearml(audio_dir):
        import clearml_source
        return bool(clearml_source.list_files(audio_dir))
    if not is_s3(audio_dir):
        return Path(audio_dir).is_dir()
    bucket, prefix = parse_s3(audio_dir)
    try:
        resp = s3_client().list_objects_v2(Bucket=bucket, Prefix=prefix, MaxKeys=1)
    except Exception as e:  # noqa: BLE001
        raise _s3_error(e, audio_dir) from e
    return resp.get("KeyCount", 0) > 0


def load_audio(f, target_sr=16000):
    """Read an audio file (AudioFile, Path, s3:// or clearml:// string) as mono float32 at target_sr."""
    import soundfile as sf

    if not isinstance(f, AudioFile):
        f = AudioFile(f)
    source = io.BytesIO(f.read_bytes()) if f.is_remote else str(f.location)
    audio, sr = sf.read(source, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != target_sr:
        import librosa

        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
    return audio


def audio_src(f, html_dir, embed=False, s3_links="presigned"):
    """
    The <audio src> for a review page written into html_dir:
        embed      a base64 data: URI (local or S3)
        local      a path relative to the page
        S3         a presigned URL or a /s3/... web-app proxy path (see s3_links)
        ClearML    the web app's /clearml/... path if CLEARML_PROXY_BASE is set, else embedded
    """
    if not isinstance(f, AudioFile):
        f = AudioFile(f)
    if f.is_clearml and not embed:
        import clearml_source
        url = clearml_source.proxy_url(f.location)
        if url:
            return url
        embed = True
    if embed:
        mime = mimetypes.guess_type(f.name)[0] or "audio/flac"
        return f"data:{mime};base64,{base64.b64encode(f.read_bytes()).decode()}"
    if f.is_s3:
        bucket, key = f.bucket_key
        if s3_links == "proxy":
            return f"{s3_proxy_base()}/{quote(bucket)}/{quote(key)}"
        if s3_links != "presigned":
            raise ValueError(f"s3_links must be one of {S3_LINK_MODES}, not {s3_links!r}")
        return s3_client().generate_presigned_url(
            "get_object", Params={"Bucket": bucket, "Key": key}, ExpiresIn=PRESIGN_SECONDS)
    path = Path(f.location)
    try:
        return Path(os.path.relpath(path.resolve(), html_dir)).as_posix()
    except ValueError:  # different drive on Windows
        return path.resolve().as_uri()


def s3_links_note(audio_dir, embed, s3_links):
    """A line to print after building a page from S3 audio, saying where it will play."""
    if is_clearml(audio_dir) and not embed:
        import clearml_source
        return (None if clearml_source.proxy_base() else
                "Note: ClearML audio was embedded in the page (set CLEARML_PROXY_BASE to link "
                "it through the web app instead).")
    if not is_s3(audio_dir) or embed:
        return None
    if s3_links == "proxy":
        return ("Note: the audio links go through the web app (/s3/...), so open this page "
                "there; use --s3-links presigned or --embed-audio for a standalone page.")
    return (f"Note: the audio links are presigned URLs to {s3_endpoint()}, valid for 7 days; "
            "rebuild the page after that.")
