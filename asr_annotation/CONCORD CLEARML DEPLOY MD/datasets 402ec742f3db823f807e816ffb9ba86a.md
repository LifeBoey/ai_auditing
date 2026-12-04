# datasets

# Uploading & downloading datasets

`concord-data` is the team CLI for datasets on the ClearML server (a generic
dataset manager — see ADR 0003). It wraps ClearML’s `Dataset` API with the
team’s project/LAN conventions. Stock `clearml-data` still works and is kept as a
fallback at the bottom.

There are two ways to run it. **In Docker** (recommended — nothing to install but
Docker) via the compose `cli` service, or **on the host** via `uv`. The command
arguments are identical; only the launcher differs. The examples below show the
Docker form with the `uv` equivalent beside it.

---

## 1. One-time client setup

**Credentials (both paths):** create API credentials in the UI
(**Settings → Workspace → Create new credentials**) and put them in the **root**`.env` (copy `.env.example`), along with the server’s LAN endpoints:

```bash
cp .env.example .env     # set CLEARML_* to the server's LAN IP + paste your creds
```

> **Use the server’s LAN IP, never `localhost`** — each client resolves these
from its own machine. Uploads land on the fileserver at
`$CLEARML_DATA_ROOT/data/fileserver`. This is why the containerised CLI uses
host networking + the LAN endpoints: the files_server URL gets baked into each
dataset and must resolve from every machine (§10).
> 

**Docker (recommended):** build the image once, then verify:

```bash
cd infra
docker compose build cli
docker compose --profile cli run --rm cli doctor
```

`CONCORD_WORKDIR` is the host folder bind-mounted at `/work` inside the container
(default: the repo root). Set it to wherever your datasets live; reference paths
as `/work/...` in commands.

**Host via uv (alternative):**

```bash
uv sync
uv run concord-data doctor
```

`doctor` checks that endpoints/credentials are present, that none point at
`localhost` (wrong for a LAN client — §10), and that the api/fileserver are
reachable. Config comes from `.env`/environment or `~/clearml.conf`.

## 2. Upload

```bash
# Docker — mount the folder holding your dataset at /work, then reference /work/...
# Preview first (prints file count, bytes, resolved parent; uploads nothing):
CONCORD_WORKDIR=/path/to/datasets \
  docker compose --profile cli run --rm cli upload /work/my_dataset --name my_dataset --dry-run

# Real upload (creates a new version; a new version of an existing name diffs
# against its latest automatically via --parent auto):
CONCORD_WORKDIR=/path/to/datasets \
  docker compose --profile cli run --rm cli upload /work/my_dataset --name my_dataset -m "first cut" --tag raw
```

```bash
# uv equivalent (host):
uv run concord-data upload ./my_dataset --name my_dataset --dry-run
uv run concord-data upload ./my_dataset --name my_dataset -m "first cut" --tag raw
```

- `--parent auto` (default) chains onto the latest version of the same name;
`--parent none` starts a fresh lineage; `--parent <id>` pins a parent.
- ClearML is content-addressed: re-uploading unchanged files adds **no new
blobs**.

## 3. Download

```bash
# Docker — outputs land in the mounted /work dir (owned by your host user):
CONCORD_WORKDIR=/path/to/output \
  docker compose --profile cli run --rm cli download --name my_dataset --dest /work/my_dataset
CONCORD_WORKDIR=/path/to/output \
  docker compose --profile cli run --rm cli download --id <DATASET_ID> --dest /work/pinned
```

```bash
# uv equivalent (host):
uv run concord-data download --name my_dataset --dest ./out/my_dataset
uv run concord-data download --id <DATASET_ID> --dest ./out/pinned
uv run concord-data download --name my_dataset --dest ./out --version 2
```

Default writes a clean, writable copy to `--dest`. `--cache` instead returns the
read-only shared cache path (no copy).

## 4. Inspect & manage

These read-only/management commands take no local paths, so the Docker form needs
no `CONCORD_WORKDIR` — just `docker compose --profile cli run --rm cli <args>`
(shown here in the `uv` form; swap the launcher as above):

```bash
uv run concord-data list                       # datasets in the default project
uv run concord-data list --contains corpus      # filter by name substring
uv run concord-data list --all                   # across all projects
uv run concord-data info --name my_dataset       # id, version, files, parents
uv run concord-data delete --name my_dataset     # confirms first; -y to skip
```

`delete` removes the dataset; the server’s `async_delete` service reclaims its
blobs on disk.

---

## Fallback: stock `clearml-data`

Everything above maps to ClearML’s built-in tool if you need it directly:

```bash
clearml-data create --project Concord --name my_dataset
clearml-data add --files ./my_dataset
clearml-data close                               # upload + finalize
clearml-data get --project Concord --name my_dataset --copy ./out
clearml-data list --project Concord
```

## Not included (ADR 0003)

This is a general dataset manager. ASR-specific processing — audio normalization
to 16 kHz/mono, transcript/manifest validation, leakage audit, duration stats —
is **out of scope**. Normalize/validate corpora with your own tooling before
`upload` if you need them canonical.