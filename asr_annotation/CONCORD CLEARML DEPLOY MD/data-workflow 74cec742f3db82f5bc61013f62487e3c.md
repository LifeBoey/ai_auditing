# data-workflow

# Operating model & remote compute

The *concepts* behind using this ClearML server as a dataset repository, and how
to run benchmarking/inference **where the data already lives** so nothing crosses
the LAN.

> For step-by-step tasks (upload, download, version, delete) see the
[**user guide**](user-guide.md). This doc is the mental model plus the
remote-compute design; the command/flag reference is in [`datasets.md`](datasets.md).
> 

---

## The model in three sentences

- **One corpus = one dataset name.** You never edit a dataset; you upload a new
**version** of the same name, and every old version stays reproducible forever.
- **Metadata and bytes are separate stores** (Mongo = the map, fileserver = the
bytes) that must always be backed up together.
- **Using a dataset means resolving it to a local path** — ClearML has no “mount
and stream”; it materializes a version into a local cache once, then serves
every later use from that cache with no network.

---

## Where data lives, and the one rule

Everything is under the data root `/media/dhuser/DATADRIVE0`:

| What | Path |
| --- | --- |
| Dataset bytes | `…/data/fileserver/` |
| Metadata (versions, file lists, hashes) | `…/data/mongo/` |
| Config + secrets + web login | `…/config/` |
| Landing zone (drop-folder inbox) | `…/dropzone/` (set by `CONCORD_DROPZONE`) |

**The one rule: never read or write `fileserver/` by hand.** Those are opaque,
content-addressed chunks that only mean something paired with Mongo’s metadata.
All access is through `upload` / `download` / the SDK.

The landing zone is an **inbox, not storage** — folders pass through it on the way
in and are moved aside after upload; the permanent home is `data/fileserver/`.

Two operational must-dos (expanded in the [user guide §6](user-guide.md#6-backup--safety-read-once)):

- **Back up off-drive.** That single NVMe is your only copy. `make -C infra backup`
stops the stack and snapshots `data/` + `config/` as one atomic tarball. A
half-backup (bytes without metadata) is a dead backup.
- **Watch disk headroom.** `make -C infra doctor`. Elasticsearch flips read-only
near its low-disk watermark and the *whole server* looks broken.

### Why “download once” isn’t a per-run cost

Resolving a dataset (`get_local_copy()` / `cli download`) fetches a given version
**once per machine**, into a local cache; every later use of that version is a
**cache hit with zero network**. So a LAN download is a one-time cost per machine
per version, never per run. Cap the cache via `sdk.storage.cache` in `clearml.conf`
(`CONCORD_CACHE_MAX_GB`, default 50) so it never fills a disk.

---

## Run the compute where the data is

> Goal: from another computer, use a dataset stored here for benchmarking /
inference **without downloading it over the LAN**.
> 

**Send the compute to the data, not the data to the compute.** Because every
dataset already lives on this workstation, any job that *runs here* resolves its
dataset from the **local** fileserver into the local cache — the bytes never touch
the LAN. The other computer only *triggers* the job.

### The access primitive

In a benchmark/inference script running on the workstation, this one call is the
whole story:

```python
from clearml import Dataset

# Resolves from the LOCAL fileserver -> local cache. First call copies locally
# (fast, no LAN); every later call is an instant cache hit. Returns a read-only
# directory you point your data loader at.
path = Dataset.get(
    dataset_project="Concord",
    dataset_name="my_corpus",
    dataset_version="1.0.0",      # omit for latest; pin it for reproducible benchmarks
).get_local_copy()

run_benchmark(data_dir=path)       # inference / eval reads straight from `path`
```

### Triggering it from another computer — two ways

**A) Lightweight trigger (recommended — fits this repo’s scope).**
The other computer just launches the job here over SSH; the data stays put.

```bash
# from the other computer:
ssh dhuser@192.168.100.23 \
  'cd /home/dhuser/Desktop/ians_test/code/concord-clearml-dataset && \
   uv run python bench/run.py --dataset my_corpus --version 1.0.0'
```

Zero LAN data transfer, zero new infrastructure. The script uses the
`get_local_copy()` primitive above. This keeps the system a pure dataset manager.

(This is the counterpart of **Path A** in the [user guide §2](user-guide.md#2-download-datasets-to-use),
where the compute runs on the *other* computer and pays one cached LAN download.)

**B) ClearML agent / queues (native, but a scope change — flagged).**
ClearML’s own “compute-to-data” mechanism is `clearml-agent`: run an agent daemon
on this workstation listening on a queue; from another computer you enqueue a task
and the agent runs it *here* (data local), reporting metrics/logs back to the UI.
This gives real queueing, experiment tracking, and reproducibility —
**but** `agent-services` was deliberately removed from this stack (AGENTS.md §6)
and remote agents/queues are listed as a non-goal (§14). It is also privileged
(it mounts the Docker socket). Adopt it only as a conscious scope decision; if you
do, record it as an ADR and add the service back per the note in
`infra/docker-compose.yml`.

**Rule of thumb:** start with (A). Move to (B) only when you need a real job queue
and experiment tracking, not just “run this benchmark over there.”

### What *not* to do

- Don’t NFS-mount `fileserver/` to read chunks directly — they’re not your files.
- Don’t copy a dataset to the other computer “to be safe” — that’s the LAN
transfer you’re trying to avoid. Keep compute on the workstation.

---

**Bottom line:** store once here, version by re-uploading the same name, tag your
releases, and — when you want zero LAN transfer — run benchmarks/inference **on
this workstation** so the data loads from local cache; the other computer just
pulls the trigger. Day-to-day commands are in the [user guide](user-guide.md).