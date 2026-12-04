"""
Created transcripts: the final transcripts of every finished "Create transcripts"
run, kept apart from the run so they survive it being deleted:

    workspace/<dataset>/transcript_sets/<run-name>.csv    file_name,annotation
    workspace/<dataset>/transcript_sets/<run-name>.json   where each one came from, counts, ...

A set is saved (again) every time a run's Finish step succeeds, and can be viewed
with its audio, downloaded, or used as a dataset's existing transcripts: attached
to its own dataset if that has none, or as a new dataset with the same audio.
Existing transcripts are never replaced.
"""

import csv
import shutil
from datetime import datetime
from urllib.parse import quote

from audio_source import find_audio

from . import external, jobs, store
from .store import ROOT, WORKSPACE, StoreError

SETS = "transcript_sets"
SOURCE_LABELS = {"auto": "Accepted from the models", "human": "By a person",
                 "vote": "Models' vote"}


def paths(set_id):
    ds_id, _, name = set_id.partition("/")
    if not ds_id or not name or "/" in name or ".." in set_id:
        raise StoreError(f"Bad transcript set id {set_id!r}.")
    folder = WORKSPACE / ds_id / SETS
    return folder / f"{name}.csv", folder / f"{name}.json"


def _names(path):
    return {r["file_name"] for r in jobs.read_csv(path)} if path.exists() else set()


def save_from_run(run):
    """Copy a run's final transcripts into its dataset's transcript sets."""
    queue = jobs.run_dir(run["id"]) / "queue"
    final = queue / "final_labels.csv"
    if not final.exists():
        return None
    rows = jobs.read_csv(final)
    names = {r["file_name"] for r in rows}
    if rows and "source" in rows[0]:      # merge wrote where each one came from
        sources = {r["file_name"]: {"person": "human"}.get(r["source"], r["source"]) for r in rows}
    else:
        vote = _names(queue / "autocompleted.csv") & names
        human = _names(queue / "human_labels.csv") & names - vote
        sources = {n: "vote" if n in vote else "human" if n in human else "auto" for n in names}

    set_id = f"{run['dataset']['id']}/{run['id'].split('/', 1)[1]}"
    csv_path, meta_path = paths(set_id)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(final, csv_path)
    old = store.read_json(meta_path, {})
    store.write_json(meta_path, {
        "id": set_id, "dataset": run["dataset"], "run": run["id"],
        "created": run.get("created"), "saved": datetime.now().isoformat(timespec="seconds"),
        "rows": len(rows),
        "counts": {k: sum(v == k for v in sources.values()) for k in SOURCE_LABELS},
        "models": [jobs.resolve_model(m, check=False)["label"] for m in run["models"]],
        "settings": {k: run["settings"].get(k) for k in ("min_agreement", "fill")},
        "wer": old.get("wer") if old.get("rows") == len(rows) else None,
        "sources": sources,
    })
    return set_id


def save_accuracy(run, wer):
    """Record a set's word error rate once its run's Check accuracy step has run."""
    set_id = f"{run['dataset']['id']}/{run['id'].split('/', 1)[1]}"
    _, meta_path = paths(set_id)
    meta = store.read_json(meta_path, None)
    if meta is not None:
        meta["wer"] = wer
        store.write_json(meta_path, meta)


def backfill():
    """Sets for finished runs made before sets existed."""
    for run in jobs.list_runs():
        if run["job"] != "create":
            continue
        name = run["id"].split("/", 1)[1]
        if (jobs.run_dir(run["id"]) / "queue" / "final_labels.csv").exists() and \
                not paths(f"{run['dataset']['id']}/{name}")[1].exists():
            save_from_run(run)


def _used_by(set_id):
    """Datasets whose existing transcripts are this set's CSV."""
    rel = paths(set_id)[0].relative_to(ROOT).as_posix()
    return [d for d in store.datasets()
            if (d.get("labels") or {}).get("type") == "local" and d["labels"].get("path") == rel]


def _dataset_or_none(ds_id):
    try:
        return store.dataset(ds_id)
    except StoreError:
        return None


def public(meta):
    """A set as listed: no per-clip sources, plus what can be done with it."""
    ds = _dataset_or_none(meta["dataset"]["id"])
    used = _used_by(meta["id"])
    out = {k: v for k, v in meta.items() if k != "sources"}
    out.update(
        download=jobs.file_url(paths(meta["id"])[0]),
        dataset_exists=ds is not None,
        dataset_has_labels=bool(ds and ds.get("labels")),
        used_by=[{"id": d["id"], "name": d["name"]} for d in used],
        run_exists=(jobs.run_dir(meta["run"]) / "run.json").exists(),
    )
    return out


def list_sets():
    backfill()
    out = []
    for p in WORKSPACE.glob(f"*/{SETS}/*.json"):
        meta = store.read_json(p, None)
        if meta and paths(meta["id"])[0].exists():
            out.append(public(meta))
    return sorted(out, key=lambda m: m.get("saved") or "", reverse=True)


def _audio_urls(ds):
    """file name -> URL the browser can play, for a dataset's audio (see find_audio)."""
    if not ds:
        return {}
    src = ds["source"]
    try:
        if src["type"] == "local":
            return {name: "/files/" + quote(f.location.resolve().relative_to(ROOT).as_posix())
                    for name, f in find_audio(external.audio_dir(ds)).items()}
        if src["type"] == "clearml":
            import clearml_source
            client = external.clearml_for(store.clearml_connection(src["connection"]))
            base = f"/clearml/c/{quote(src['connection'])}/{quote(src['dataset_id'])}/"
            return {name: base + quote(clearml_source.parse_url(f.location)[1])
                    for name, f in find_audio(external.audio_dir(ds), client=client).items()}
        conn = store.minio_connection(src["connection"])
        files = find_audio(external.audio_dir(ds), client=external.client_for(conn))
        return {name: f"/s3/c/{quote(conn['id'])}/{quote(f.bucket_key[0])}/{quote(f.bucket_key[1])}"
                for name, f in files.items()}
    except Exception:  # noqa: BLE001 - audio moved, MinIO down: show the text anyway
        return {}


def get_set(set_id):
    csv_path, meta_path = paths(set_id)
    meta = store.read_json(meta_path, None)
    if meta is None or not csv_path.exists():
        raise StoreError("There is no such transcript set.")
    audio = _audio_urls(_dataset_or_none(meta["dataset"]["id"]))
    sources = meta.get("sources", {})
    rows = [{"file": r["file_name"], "text": r.get("annotation", ""),
             "source": sources.get(r["file_name"], "auto"), "audio": audio.get(r["file_name"])}
            for r in jobs.read_csv(csv_path)]
    return {**public(meta), "items": rows, "source_labels": SOURCE_LABELS}


def delete_set(set_id):
    used = _used_by(set_id)
    if used:
        raise StoreError(f"{', '.join(d['name'] for d in used)} uses these as its transcripts. "
                         "Delete that dataset, or give it other transcripts, first.")
    for p in paths(set_id):
        if p.exists():
            p.unlink()


def use_set(set_id, name=None):
    """
    Use a set as existing transcripts: attach it to its own dataset if that has none,
    else make a new dataset with the same audio and these transcripts.
    Returns (dataset id, "attached" | "created").
    """
    csv_path, meta_path = paths(set_id)
    meta = store.read_json(meta_path, None)
    if meta is None:
        raise StoreError("There is no such transcript set.")
    ds = _dataset_or_none(meta["dataset"]["id"])
    if ds is None:
        raise StoreError(f"Its dataset ({meta['dataset']['name']}) has been deleted, so the "
                         "audio for these transcripts is unknown.")
    labels = {"type": "local", "path": csv_path.relative_to(ROOT).as_posix()}
    if not ds.get("labels"):
        store.save_dataset(ds["id"], {**ds, "labels": labels, "answer_key": None})
        return ds["id"], "attached"
    stamp = datetime.fromisoformat(meta["saved"]).strftime("%-d %b %H:%M")
    new_id, _ = store.save_dataset(None, {
        "name": name or f"{ds['name']}, created transcripts ({stamp})",
        "notes": f"Transcripts created by a Create transcripts run on {ds['name']}.",
        "source": ds["source"], "labels": labels, "answer_key": None})
    return new_id, "created"
