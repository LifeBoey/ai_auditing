"""
Save a labels CSV to ClearML as a new version of the dataset its audio came from.

The new version is a child of the version the labels were made from (--dataset-id),
so it has every file of that version plus the labels file. Like any ClearML dataset
version it is an overlay: nothing in the parent is removed or changed, except that a
labels file already at the same path is replaced. It gets the next patch number after
the highest existing version of the dataset (1.0.1 -> 1.0.2), the tags given
(default: auto, asr-annotation) and --message as its description.

Where the labels file goes in the dataset:

    labels/asr_annotation.csv            labels for the whole dataset
    labels/<folder>/asr_annotation.csv   labels for one folder of it (--folder); the
                                         file_name column is relative to that folder

If a newer version of the dataset exists than the one the labels were made from, this
stops (pass --allow-newer to save anyway: the new version then builds on the older one
and does not include the newer one's changes).

Connection: CLEARML_API_HOST, CLEARML_API_ACCESS_KEY and CLEARML_API_SECRET_KEY (or
~/clearml.conf), as for clearml_source.py. The labels are uploaded to the same storage
as the parent version's files.

Usage:
    python save_to_clearml.py --dataset-id <id> --labels-csv final_labels.csv \\
        [--folder test] [--message "..."] [--tag auto --tag asr-annotation] \\
        [--allow-newer] [--dry-run] [--result-json saved.json]
"""

import os
import re
import json
import shutil
import argparse
import tempfile
from pathlib import Path
from urllib.parse import urlparse

from clearml_source import ClearMLError, default_client, next_version, version_key

LABELS_NAME = "asr_annotation.csv"
DEFAULT_TAGS = ["auto", "asr-annotation"]


def labels_path(folder=""):
    """Where the labels file goes in the dataset."""
    folder = folder.strip("/")
    return f"labels/{folder}/{LABELS_NAME}" if folder else f"labels/{LABELS_NAME}"


def storage_for(uri):
    """
    (files host, output url) for uploading next to a parent artifact's uri: an http(s)
    file server gives its host; s3://host:port/bucket/... gives s3://host:port/bucket.
    """
    if uri.startswith(("http://", "https://")):
        u = urlparse(uri)
        return f"{u.scheme}://{u.netloc}", None
    m = re.match(r"(s3://[^/]+/[^/]+)", uri)
    return None, (m.group(1) if m else None)


def plan(dataset_id, folder="", allow_newer=False, client=None):
    """What would be saved: the parent, its project and name, versions and the new version."""
    client = client or default_client()
    parent = client._task(dataset_id)
    if "dataset" not in (parent.get("system_tags") or []):
        raise ClearMLError(f"{dataset_id} is a ClearML task, not a dataset.")
    ds = client.dataset(dataset_id)
    versions = client.versions(dataset_id)
    newer = [v for v in versions
             if version_key(v["version"]) > version_key(ds.version) and v["id"] != dataset_id]
    if newer and not allow_newer:
        raise ClearMLError(
            f"There is a newer version of {ds.name} ({newer[-1]['version']}) than the one "
            f"these labels were made from ({ds.version}). Saving would build on "
            f"{ds.version} and leave out {newer[-1]['version']}'s changes. Allow it to "
            "save anyway, or make the labels from the newest version.")
    project = client.call("projects.get_by_id", {"project": parent["project"]})["project"]["name"]
    project = re.sub(r"/\.datasets(/.*)?$", "", project)
    arts = client._artifacts(parent)
    files_host, output_url = storage_for(arts.get("state") or next(iter(arts.values()), ""))
    path = labels_path(folder)
    return {"parent_id": dataset_id, "parent_version": ds.version, "name": ds.name,
            "project": project, "version": next_version([v["version"] for v in versions]),
            "newer": [v["version"] for v in newer], "path": path,
            "replaces": path in ds.files, "files_host": files_host, "output_url": output_url}


def save(labels_csv, dataset_id, folder="", message="", tags=None, allow_newer=False,
         dry_run=False):
    """Create the new version (unless dry_run). Returns the plan, with the new id when saved."""
    p = plan(dataset_id, folder, allow_newer)
    tags = list(tags or DEFAULT_TAGS)
    rows = sum(1 for _ in open(labels_csv, encoding="utf-8")) - 1
    print(f"{p['project']} / {p['name']}: version {p['version']} on top of "
          f"{p['parent_version']} ({p['parent_id']})")
    print(f"  adds {p['path']} ({rows} labels)"
          + (", replacing the one in the parent" if p["replaces"] else ""))
    print(f"  tags: {', '.join(tags) or '(none)'}; message: {message or '(none)'}")
    if p["newer"]:
        print(f"  WARNING: newer versions exist ({', '.join(p['newer'])}); they are not included.")
    if dry_run:
        print("Dry run: nothing saved.")
        return p

    if p["files_host"] and not os.environ.get("CLEARML_FILES_HOST"):
        os.environ["CLEARML_FILES_HOST"] = p["files_host"]
    from clearml import Dataset

    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / p["path"]
        target.parent.mkdir(parents=True)
        shutil.copyfile(labels_csv, target)
        ds = Dataset.create(dataset_name=p["name"], dataset_project=p["project"],
                            parent_datasets=[dataset_id], dataset_version=p["version"],
                            dataset_tags=tags, description=message or None,
                            output_uri=p["output_url"])
        ds.add_files(path=str(target), dataset_path=str(Path(p["path"]).parent))
        ds.upload(show_progress=False, output_url=p["output_url"])
        ds.finalize()
    p["id"] = ds.id
    print(f"Saved version {p['version']} of {p['name']}: {ds.id}")
    return p


def main():
    parser = argparse.ArgumentParser(
        description="Save labels to ClearML as a new version of their dataset.")
    parser.add_argument("--dataset-id", required=True,
                        help="The dataset version the labels were made from.")
    parser.add_argument("--labels-csv", required=True)
    parser.add_argument("--folder", default="",
                        help="The folder of the dataset the labels cover (default: all of it).")
    parser.add_argument("--message", default="", help="The new version's description.")
    parser.add_argument("--tag", action="append", default=None,
                        help=f"A tag for the new version (repeatable; default: "
                             f"{' '.join(DEFAULT_TAGS)}).")
    parser.add_argument("--allow-newer", action="store_true",
                        help="Save even if a newer version of the dataset exists.")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be saved.")
    parser.add_argument("--result-json", default=None,
                        help="Write what was saved (new id, version, path) to this file.")
    args = parser.parse_args()
    try:
        result = save(args.labels_csv, args.dataset_id, args.folder, args.message, args.tag,
                      args.allow_newer, args.dry_run)
    except ClearMLError as e:
        raise SystemExit(f"ERROR: {e}")
    if args.result_json and not args.dry_run:
        Path(args.result_json).write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
