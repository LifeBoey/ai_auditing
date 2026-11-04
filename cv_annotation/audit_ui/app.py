"""
Local web UI for the annotation audit (ANNOTATION README.txt / AUDIT_README.md): a home page and
one page per step. Each page fills in a form, runs the step's script as a subprocess from
cv_annotation/, shows its log live and points at what it wrote.

    plant     ../DATA/_make_perturbed_subset.py   (always --keep-originals)
    predict   predict.py
    audit     run_audit.py                        (log also copied to <root>.log, like `tee`)
    review    coco_review_slideshow.py
    analyze   analyze_audit_artifacts.py

Usage (from cv_annotation/, in the pipeline's Python environment):
    python audit_ui/app.py                     # http://127.0.0.1:8765
    python audit_ui/app.py --port 9000
    python -m uvicorn audit_ui.app:app --host 127.0.0.1 --port 8765

Paths typed into the forms are relative to cv_annotation/ (or absolute), as in the READMEs. Every
job's log starts with the exact command, so a run can be repeated from a terminal. Jobs are kept
in audit_ui/jobs/ (<id>.json + <id>.log).
"""

import argparse
import csv
import glob
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

UI = Path(__file__).resolve().parent
CV = UI.parent                      # cv_annotation/: every command runs from here
ROOT = CV.parent                    # auditing/: only files under it can be viewed through /files
JOBS_DIR = UI / "jobs"
STATIC = UI / "static"
PERTURB_SCRIPT = os.path.relpath(ROOT / "DATA" / "_make_perturbed_subset.py", CV)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}  # as predict.py
PERTURB_SHARE = 0.25                # _make_perturbed_subset.py's default n_missing / n_wrong share of N
PAGES = ("plant", "predict", "audit", "review", "analyze")

app = FastAPI(title="Annotation audit")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


# ============================================================
# paths
# ============================================================
def resolve(p):
    """A form path (relative to cv_annotation/ or absolute) -> absolute Path."""
    return (CV / os.path.expanduser(p)).resolve()


def file_url(p):
    """/files/... link for a path under auditing/, else None."""
    try:
        return "/files/" + resolve(p).relative_to(ROOT).as_posix()
    except ValueError:
        return None


def display(p):
    """Absolute path -> relative to cv_annotation/ when that's shorter, as the READMEs write them."""
    rel = os.path.relpath(p, CV)
    return Path(rel).as_posix() if len(rel) < len(str(p)) else Path(p).as_posix()


def under_root(p):
    path = resolve(p)
    if path != ROOT and ROOT not in path.parents:
        raise HTTPException(403, f"{p} is outside {ROOT}")
    return path


# ============================================================
# form validation
# ============================================================
class Form:
    """Reads one JSON form, collecting every problem so the page can list them all at once."""

    def __init__(self, data):
        self.d, self.errors = data, []

    def str(self, key, label=None, required=False):
        v = str(self.d.get(key) or "").strip()
        if required and not v:
            self.errors.append(f"{label or key} is required")
        return v

    def num(self, key, label, cast=int, required=False, lo=None, hi=None):
        v = self.str(key, label, required)
        if not v:
            return None
        try:
            x = cast(v)
        except ValueError:
            self.errors.append(f"{label} must be {'a whole number' if cast is int else 'a number'}, got '{v}'")
            return None
        if (lo is not None and x < lo) or (hi is not None and x > hi):
            self.errors.append(f"{label} must be in [{lo if lo is not None else '-inf'}, {hi if hi is not None else 'inf'}]")
        return x

    def bool(self, key):
        return bool(self.d.get(key))

    def path(self, key, label, kind="file", required=True):
        v = self.str(key, label, required)
        if v:
            self.check(v, label, kind)
        return v

    def check(self, v, label, kind):
        p = resolve(v)
        if kind == "file" and not p.is_file():
            self.errors.append(f"{label}: no file {v} ({p})")
        elif kind == "dir" and not p.is_dir():
            self.errors.append(f"{label}: no folder {v} ({p})")

    def done(self):
        if self.errors:
            raise HTTPException(400, self.errors)


def add(argv, flag, value):
    """Append `flag value` unless value is blank; `flag` alone for True."""
    if value is True:
        argv.append(flag)
    elif value not in (None, "", False):
        argv += [flag, str(value)]


# ============================================================
# one argv builder per step: form -> (argv for python, outputs known up front, extra log copies)
# ============================================================
def build_plant(f):
    gt = f.path("gt", "Clean ground truth json")
    images = f.path("images", "Clean image folder", "dir")
    n = f.num("n", "N", required=True, lo=1)
    n_missing = f.num("n_missing", "n missing", lo=0)
    n_wrong = f.num("n_wrong", "n wrong", lo=0)
    if n is not None:
        n_missing = round(n * PERTURB_SHARE) if n_missing is None else n_missing
        n_wrong = round(n * PERTURB_SHARE) if n_wrong is None else n_wrong
        if n_missing + n_wrong > n:
            f.errors.append(f"n missing + n wrong ({n_missing + n_wrong}) exceeds N ({n})")
    missing_fraction = f.num("missing_fraction", "Missing fraction", float, lo=1e-9, hi=1)
    wrong_fraction = f.num("wrong_fraction", "Wrong fraction", float, lo=1e-9, hi=1)
    seed = f.num("seed", "Seed")
    f.done()

    # the script's own defaults, worked out here so the outputs are known
    out_dir = f.str("out_dir") or Path(images).with_name(Path(images).name + "_perturbed").as_posix()
    out_gt = f.str("out_gt") or Path(out_dir).with_name(Path(out_dir).name + "_ground_truth.json").as_posix()
    out_log = f.str("out_log") or Path(out_dir).with_name(Path(out_dir).name + "_perturbation_log.json").as_posix()
    argv = [PERTURB_SCRIPT, "--gt", gt, "--images", images, "-n", str(n),
            "--n-missing", str(n_missing), "--n-wrong", str(n_wrong), "--keep-originals",
            "--out-dir", out_dir, "--out-gt", out_gt, "--out-log", out_log]
    add(argv, "--missing-fraction", missing_fraction)
    add(argv, "--wrong-fraction", wrong_fraction)
    add(argv, "--seed", seed)
    add(argv, "--overwrite", f.bool("overwrite"))
    outputs = {"images_dir": out_dir, "labels": out_gt, "perturbation_log": out_log,
               "expected_images": n + n_missing + n_wrong}
    return argv, outputs, []


def model_name(arch, weights, name):
    """The name predict.py's parse_model() gives a model: name=, else the checkpoint's run folder, else ARCH."""
    if name:
        return name
    p = Path(weights)
    run = p.parent.parent.name if p.parent.name == "weights" else p.parent.name
    return run if weights != "coco" and run not in ("", ".") else arch


def build_predict(f):
    images = f.path("images", "Image folder", "dir")
    labels = f.path("labels", "Labels json")
    out_dir = f.str("out_dir") or "predictions"
    prefix = f.str("prefix") or Path(images.rstrip("/\\")).name.removesuffix("_images")
    models = f.d.get("models") or []
    if not models:
        f.errors.append("Add at least one model")
    specs, names = [], {}
    for i, m in enumerate(models, 1):
        arch, weights = str(m.get("arch") or "").strip(), str(m.get("weights") or "").strip()
        if not arch or not weights:
            f.errors.append(f"Model {i}: architecture and weights are both required")
            continue
        if weights != "coco":
            f.check(weights, f"Model {i} weights", "file")
        spec = [arch, weights]
        for key in ("name", "size", "num_classes"):
            v = str(m.get(key) or "").strip()
            if v:
                if key != "name" and not v.isdigit():
                    f.errors.append(f"Model {i}: {key} must be a whole number, got '{v}'")
                spec.append(f"{key}={v}")
        name = model_name(arch, weights, str(m.get("name") or "").strip())
        if name in names:
            f.errors.append(f"Models {names[name]} and {i} would both write predictions_{prefix}_{name}.json; "
                            "give one of them a name")
        names[name] = i
        specs.append(spec)
    conf = f.num("conf", "Confidence", float, lo=0, hi=1)
    max_det = f.num("max_det", "Max detections", lo=1)
    batch = f.num("batch", "Batch size", lo=1)
    workers = f.num("workers", "Workers", lo=0)
    f.done()

    argv = ["predict.py", "--images", images, "--labels", labels]
    for spec in specs:
        argv += ["--model", *spec]
    argv += ["--out-dir", out_dir, "--prefix", prefix]
    add(argv, "--conf", conf)
    add(argv, "--max-det", max_det)
    add(argv, "--batch", batch)
    add(argv, "--workers", workers)
    add(argv, "--device", f.str("device"))
    add(argv, "--format", f.str("format"))
    add(argv, "--amp", f.bool("amp"))
    add(argv, "--no-eval", f.bool("no_eval"))
    outputs = {"prefix": prefix, "images_dir": images, "labels": labels,
               "predictions": [(Path(out_dir) / f"predictions_{prefix}_{n}.json").as_posix() for n in names]}
    return argv, outputs, []


def build_audit(f):
    labels = f.path("labels", "Labels json")
    images = f.path("images_dir", "Image folder", "dir")
    predictions = [p.strip() for p in f.d.get("predictions") or [] if str(p).strip()]
    for p in predictions:
        f.check(p, "Predictions", "file")
    methods = [m for m in f.d.get("methods") or [] if m]
    if methods:  # the list may have changed since the page loaded
        known = {b["method"]: b for b in list_methods()}
        for m in methods:
            if m not in known:
                f.errors.append(f"Method {m} is no longer in blackboxes/ (press Reload methods)")
            elif known[m]["error"]:
                f.errors.append(f"Method {m} can't run: {known[m]['error']}")
    if not predictions and not methods:
        f.errors.append("Pick at least one predictions json (or, under Advanced, only methods that need none)")
    budget = f.num("budget", "Budget", lo=1)
    box_args = []
    for i, b in enumerate(f.d.get("box_args") or [], 1):
        method, args = str(b.get("method") or "").strip(), str(b.get("args") or "").strip()
        if method and args:
            try:
                shlex.split(args)
            except ValueError as e:
                f.errors.append(f"Box arguments {i}: {e}")
            box_args.append(f"{method}={args}")
    f.done()

    prefix = f.str("prefix")
    root = f.str("root") or (f"audit_{prefix}" if prefix else f"audit_{Path(labels).stem}")
    argv = ["run_audit.py", "--labels", labels, "--images-dir", images,
            "--predictions", ",".join(predictions), "--root", root]
    add(argv, "--budget", budget)
    add(argv, "--methods", ",".join(methods))
    for b in box_args:
        argv += ["--box-args", b]
    add(argv, "--combine", f.str("combine"))
    add(argv, "--weights", f.str("weights"))
    add(argv, "--fiftyone-dataset", f.str("fiftyone_dataset"))
    add(argv, "--reuse", f.bool("reuse"))
    add(argv, "--evaluate-planted", f.bool("evaluate_planted"))
    tee = os.path.normpath(root) + ".log"
    outputs = {"root": root, "labels": labels, "images_dir": images, "predictions": predictions,
               "prefix": prefix, "log": Path(tee).as_posix()}
    return argv, outputs, [tee]


def build_review(f):
    csv_path = f.path("csv", "Review csv")
    labels = f.path("labels", "Labels json")
    predictions = f.path("predictions", "Predictions json")
    threshold = f.num("score_threshold", "Score threshold", float, lo=0, hi=1)
    image_root = f.path("image_root", "Image root", "dir", required=False)
    f.done()
    output = f.str("output") or "review.html"
    argv = ["coco_review_slideshow.py", "--csv", csv_path, "--labels", labels, "--predictions", predictions]
    add(argv, "--score-threshold", threshold)
    argv += ["--output", output]
    add(argv, "--copy-images-to", f.str("copy_images_to"))
    add(argv, "--image-root", image_root)
    return argv, {"review_html": output}, []


def build_analyze(f):
    audit_dir = f.path("audit_dir", "Audit folder", "dir")
    log = f.path("perturbation_log", "Perturbation log json")
    splits = f.path("splits_dir", "Splits folder", "dir", required=False)
    rrf_k = f.num("rrf_k", "RRF k", float, lo=0)
    budget = f.num("budget", "Budget", lo=1)
    iou = f.num("iou", "IoU", float, lo=0, hi=1)
    f.done()
    out_dir = f.str("out_dir") or os.path.join(audit_dir, "analysis")
    # The script's --splits-dir default is the BCCD training splits; with none given, point it at a
    # folder that can't hold train.json, so the leakage chart is skipped instead of drawn for BCCD.
    argv = ["analyze_audit_artifacts.py", "--audit-dir", audit_dir, "--perturbation-log", log,
            "--splits-dir", splits or os.devnull]
    add(argv, "--weights", f.str("weights"))
    add(argv, "--combine", f.str("combine"))
    add(argv, "--rrf-k", rrf_k)
    add(argv, "--budget", budget)
    add(argv, "--iou", iou)
    argv += ["--out-dir", out_dir]
    return argv, {"analysis_dir": Path(out_dir).as_posix(),
                  "report": (Path(out_dir) / "report.html").as_posix()}, []


BUILDERS = {"plant": build_plant, "predict": build_predict, "audit": build_audit,
            "review": build_review, "analyze": build_analyze}


# ============================================================
# outputs found after a job ends
# ============================================================
MAP_LINE = re.compile(r"^\[(.+?)\] vs .*: mAP50-95 ([\d.]+)\s+mAP50 ([\d.]+)", re.M)


def finish_outputs(job, log_text):
    """Fill in what a finished job actually wrote: existence, viewable links, parsed results."""
    out, step = job["outputs"], job["step"]
    links = {}

    def link(label, p):
        if p and resolve(p).exists():
            url = file_url(p)
            links[label] = {"path": p, "url": url}

    if step == "plant":
        d = resolve(out["images_dir"])
        if d.is_dir():
            out["n_images"] = sum(1 for p in d.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
        link("ground truth", out["labels"])
        link("perturbation log", out["perturbation_log"])
    elif step == "predict":
        out["written"] = [p for p in out["predictions"] if resolve(p).is_file()]
        out["map"] = [{"model": m, "map50_95": a, "map50": b} for m, a, b in MAP_LINE.findall(log_text)]
        for p in out["written"]:
            link(Path(p).name, p)
    elif step == "audit":
        root = out["root"]
        for name in ("review_list", "all_ranked", "method_correlation", "evaluation"):
            link(f"{name}.csv", f"{root}/ensemble/{name}.csv")
        link("audit log", out["log"])
    elif step == "review":
        link("review page", out["review_html"])
    elif step == "analyze":
        link("report", out["report"])
        d = resolve(out["analysis_dir"])
        out["charts"] = [{"name": p.name, "url": file_url(p)} for p in sorted(d.glob("*.png"))] if d.is_dir() else []
    out["links"] = links


# ============================================================
# jobs
# ============================================================
JOBS = {}                     # id -> job dict (also saved as jobs/<id>.json)
PROCS = {}                    # id -> Popen, only while running
LOCK = threading.Lock()


def save(job):
    (JOBS_DIR / f"{job['id']}.json").write_text(json.dumps(job, indent=1), encoding="utf-8")


def load_jobs():
    JOBS_DIR.mkdir(exist_ok=True)
    for p in JOBS_DIR.glob("*.json"):
        try:
            job = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if job.get("status") == "running":   # the server stopped while it ran
            job["status"] = "lost"
            save(job)
        JOBS[job["id"]] = job


def pump(job, proc, logs):
    """Copy the process's output into its log file(s) as it comes, then record how it ended."""
    try:
        while chunk := proc.stdout.read1(65536):
            for f in logs:
                f.write(chunk)
                f.flush()
        rc = proc.wait()
    finally:
        for f in logs:
            f.close()
    with LOCK:
        PROCS.pop(job["id"], None)
        job["returncode"] = rc
        job["ended"] = time.time()
        if job["status"] != "cancelled":
            job["status"] = "done" if rc == 0 else "failed"
        try:
            finish_outputs(job, (JOBS_DIR / f"{job['id']}.log").read_text(encoding="utf-8", errors="replace"))
        except Exception as e:  # a bad output must not hide that the job ended
            job["outputs"]["error"] = f"could not read outputs: {e}"
        save(job)


def start(step, argv, outputs, tees):
    jid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
    command = shlex.join(["python", "-u", *argv])
    job = {"id": jid, "step": step, "command": command, "argv": argv, "cwd": str(CV), "status": "running",
           "started": time.time(), "ended": None, "returncode": None, "outputs": outputs}
    header = f"$ cd {CV}\n$ {command}\n\n".encode()
    logs = []
    for path in [JOBS_DIR / f"{jid}.log", *(resolve(t) for t in tees)]:
        path.parent.mkdir(parents=True, exist_ok=True)
        f = open(path, "wb")
        f.write(header)
        logs.append(f)
    path = os.environ.get("PYTHONPATH")
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONPATH": str(CV) + (os.pathsep + path if path else "")}
    try:
        proc = subprocess.Popen([sys.executable, "-u", *argv], cwd=CV, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=(os.name == "posix"))
    except OSError as e:
        for f in logs:
            f.close()
        raise HTTPException(500, [f"could not start {argv[0]}: {e}"])
    with LOCK:
        JOBS[jid], PROCS[jid] = job, proc
        save(job)
    threading.Thread(target=pump, args=(job, proc, logs), daemon=True).start()
    return job


def summary(job):
    return {k: job[k] for k in ("id", "step", "status", "command", "started", "ended", "returncode", "outputs")}


# ============================================================
# routes
# ============================================================
@app.get("/")
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/{page}")
def page(page: str):
    if page not in PAGES:
        raise HTTPException(404)
    return FileResponse(STATIC / f"{page}.html")


@app.post("/api/run/{step}")
async def run(step: str, request: Request):
    if step not in BUILDERS:
        raise HTTPException(404, [f"unknown step {step}"])
    argv, outputs, tees = BUILDERS[step](Form(await request.json()))
    return summary(start(step, argv, outputs, tees))


@app.get("/api/jobs")
def jobs(step: str = "", limit: int = 30):
    rows = sorted((j for j in JOBS.values() if not step or j["step"] == step), key=lambda j: -j["started"])
    return [summary(j) for j in rows[:limit]]


@app.get("/api/jobs/{jid}")
def job(jid: str, offset: int = -1):
    """The job, plus its log from byte `offset` on (offset -1: the last 1 MB, for reattaching)."""
    if jid not in JOBS:
        raise HTTPException(404, [f"no job {jid}"])
    log = JOBS_DIR / f"{jid}.log"
    size = log.stat().st_size if log.exists() else 0
    start_at = max(0, size - 1_000_000) if offset < 0 else min(offset, size)
    chunk = b""
    if size:
        with open(log, "rb") as f:
            f.seek(start_at)
            chunk = f.read(2_000_000)
    return {**summary(JOBS[jid]), "log": chunk.decode("utf-8", errors="replace"),
            "offset": start_at + len(chunk), "truncated": start_at > 0 and offset < 0}


@app.post("/api/jobs/{jid}/cancel")
def cancel(jid: str):
    with LOCK:
        proc = PROCS.get(jid)
        if not proc:
            raise HTTPException(409, ["job is not running"])
        JOBS[jid]["status"] = "cancelled"
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGTERM)   # the whole group: run_audit.py's children too
        else:
            proc.terminate()
    except ProcessLookupError:
        pass
    return {"ok": True}


@app.get("/api/check-path")
def check_path(p: str):
    if not p.strip():
        return {"exists": False}
    path = resolve(p.strip())
    out = {"exists": path.exists(), "abs": str(path), "kind": "dir" if path.is_dir() else "file" if path.is_file() else None}
    if path.is_dir():
        n = 0
        for entry in os.scandir(path):
            n += os.path.splitext(entry.name)[1].lower() in IMAGE_EXTS
        out["n_images"] = n
    return out


@app.get("/api/glob")
def glob_paths(pattern: str):
    """Paths matching a pattern relative to cv_annotation/ (e.g. ../DATA/prediction_jsons/predictions_*.json)."""
    matches = sorted((resolve(p) for p in glob.glob(pattern, root_dir=CV)), key=lambda p: -p.stat().st_mtime)
    return [display(p) for p in matches[:200]]


@app.get("/api/methods")
def list_methods():
    """run_audit.py --list-methods --json: [{method, predictions, weight, to_run, description, accepts, config, error}].
    Not cached, so a method added to blackboxes/ shows up on the next page load (or Reload) without a restart."""
    r = subprocess.run([sys.executable, "run_audit.py", "--list-methods", "--json"], cwd=CV, capture_output=True, text=True)
    if r.returncode:
        raise HTTPException(500, [r.stderr.strip() or r.stdout.strip() or "run_audit.py --list-methods failed"])
    return json.loads(r.stdout)


@app.get("/api/csv")
def csv_rows(p: str, n: int = 20):
    path = under_root(p)
    if not path.is_file():
        raise HTTPException(404, [f"no file {p}"])
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = [row for _, row in zip(range(n), reader)]
    return {"columns": reader.fieldnames or [], "rows": rows}


@app.get("/files/{rel:path}")
def files(rel: str):
    path = under_root(ROOT / rel)
    if not path.is_file():
        raise HTTPException(404, [f"no file {rel}"])
    return FileResponse(path)


load_jobs()


if __name__ == "__main__":
    import uvicorn

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    print(f"Annotation audit UI: http://{args.host}:{args.port}  (commands run in {CV})")
    uvicorn.run(app, host=args.host, port=args.port)
