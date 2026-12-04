"""
The jobs the web app offers, as steps over the asr_annotation scripts.

    check       Check transcripts: find the wrong ones in a dataset's transcripts.
    create      Create transcripts: label audio that has none, with a person for the hard clips,
                and (for a ClearML dataset) save them back as a new dataset version.
    calibrate   Calibrate the checker (developer mode): plant errors, measure what is caught.

A run is one job on one dataset, kept in workspace/<dataset>/<job>-<time>/:
run.json (models, settings, each step's last task) and every file the scripts
write. Each model's transcript of a dataset is kept once, in
workspace/<dataset>/transcripts/, and reused by every run on that dataset.

A step knows its plain-language settings, the commands it runs, whether it is
done (its outputs exist and nothing earlier changed since), and a summary of
its results for the page.
"""

import csv
import json
import shlex
import sys
from datetime import datetime
from pathlib import Path

from detect_label_errors import (DEFAULT_RATE_THRESHOLD, DEFAULT_THRESHOLDS, METRICS,
                                 NORMALIZER_CHOICES, is_english)

from . import external, store
from .store import ASR, ROOT, WORKSPACE, StoreError

PY = sys.executable
PLANT_SCRIPT = ROOT / "DATA" / "make_planted_errors.py"

KNOWN_MODELS = [
    {"id": "facebook/wav2vec2-large-960h-lv60-self", "name": "wav2vec2-large"},
    {"id": "facebook/hubert-large-ls960-ft", "name": "HuBERT-large"},
    {"id": "openai/whisper-large-v3-turbo", "name": "Whisper large-v3 turbo"},
]

METRIC_LABELS = {
    "confident_error_rate": "Words the models agree are wrong (recommended)",
    "rover_wer": "Word difference from the models' combined transcript",
    "rover_cer": "Character difference from the models' combined transcript",
    "weighted_wer": "Word difference, weighted by how much the models agree",
    "min_model_wer": "Word difference from the closest model",
    "median_model_wer": "Word difference from the typical model",
}
ERROR_TYPES = [("swap", "Swap in another clip's transcript"),
               ("random_words", "Replace every word"),
               ("substitute", "Replace a few words"),
               ("delete", "Remove a few words"),
               ("insert", "Insert a few words")]


def setting(key, label, kind, default, help="", choices=None, advanced=True, dev=False):
    """kind: number | choice | multi | text | flag. choices: [(value, label)]."""
    return {"key": key, "label": label, "kind": kind, "default": default, "help": help,
            "choices": [{"value": v, "label": l} for v, l in (choices or [])],
            "advanced": advanced, "dev": dev}


NORMALIZER_LABELS = {"auto": "By language (Whisper's for English, else language-neutral)",
                     "whisper": "Whisper's English normaliser", "basic": "Basic (lowercase, "
                     "no punctuation)", "unicode": "Language-neutral (any script)"}
# Offered in the language picker; any other code can be typed in
LANGUAGES = [("en", "English"), ("ms", "Malay"), ("zh", "Chinese (Mandarin)"), ("ta", "Tamil"),
             ("id", "Indonesian"), ("th", "Thai"), ("vi", "Vietnamese"), ("tl", "Tagalog"),
             ("hi", "Hindi"), ("ja", "Japanese"), ("ko", "Korean"), ("ar", "Arabic"),
             ("", "Detect automatically")]

# Run-wide settings (dev=True: only shown in developer mode)
RUN_SETTINGS = [
    setting("normalizer", "Text normaliser", "choice", "auto",
            "How transcripts are cleaned before they are compared.",
            [(n, NORMALIZER_LABELS.get(n, n)) for n in NORMALIZER_CHOICES], dev=True),
    setting("device", "Device for local models", "text", "cuda", dev=True),
    setting("fp16", "Half precision for local models", "flag", True, dev=True),
    setting("language", "Language of the audio", "language", "en",
            "Passed to every model, and used to compare and write the transcripts. Detect "
            "automatically lets the models decide; it works less well, so choose the language "
            "when you know it. Speech that mixes languages is best given its main one.",
            LANGUAGES),
]

STEPS = {
    "dataset": {
        "title": "Choose dataset",
        "about": "The audio, and its existing transcripts if it has them."},
    "plant": {
        "title": "Plant errors",
        "about": "Corrupt some correct transcripts on purpose, keeping an answer key, so you can "
                 "measure how many the checker finds.",
        "settings": [
            setting("plant_mode", "Errors to check against", "choice", "new", "",
                    [("new", "Plant new errors"), ("existing", "Use the dataset's answer key")],
                    advanced=False),
            setting("num_errors", "Transcripts to corrupt", "number", 25),
            setting("num_edits", "Words changed per corrupted transcript", "number", 2,
                    "For replace, remove and insert."),
            setting("seed", "Random seed", "number", 42, "The same seed plants the same errors."),
            setting("error_types", "Kinds of error", "multi", [k for k, _ in ERROR_TYPES], "",
                    ERROR_TYPES),
        ]},
    "transcribe": {
        "title": "Transcribe",
        "about": "Each model listens to every clip and writes down what it hears. A model's "
                 "transcripts of this dataset are kept, so later runs reuse them."},
    "find": {
        "title": "Find errors",
        "about": "Compare each transcript with what the models heard, and flag the ones that "
                 "look wrong.",
        "settings": [
            setting("metric", "How to score a transcript", "choice", "confident_error_rate", "",
                    [(m, METRIC_LABELS[m]) for m in METRICS]),
            setting("threshold", "Flag a transcript when its score is at least", "number", None,
                    "Leave empty for the default: 0.15 for the recommended score (about 2 wrong "
                    "words in 13), 0.25 for the others."),
        ]},
    "review": {
        "title": "Review",
        "about": "Listen to the clips, worst first, and mark each transcript correct, wrong or "
                 "unsure. Export your verdicts when you are done."},
    "curves": {
        "title": "Precision and recall",
        "about": "Try every threshold for every score, to see which one finds the planted errors "
                 "best."},
    "prepare": {
        "title": "Prepare the annotation queue",
        "about": "Accept the clips the models agree on, and queue the ones they disagree on for "
                 "a person.",
        "settings": [
            setting("min_agreement", "Accept a word when", "choice", "1.0",
                    "Lenient sends fewer clips to a person, but an error two models share gets "
                    "through.",
                    [("1.0", "Every model agrees (strict)"),
                     ("0.6", "Most models agree (lenient)")]),
            setting("auto_max", "Accept a clip without a person when its disputed words are at "
                    "most", "number", 0),
            setting("review_max", "Pick-the-word review when disputed words are at most",
                    "number", 2, "Clips with more go to the type-it-out queue."),
            setting("spot_check", "Spot-check this percentage of the accepted clips", "number", 5,
                    "A person also checks a random sample of the clips the models agreed on, to "
                    "measure how accurate the accepted transcripts are. 0 turns it off."),
            setting("spot_min", "Spot checks: at least", "number", 20, dev=True),
            setting("spot_max", "Spot checks: at most", "number", 100, dev=True),
        ]},
    "annotate": {
        "title": "Annotate",
        "about": "For each queued clip, listen and pick the right words, or type the "
                 "transcript. Your work is saved to the server as you go."},
    "finish": {
        "title": "Finish",
        "about": "Combine the accepted transcripts with yours into the final set.",
        "settings": [
            setting("fill", "Clips nobody annotated", "choice", "autocomplete", "",
                    [("autocomplete", "Use the models' vote"),
                     ("leave_out", "Leave them out of the final set"),
                     ("require", "Stop: every queued clip must be annotated")],
                    advanced=False),
        ]},
    "accuracy": {
        "title": "Check accuracy",
        "about": "Compare the final transcripts with the dataset's existing ones."},
    "save": {
        "title": "Save to ClearML",
        "about": "Add the final transcripts to the ClearML dataset as a new version of it. "
                 "Everything already in the dataset stays as it is.",
        "settings": [
            setting("save_message", "Message for the new version", "text", "",
                    "Describes the new version in ClearML, e.g. what was labelled.",
                    advanced=False),
            setting("save_newer", "If the dataset has a newer version than this run's",
                    "choice", "stop", "",
                    [("stop", "Stop and tell me"),
                     ("save", "Save anyway, on top of this run's version")]),
        ]},
}

JOBS = {
    "check": {
        "title": "Check transcripts",
        "pitch": "You have transcripts and want to find the wrong ones.",
        "needs_labels": True, "dev": False,
        "steps": ["dataset", "transcribe", "find", "review"]},
    "create": {
        "title": "Create transcripts",
        "pitch": "You have audio only. The models transcribe what they agree on; a person does "
                 "the rest.",
        "needs_labels": False, "dev": False,
        "steps": ["dataset", "transcribe", "prepare", "annotate", "finish", "save", "accuracy"]},
    "calibrate": {
        "title": "Calibrate the checker",
        "pitch": "Plant errors into correct transcripts and measure how many are found, to "
                 "choose the score and threshold.",
        "needs_labels": True, "dev": True,
        "steps": ["dataset", "plant", "transcribe", "find", "curves", "review"]},
}
# Steps without a task of their own
NO_TASK = {"dataset", "annotate", "review"}
# What each step's results are made from. When a step's inputs change (or it runs
# again), every step that depends on it, directly or not, is out of date. Transcripts
# are never out of date: they depend only on the model and the audio, and are cached
# by both.
DEPENDS = {
    "find": {"transcribe", "plant"},
    "curves": {"transcribe", "plant"},
    "prepare": {"transcribe"},
    "finish": {"prepare", "annotate"},
    "accuracy": {"finish"},
    "save": {"finish"},
}


def public_jobs():
    return {
        "jobs": {k: {key: j[key] for key in ("title", "pitch", "needs_labels", "dev", "steps")}
                 for k, j in JOBS.items()},
        "steps": {k: {"title": s["title"], "about": s["about"]} for k, s in STEPS.items()},
        "known_models": KNOWN_MODELS,
        "run_settings": RUN_SETTINGS,
        "languages": [{"value": v, "label": l} for v, l in LANGUAGES],
    }


# ---------------------------------------------------------------------------
# Runs on disk
# ---------------------------------------------------------------------------

def run_dir(run_id):
    ds_id, _, name = run_id.partition("/")
    if not ds_id or not name or "/" in name or ".." in run_id:
        raise StoreError(f"Bad run id {run_id!r}.")
    return WORKSPACE / ds_id / name


def load_run(run_id):
    run = store.read_json(run_dir(run_id) / "run.json", None)
    if run is None:
        raise StoreError(f"There is no run {run_id}.")
    return run


def save_run(run):
    run["updated"] = datetime.now().isoformat(timespec="seconds")
    store.write_json(run_dir(run["id"]) / "run.json", run)


def list_runs():
    runs = []
    for p in WORKSPACE.glob("*/*/run.json"):
        run = store.read_json(p, None)
        if run:
            runs.append(run)
    return sorted(runs, key=lambda r: r.get("updated", ""), reverse=True)


def transcripts_dir(dataset_id):
    return WORKSPACE / dataset_id / "transcripts"


def speaks(model_languages, language):
    """Whether a catalogue model that lists these languages can take this one (an empty
    list, or no language chosen, counts as yes)."""
    if not language or not model_languages:
        return True
    base = str(language).lower().replace("_", "-").split("-")[0]
    return any(str(m).lower().replace("_", "-").split("-")[0] == base for m in model_languages)


def default_models(language="en"):
    """Up to three verified speech models for the language from the first answering
    catalogue, preferring models that aren't finetunes of each other (empty if no catalogue
    answers)."""
    for gw in store.connections()["gateways"]:
        cat = external.gateway_catalogue(gw["url"])
        if not cat["ok"]:
            continue
        verified = [m for m in cat["models"] if m["status"] in ("verified", "")
                    and speaks(m.get("languages"), language)]
        picked = []
        for m in sorted(verified, key=lambda m: m["parent"] is not None):
            if any(m["parent"] == p["id"] or p["parent"] == m["id"] for p in picked):
                continue
            picked.append(m)
            if len(picked) == 3:
                break
        return [{"kind": "gateway", "gateway": gw["id"], "model": m["id"]} for m in picked]
    return []


def create_run(job_id, dataset_id):
    job = JOBS.get(job_id)
    if not job:
        raise StoreError(f"Unknown job {job_id!r}.")
    ds = store.dataset(dataset_id)
    if job["needs_labels"] and not ds.get("labels"):
        raise StoreError(f"{ds['name']} has no existing transcripts, which this job needs.")
    audio_count, problem = external.count_audio(ds)
    if problem:
        raise StoreError(f"{ds['name']}: {problem}")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_id = f"{dataset_id}/{job_id}-{stamp}"
    folder = run_dir(run_id)
    folder.mkdir(parents=True, exist_ok=False)

    settings = {s["key"]: s["default"] for s in RUN_SETTINGS}
    for sid in job["steps"]:
        for s in STEPS[sid].get("settings", []):
            settings[s["key"]] = s["default"]
    if ds.get("labels"):
        target = "clean_labels.csv" if job_id == "calibrate" else "labels.csv"
        external.copy_file(ds, ds["labels"], folder / target)
    if job_id == "calibrate":
        if ds.get("answer_key"):
            # The dataset's labels already have errors planted: use them with their key
            settings["plant_mode"] = "existing"
            (folder / "labels.csv").write_bytes((folder / "clean_labels.csv").read_bytes())
            external.copy_file(ds, ds["answer_key"], folder / "answer_key.csv")

    run = {"id": run_id, "job": job_id, "created": datetime.now().isoformat(timespec="seconds"),
           "dataset": {"id": ds["id"], "name": ds["name"], "source": ds["source"]["type"],
                       "audio_files": audio_count,
                       "labels_rows": external.count_rows(folder / "labels.csv")
                       if (folder / "labels.csv").exists() else
                       external.count_rows(folder / "clean_labels.csv")
                       if (folder / "clean_labels.csv").exists() else None,
                       "has_answer_key": bool(ds.get("answer_key"))},
           "models": [m for m in store.remembered_models(dataset_id) or []
                      if m.get("kind") != "server"] or default_models(settings.get("language")),
           "settings": settings, "steps": {}}
    save_run(run)
    return run


def delete_run(run_id):
    import shutil
    folder = run_dir(run_id)
    if not (folder / "run.json").exists():
        raise StoreError("No such run.")
    shutil.rmtree(folder)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def _clean_name(text):
    return store.slugify(text.rsplit("/", 1)[-1], "model")


GATEWAY_STATUS = {"verified": "Verified in the catalogue",
                  "pending": "Waiting for the catalogue to verify it",
                  "running": "The catalogue is verifying it",
                  "stale": "Rebuilt since it was verified",
                  "failed": "Failed the catalogue's verification"}


def resolve_model(spec, check=True):
    """
    A run's model entry -> {kind, label, model, slug, up, message, ...}.

    gateway  {"kind": "gateway", "gateway": <connection id>, "model": <registered name>}
             model = "<gateway url>#<name>"; slug = "<connection id>--<name>"
    local    {"kind": "local", "model": <HF id or folder>}  (developer mode)

    slug names its cached transcript file, and so the model's column on the pages.
    check: read the gateway's catalogue (never starts a model) for the model's status.
    """
    kind = spec.get("kind")
    if kind == "gateway":
        name = str(spec.get("model") or "")
        slug = store.slugify(f"{spec.get('gateway')}--{name}", "model")
        try:
            gw = store.gateway(spec.get("gateway"))
        except StoreError as e:
            return {**spec, "label": name, "slug": slug, "up": False, "message": str(e)}
        out = {**spec, "label": name, "model": f"{gw['url']}#{name}", "url": gw["url"],
               "name": name, "gateway_name": gw["name"], "slug": slug, "up": True,
               "parent": None, "message": f"In {gw['name']}"}
        if check:
            entry, cat = external.gateway_model(gw["url"], name)
            if not cat["ok"]:
                out.update(up=False, message=f"{gw['name']}: {cat['message']}")
            elif entry is None:
                out.update(up=False, message=f"Not registered in {gw['name']} any more.")
            else:
                out.update(label=entry["name"] or name, parent=entry["parent"],
                           status=entry["status"], up=entry["status"] != "failed",
                           languages=entry.get("languages") or [],
                           message=GATEWAY_STATUS.get(entry["status"], "In the catalogue"))
        return out
    if kind == "server":   # runs made before the catalogue replaced model servers
        return {**spec, "label": spec.get("server", "?"), "slug": spec.get("server"),
                "model": None, "up": False,
                "message": "Model servers are no longer used. Remove it and add a catalogue model."}
    model = str(spec.get("model") or "").strip()
    known = next((m["name"] for m in KNOWN_MODELS if m["id"] == model), None)
    return {**spec, "label": known or model, "model": model, "slug": _clean_name(model),
            "up": True, "message": "Runs on this machine"}


def clean_models(models):
    out = []
    for m in models or []:
        if m.get("kind") == "gateway" and m.get("gateway") and str(m.get("model") or "").strip():
            store.gateway(m["gateway"])
            out.append({"kind": "gateway", "gateway": m["gateway"], "model": str(m["model"]).strip()})
        elif m.get("kind") == "local" and str(m.get("model") or "").strip():
            out.append({"kind": "local", "model": str(m["model"]).strip()})
        elif m.get("kind") == "server":
            raise StoreError("Model servers are no longer used: remove them and add models "
                             "from a model catalogue.")
        else:
            raise StoreError("Each model needs a catalogue model or a local model name.")
    slugs = [resolve_model(m, check=False)["slug"] for m in out]
    if len(set(slugs)) != len(slugs):
        raise StoreError("The same model is in the list twice.")
    return out


def cache_path(run, model):
    return transcripts_dir(run["dataset"]["id"]) / f"{model['slug']}.csv"


def cached(run, model):
    """The model's transcript of the dataset, if it is cached and was made by this model."""
    path = cache_path(run, model)
    if not path.exists():
        return None
    meta = store.read_json(path.with_suffix(".json"), {})
    if meta.get("model") != model.get("model"):
        return None
    if "language" in meta and meta["language"] != model_language(run, model):
        return None
    return path


def language_name(code):
    code = str(code or "").strip()
    if not code:
        return "an unknown language"
    return next((l for v, l in LANGUAGES if v and v == code.lower()), code)


def model_language(run, model):
    """The --language the transcribe command passes for this model (None: not passed)."""
    lang = str(run["settings"].get("language") or "").strip() or None
    if model["kind"] == "gateway":
        return lang
    if model["kind"] == "local" and "whisper" in str(model.get("model")).lower():
        return lang or "en"
    return None


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def display(argv):
    """The terminal command for argv, with paths relative to asr_annotation/."""
    def short(a):
        a = str(a)
        if a == PY:
            return "$PY"
        try:
            p = Path(a)
            if p.is_absolute():
                return Path(__import__("os").path.relpath(p, ASR)).as_posix()
        except ValueError:
            pass
        return a
    return " ".join(a if a == "$PY" else shlex.quote(a) for a in map(short, argv))


def cmd(*argv):
    argv = [str(a) for a in argv]
    return {"argv": argv, "cwd": str(ASR), "display": display(argv)}


def _dataset(run):
    return store.dataset(run["dataset"]["id"])


def _models(run, check=True):
    return [resolve_model(m, check) for m in run["models"]]


def transcript_files(run):
    return [cache_path(run, m) for m in _models(run, check=False)]


def _s3_args(run):
    return ["--s3-links", "proxy"] if run["dataset"]["source"] == "minio" else []


def _threshold(run):
    t = run["settings"].get("threshold")
    return None if t in (None, "") else float(t)


def commands(run, step_id, force=False, only=None, write=False):
    """
    (list of commands, problem or None) for running a step now. write: also write the
    files the commands read (the plant parameters); off for a preview.
    """
    folder = run_dir(run["id"])
    s = run["settings"]
    norm = ["--normalizer", s.get("normalizer") or "auto",
            "--language", str(s.get("language") or "").strip()]
    calibrate = run["job"] == "calibrate"

    if step_id == "transcribe":
        ds = _dataset(run)
        models = _models(run)
        out = []
        for i, m in enumerate(models):
            if only is not None and i not in only:
                continue
            if not force and only is None and cached(run, m):
                continue
            if not m["up"] or not m.get("model"):
                return [], f"{m['label']}: {m['message']}"
            lang = model_language(run, m)
            if not speaks(m.get("languages"), lang):
                return [], (f"{m['label']} doesn't take {language_name(lang)} (it lists "
                            f"{', '.join(m['languages'])}). Remove it, or choose another language.")
            if m["kind"] == "gateway":
                argv = [PY, ASR / "transcribe.py", "--gateway", m["url"], "--model", m["name"]]
            else:
                argv = [PY, ASR / "transcribe.py", "--model", m["model"]]
            argv += ["--audio-dir", external.audio_dir(ds), "--output-csv", cache_path(run, m)]
            if lang:
                argv += ["--language", lang]
            if m["kind"] == "local":
                if s.get("device"):
                    argv += ["--device", s["device"]]
                if s.get("fp16"):
                    argv.append("--fp16")
                if "whisper" in m["model"].lower():
                    argv += ["--chunk-length-s", "30"]
            out.append(cmd(*argv))
        if not out:
            return [], "Every model's transcripts are already here."
        return out, None

    tfiles = [str(p) for p in transcript_files(run)]
    labels = folder / "labels.csv"
    key = folder / "answer_key.csv"
    queue = folder / "queue"

    if step_id == "find":
        argv = [PY, ASR / "detect_label_errors.py", "--ground-truth-csv", labels,
                "--transcripts", *tfiles, "--output-csv", folder / "scores.csv",
                "--metric", s.get("metric") or METRICS[0], *norm]
        if _threshold(run) is not None:
            argv += ["--threshold", _threshold(run)]
        if calibrate:
            argv += ["--planted-key", key]
        review = [PY, ASR / "review_label_errors.py", "--scores-csv", folder / "scores.csv",
                  "--ground-truth-csv", labels, "--audio-dir", external.audio_dir(_dataset(run)),
                  "--transcripts", *tfiles, "--output-html", folder / "review.html",
                  *_s3_args(run)]
        return [cmd(*argv), cmd(*review)], None

    if step_id == "prepare":
        build = [PY, ASR / "pseudo_label.py", "build", "--transcripts", *tfiles,
                 "--output-dir", queue, "--min-agreement", s.get("min_agreement") or "1.0",
                 "--auto-max-contested", s.get("auto_max", 0),
                 "--review-max-contested", s.get("review_max", 2), *norm,
                 "--spot-check", float(s.get("spot_check") or 0) / 100,
                 "--spot-check-min", int(s.get("spot_min") or 0),
                 "--spot-check-max", int(s.get("spot_max") or 100)]
        page = [PY, ASR / "annotate_queue.py", "--output-dir", queue,
                "--audio-dir", external.audio_dir(_dataset(run)), *_s3_args(run)]
        return [cmd(*build), cmd(*page)], None

    if step_id == "finish":
        argv = [PY, ASR / "pseudo_label.py", "merge", "--output-dir", queue]
        fill = s.get("fill") or "autocomplete"
        if fill == "autocomplete":
            argv.append("--autocomplete")
        elif fill == "leave_out":
            argv.append("--allow-incomplete")
        return [cmd(*argv)], None

    if step_id == "save":
        src = _dataset(run)["source"]
        if src["type"] != "clearml":
            return [], "Only a ClearML dataset can be saved to ClearML."
        argv = [PY, ASR / "save_to_clearml.py", "--dataset-id", save_parent(run),
                "--labels-csv", queue / "final_labels.csv", "--folder", src.get("folder", ""),
                "--message", s.get("save_message") or f"Transcripts from {run['id']}",
                "--tag", "auto", "--tag", "asr-annotation", "--result-json", folder / "saved.json"]
        if s.get("save_newer") == "save":
            argv.append("--allow-newer")
        return [cmd(*argv)], None

    if step_id == "accuracy":
        return [cmd(PY, ASR / "evaluate_pseudo_labels.py", "--output-dir", queue,
                    "--true-labels", labels, *norm, "--output-csv",
                    folder / "evaluation.csv")], None

    if step_id == "plant":
        if s.get("plant_mode") == "existing":
            return [], "This run uses the dataset's own answer key; there is nothing to plant."
        types = s.get("error_types") or []
        if not types:
            return [], "Choose at least one kind of error."
        params = {"source_csv": str(folder / "clean_labels.csv"),
                  "output_csv": str(labels), "key_csv": str(key),
                  "num_errors": int(s.get("num_errors") or 25),
                  "num_edits": int(s.get("num_edits") or 2),
                  "seed": int(s.get("seed") or 0), "error_types": types}
        if write:
            store.write_json(folder / "plant_params.json", params)
        return [cmd(PY, PLANT_SCRIPT, "--params", folder / "plant_params.json")], None

    if step_id == "curves":
        return [cmd(PY, ASR / "draw_precision_recall_curves.py", "--ground-truth-csv", labels,
                    "--transcripts", *tfiles, "--planted-key", key,
                    "--output-png", folder / "curves.png",
                    "--output-csv", folder / "curve_points.csv", *norm,
                    "--title", run["dataset"]["name"])], None

    return [], None


def task_env(run):
    return external.script_env(_dataset(run))


# ---------------------------------------------------------------------------
# Status and results
# ---------------------------------------------------------------------------

def outputs(run, step_id):
    """The files a step writes (absolute paths)."""
    f = run_dir(run["id"])
    q = f / "queue"
    return {
        "plant": [f / "labels.csv", f / "answer_key.csv"],
        "transcribe": transcript_files(run),
        "find": [f / "scores.csv", f / "review.html"],
        "review": [f / "review.html"],
        "curves": [f / "curves.png", f / "curve_points.csv"],
        "prepare": [q / "utterances.csv", q / "review_queue.csv", q / "annotation.html"],
        "annotate": [q / "human_labels.csv"],
        "finish": [q / "final_labels.csv"],
        "accuracy": [f / "evaluation.csv"],
        "save": [f / "saved.json"],
    }.get(step_id, [])


def visible_steps(run):
    """The job's steps, less Check accuracy without existing transcripts to check against,
    and Save to ClearML for a dataset that isn't in ClearML."""
    steps = list(JOBS[run["job"]]["steps"])
    if run["job"] == "create" and not (run_dir(run["id"]) / "labels.csv").exists():
        steps.remove("accuracy")
    if "save" in steps and run["dataset"].get("source") != "clearml":
        steps.remove("save")
    return steps


def needs(run, step_id):
    """Why a step can't run yet, or None."""
    done = lambda sid: step_done(run, sid)  # noqa: E731
    if step_id == "transcribe":
        if len(run["models"]) < 2:
            return "Add at least two models: the checker compares them with each other."
    if step_id in ("find", "prepare", "curves"):
        if not done("transcribe"):
            return "Transcribe with every model first."
    if step_id in ("find", "curves") and run["job"] == "calibrate" and not done("plant"):
        return "Plant the errors first."
    if step_id == "curves" and not done("find"):
        return "Find errors first."
    if step_id == "review" and not (run_dir(run["id"]) / "review.html").exists():
        return "Find errors first: it builds the review page."
    if step_id in ("annotate", "finish") and not done("prepare"):
        return "Prepare the annotation queue first."
    if step_id in ("accuracy", "save") and not done("finish"):
        return "Finish first: build the final transcripts."
    return None


def step_done(run, step_id):
    if step_id == "dataset":
        return True
    if step_id == "transcribe":
        return bool(run["models"]) and all(cached(run, m) for m in _models(run, check=False))
    if step_id == "plant" and run["settings"].get("plant_mode") == "existing":
        return (run_dir(run["id"]) / "answer_key.csv").exists()
    if step_id == "annotate":
        return (run_dir(run["id"]) / "queue" / "human_labels.csv").exists()
    files = outputs(run, step_id)
    return bool(files) and all(p.exists() for p in files)


def dependents(step_id):
    """Every step whose results are made, directly or not, from step_id's."""
    out, frontier = set(), {step_id}
    while frontier:
        nxt = {sid for sid, deps in DEPENDS.items() if deps & frontier} - out
        out |= nxt
        frontier = nxt
    return out


def mark_changed(run, step_id, include_self=True):
    """A step's inputs or results changed: the steps made from it are out of date."""
    steps = dependents(step_id) | ({step_id} if include_self else set())
    for sid in steps & set(JOBS[run["job"]]["steps"]):
        if sid in NO_TASK or sid == "transcribe":
            continue
        if step_done(run, sid):
            run["steps"].setdefault(sid, {})["stale"] = True


def read_csv(path, limit=None):
    try:
        with open(path, newline="", encoding="utf-8", errors="replace") as fh:
            rows = []
            for i, row in enumerate(csv.DictReader(fh)):
                if limit is not None and i >= limit:
                    break
                rows.append(row)
            return rows
    except OSError:
        return []


def file_url(path):
    from urllib.parse import quote
    rel = Path(path).resolve().relative_to(ROOT).as_posix()
    return f"/files/{quote(rel)}?v={int(Path(path).stat().st_mtime)}"


def summary(run, step_id):
    """What the page shows about a step's results."""
    f = run_dir(run["id"])
    q = f / "queue"
    s = run["settings"]

    if step_id == "dataset":
        ds = store.dataset(run["dataset"]["id"]) if any(
            d["id"] == run["dataset"]["id"] for d in store.datasets()) else None
        return {**run["dataset"], "notes": ds.get("notes") if ds else "",
                "deleted": ds is None}

    if step_id == "transcribe":
        out = []
        for m in _models(run):
            path = cached(run, m)
            out.append({"label": m["label"], "kind": m["kind"], "up": m["up"],
                        "message": m["message"], "model": m.get("model"),
                        "name": m.get("name"), "gateway": m.get("gateway_name"),
                        "status": m.get("status"), "slug": m["slug"],
                        "languages": m.get("languages") or [],
                        "speaks": speaks(m.get("languages"), model_language(run, m)),
                        "rows": external.count_rows(path) if path else None,
                        "path": str(cache_path(run, m).relative_to(ASR)) if m["slug"] else None})
        models = _models(run)
        related = [f"{a['label']} is a finetune of {b['label']}"
                   for a in models for b in models
                   if a["kind"] == b["kind"] == "gateway" and a.get("parent")
                   and a["parent"] == b.get("name")]
        lang = str(s.get("language") or "").strip()
        return {"models": out, "related": related, "language": lang,
                "language_name": language_name(lang), "english": is_english(lang),
                "gpu": external.gpu_available() if any(m["kind"] == "local" for m in run["models"])
                else True,
                "local": any(m["kind"] == "local" for m in run["models"])}

    if step_id == "find" and (f / "scores.csv").exists():
        rows = read_csv(f / "scores.csv")
        metric = s.get("metric") or METRICS[0]
        threshold = _threshold(run)
        if threshold is None:
            threshold = DEFAULT_THRESHOLDS.get(metric, DEFAULT_RATE_THRESHOLD)
        flagged = [r for r in rows if r.get("flagged", "").lower() == "true"]
        out = {"total": len(rows), "flagged": len(flagged), "metric": metric,
               "metric_label": METRIC_LABELS.get(metric, metric), "threshold": threshold,
               "top": [{"file": r["file_name"], "transcript": r.get("annotation", ""),
                        "heard": r.get("rover_transcript", ""),
                        "suspect": r.get("suspect_words", ""),
                        "score": r.get(metric, "")} for r in flagged[:8]]}
        if (f / "answer_key.csv").exists() and run["job"] == "calibrate":
            planted = {r["file_name"] for r in read_csv(f / "answer_key.csv")}
            caught = sum(r["file_name"] in planted for r in flagged)
            out.update(planted=len(planted), caught=caught,
                       precision=caught / len(flagged) if flagged else None)
        return out

    if step_id == "review" and (f / "review.html").exists():
        return {"page": file_url(f / "review.html")}

    if step_id == "plant" and (f / "answer_key.csv").exists():
        key = read_csv(f / "answer_key.csv")
        by_type = {}
        for r in key:
            by_type[r.get("error_type", "?")] = by_type.get(r.get("error_type", "?"), 0) + 1
        return {"planted": len(key), "by_type": by_type,
                "examples": [{"file": r["file_name"], "type": r.get("error_type"),
                              "original": r.get("original"), "corrupted": r.get("corrupted")}
                             for r in key[:5]]}

    if step_id == "curves" and (f / "curve_points.csv").exists():
        best = {}
        for r in read_csv(f / "curve_points.csv"):
            try:
                f1 = float(r.get("f1") or 0)
            except ValueError:
                continue
            if r["metric"] not in best or f1 > best[r["metric"]]["f1"]:
                best[r["metric"]] = {"metric": r["metric"],
                                     "label": METRIC_LABELS.get(r["metric"], r["metric"]),
                                     "threshold": float(r["threshold"]), "f1": f1,
                                     "precision": r.get("precision"), "recall": r.get("recall")}
        return {"image": file_url(f / "curves.png") if (f / "curves.png").exists() else None,
                "best": sorted(best.values(), key=lambda b: -b["f1"])}

    if step_id == "prepare" and (q / "utterances.csv").exists():
        tiers = {}
        for r in read_csv(q / "utterances.csv"):
            tiers[r["tier"]] = tiers.get(r["tier"], 0) + 1
        spot = sum(r.get("spot_check") == "1" for r in read_csv(q / "utterances.csv"))
        return {"auto": tiers.get("auto", 0), "review": tiers.get("review", 0),
                "transcribe": tiers.get("transcribe", 0), "total": sum(tiers.values()),
                "spot": spot, "has_human": (q / "human_labels.csv").exists()}

    if step_id == "annotate" and (q / "annotation.html").exists():
        queue = external.count_rows(q / "review_queue.csv") or 0
        saved = external.count_rows(q / "human_labels.csv") if (q / "human_labels.csv").exists() else 0
        return {"page": file_url(q / "annotation.html"), "queue": queue, "saved": saved}

    if step_id == "finish":
        queue = external.count_rows(q / "review_queue.csv") or 0
        saved = external.count_rows(q / "human_labels.csv") if (q / "human_labels.csv").exists() else 0
        out = {"queue": queue, "saved": saved}
        if (q / "final_labels.csv").exists():
            rows = read_csv(q / "final_labels.csv")
            final = {r["file_name"] for r in rows}
            filled = {r["file_name"] for r in read_csv(q / "autocompleted.csv")} & final \
                if (q / "autocompleted.csv").exists() else set()
            human = {r["file_name"] for r in read_csv(q / "human_labels.csv")} & final - filled \
                if (q / "human_labels.csv").exists() else set()
            if rows and "source" in rows[0]:    # merge says where each one came from
                filled = {r["file_name"] for r in rows if r["source"] == "vote"}
                human = {r["file_name"] for r in rows if r["source"] == "person"}
            out.update(final=len(final), filled=len(filled), human=len(human),
                       auto=len(final - filled - human), download=file_url(q / "final_labels.csv"))
            ds_id, name = run["id"].split("/", 1)
            if (WORKSPACE / ds_id / "transcript_sets" / f"{name}.csv").exists():
                out["set"] = run["id"]
            out["spot"] = spot_check(run)
        return out

    if step_id == "save":
        return save_summary(run)

    if step_id == "accuracy" and (f / "evaluation.csv").exists():
        groups = {}
        for r in read_csv(f / "evaluation.csv"):
            g = groups.setdefault(r.get("group") or r.get("tier") or "?",
                                  {"group": r.get("group") or "?", "rows": 0, "words": 0,
                                   "errors": 0, "draft_errors": 0})
            g["rows"] += 1
            for k in ("words", "errors", "draft_errors"):
                try:
                    g[k] += int(float(r.get(k) or 0))
                except ValueError:
                    pass
        out = []
        for g in groups.values():
            out.append({**g, "wer": g["errors"] / g["words"] if g["words"] else None,
                        "draft_wer": g["draft_errors"] / g["words"] if g["words"] else None})
        total_words = sum(g["words"] for g in out)
        total_err = sum(g["errors"] for g in out)
        return {"groups": out, "wer": total_err / total_words if total_words else None}

    return None


def spot_check(run):
    """What the spot check found: {sampled, checked, corrected, words, errors, wer}, or None."""
    q = run_dir(run["id"]) / "queue"
    sampled = sum(r.get("spot_check") == "1" for r in read_csv(q / "utterances.csv"))
    if not sampled:
        return None
    rows = read_csv(q / "spot_check.csv")
    words = sum(int(r.get("words") or 0) for r in rows)
    errors = sum(int(r.get("errors") or 0) for r in rows)
    return {"sampled": sampled, "checked": len(rows),
            "corrected": sum(int(r.get("errors") or 0) > 0 for r in rows),
            "words": words, "errors": errors, "wer": errors / words if words else None}


def save_parent(run):
    """The version Save to ClearML builds on: the run's dataset version, or once the run has
    saved, the version it saved (so saving again replaces its transcripts there)."""
    saved = store.read_json(run_dir(run["id"]) / "saved.json", None)
    return (saved or {}).get("id") or _dataset(run)["source"]["dataset_id"]


def save_summary(run):
    """Save to ClearML: what is there now and, once saved, the new version."""
    f = run_dir(run["id"])
    out = {"saved": store.read_json(f / "saved.json", None)}
    try:
        ds = _dataset(run)
        out["plan"] = external.clearml_save_plan(ds, save_parent(run))
    except Exception as e:  # noqa: BLE001 - ClearML down: say so, the step can still be tried
        out["problem"] = str(e)
    return out


def settings_for(step_id):
    return STEPS[step_id].get("settings", [])
