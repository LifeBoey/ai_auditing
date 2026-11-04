"""
The two pipelines of ANNOTATION_PIPELINE.md as data: their steps, each step's
form fields (mapped 1:1 onto the script's command-line flags), its outputs, and
the dataset presets that fill in the paths.

Every field reads and writes one key of the pipeline's shared values, so steps
that use the same key are chained: e.g. detect's --output-csv and review's
--scores-csv are both "scores_csv". Paths are relative to the step's cwd, i.e.
exactly what you would type in the terminal (asr_annotation/, or DATA/ for
make_planted_errors.py).
"""

import os
import sys
import json
import shlex
import importlib.util
from pathlib import Path

ASR = Path(__file__).resolve().parents[1]      # auditing/asr_annotation
ROOT = ASR.parent                              # auditing/ (everything the app may touch)
DATA = ROOT / "DATA"

sys.path.insert(0, str(ASR))
from detect_label_errors import METRICS, NORMALIZERS  # noqa: E402

_spec = importlib.util.spec_from_file_location("make_planted_errors", DATA / "make_planted_errors.py")
make_planted_errors = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(make_planted_errors)

# The three models of Step 1 in the doc; a transcript CSV is matched to a model
# by its name ending, e.g. transcripts/nscp_noisy_whisper_turbo.csv.
MODELS = [
    {"name": "wav2vec2_large", "model": "facebook/wav2vec2-large-960h-lv60-self", "extra": []},
    {"name": "hubert_large", "model": "facebook/hubert-large-ls960-ft", "extra": []},
    {"name": "whisper_turbo", "model": "openai/whisper-large-v3-turbo",
     "extra": ["--language", "en", "--chunk-length-s", "30"]},
]


def field(key, flag, label, kind="path", default=None, help="", required=False,
          exists=False, choices=None, modes=None):
    """
    kind: path | paths (one per line) | text | number | choice | flag.
    exists: the path(s) must exist before the step can run (an input).
    modes: only shown/passed in these pipeline modes (default: all).
    """
    return {"key": key, "flag": flag, "label": label, "kind": kind, "default": default,
            "help": help, "required": required, "exists": exists, "choices": choices,
            "modes": modes}


def transcript_paths(prefix):
    return [f"transcripts/{prefix}{m['name']}.csv" for m in MODELS]


TRANSCRIBE = {
    "id": "transcribe", "title": "Transcribe with each model", "script": "transcribe.py",
    "cwd": "asr_annotation", "kind": "transcribe",
    "about": "Run every model once over the audio folder; each run writes file_name,annotation. "
             "A model whose transcript CSV already exists is reused, so only missing ones need "
             "running. This runs on the GPU and takes minutes per model.",
    "fields": [
        field("transcripts", "--output-csv", "Transcript CSVs (one per model)", "paths",
              required=True, help="The model is chosen by the file name ending: "
              + ", ".join(m["name"] for m in MODELS) + "."),
        field("audio_dir", "--audio-dir", "Audio folder", required=True, exists=True),
        field("device", "--device", "Device", "text", default="cuda"),
        field("fp16", "--fp16", "Half precision (--fp16)", "flag", default=True),
    ],
}

JOB_A = {
    "id": "job-a",
    "title": "Job A: annotation audit",
    "about": "Find wrong annotations by comparing them with a ROVER vote of several models.",
    "modes": [
        {"id": "A2", "label": "A2: test the audit with planted errors",
         "about": "Corrupt known-good annotations on purpose, then measure how many the audit "
                  "catches and at which threshold."},
        {"id": "A1", "label": "A1: audit real annotations",
         "about": "Audit your real labels: transcribe, detect, and review the flagged rows."},
    ],
    "steps": [
        {"id": "plant", "title": "Plant errors", "script": "make_planted_errors.py",
         "cwd": "DATA", "optional": True, "modes": ["A2"],
         "about": "Corrupt some correct annotations and write the answer key. Settings come from a "
                  "parameters JSON (paths in it are relative to DATA/). Skip this if the planted "
                  "CSV and key already exist. Its output_csv is the ground truth and its key_csv "
                  "the planted key of the next steps.",
         "fields": [field("params", "--params", "Parameters JSON", exists=True,
                          help="Relative to DATA/, e.g. nsc_planted_parameters.json.")]},
        TRANSCRIBE,
        {"id": "detect", "title": "Detect label errors", "script": "detect_label_errors.py",
         "cwd": "asr_annotation",
         "about": "Score every annotation against the ROVER transcript, worst first. "
                  "suspect_words shows why: +WORD no model heard it, -WORD the models heard a word "
                  "the annotation lacks. With a planted key, the log ends with how well each "
                  "metric found the planted errors.",
         "fields": [
             field("gt", "--ground-truth-csv", "Annotations CSV (ground truth)", required=True,
                   exists=True),
             field("transcripts", "--transcripts", "Transcript CSVs", "paths", required=True,
                   exists=True),
             field("scores_csv", "--output-csv", "Scores CSV (output)",
                   default="label_error_scores.csv"),
             field("metric", "--metric", "Metric", "choice", default=METRICS[0], choices=METRICS),
             field("threshold", "--threshold", "Threshold", "number",
                   help="Empty = the default (0.15 for confident_error_rate, 0.25 for the others)."),
             field("normalizer", "--normalizer", "Normalizer", "choice", default="whisper",
                   choices=sorted(NORMALIZERS)),
             field("planted_key", "--planted-key", "Planted-error key", exists=True,
                   required=True, modes=["A2"]),
         ]},
        {"id": "review", "title": "Review label errors", "script": "review_label_errors.py",
         "cwd": "asr_annotation",
         "about": "One card per utterance, most suspicious first: listen, then mark each "
                  "annotation correct / wrong / unsure and export your verdicts.",
         "fields": [
             field("scores_csv", "--scores-csv", "Scores CSV", default="label_error_scores.csv",
                   exists=True),
             field("gt", "--ground-truth-csv", "Annotations CSV (ground truth)", required=True,
                   exists=True),
             field("audio_dir", "--audio-dir", "Audio folder", required=True, exists=True),
             field("transcripts", "--transcripts", "Transcript CSVs (optional, adds each model's "
                   "text)", "paths", exists=True),
             field("review_html", "--output-html", "Review page (output)",
                   default="label_error_review.html"),
             field("embed_audio", "--embed-audio", "Embed audio (one large portable file)", "flag",
                   default=False),
         ]},
        {"id": "curves", "title": "Draw precision/recall curves",
         "script": "draw_precision_recall_curves.py", "cwd": "asr_annotation", "modes": ["A2"],
         "about": "Try every threshold from 0 to 1 for each metric and plot precision, recall and "
                  "F1. A dashed line marks the default threshold, a circle the best F1. Use the "
                  "chosen metric and threshold in A1 with --metric and --threshold.",
         "fields": [
             field("gt", "--ground-truth-csv", "Annotations CSV (ground truth)", required=True,
                   exists=True),
             field("transcripts", "--transcripts", "Transcript CSVs", "paths", required=True,
                   exists=True),
             field("planted_key", "--planted-key", "Planted-error key", required=True,
                   exists=True),
             field("title", "--title", "Chart title", "text"),
             field("prc_png", "--output-png", "Chart (output)",
                   default="precision_recall_curves.png"),
             field("prc_csv", "--output-csv", "Points CSV (output)",
                   default="precision_recall_points.csv"),
             field("normalizer", "--normalizer", "Normalizer", "choice", default="whisper",
                   choices=sorted(NORMALIZERS)),
         ]},
    ],
    "presets": [
        {"id": "nscp_noisy", "label": "NSC noisy, planted errors (A2)", "mode": "A2", "values": {
            "params": "nsc_planted_parameters.json",
            "gt": "../DATA/nscp_noisy.csv",
            "planted_key": "../DATA/planted_errors_key_nscp_noisy.csv",
            "audio_dir": "../DATA/nscp_noisy",
            "transcripts": transcript_paths("nscp_noisy_"),
            "scores_csv": "les_noisyp.csv",
            "review_html": "label_error_review_nscp_noisy.html",
            "title": "NSC noisy",
            "prc_png": "nsc_noisy_prc.png", "prc_csv": "nsc_noisy_prc_points.csv"}},
        {"id": "nscp_test", "label": "NSC clean, planted errors (A2)", "mode": "A2", "values": {
            "params": "",
            "gt": "../DATA/nscp_test.csv",
            "planted_key": "../DATA/planted_errors_key_nscp.csv",
            "audio_dir": "../DATA/nsc_test",
            "transcripts": transcript_paths("nscp_test_"),
            "scores_csv": "les_nscp_test.csv",
            "review_html": "label_error_review_nscp_test.html",
            "title": "NSC test",
            "prc_png": "nsc_test_prc.png", "prc_csv": "nsc_test_prc_points.csv"}},
        {"id": "librispeech", "label": "LibriSpeech 250, planted errors (A2)", "mode": "A2",
         "values": {
             "params": "",
             "gt": "ground_truth_transcribe_test.csv",
             "planted_key": "planted_errors_key.csv",
             "audio_dir": "../DATA/LibriSpeech_250",
             "transcripts": transcript_paths(""),
             "scores_csv": "les_librispeech_planted.csv",
             "review_html": "label_error_review_librispeech_planted.html",
             "title": "LibriSpeech",
             "prc_png": "librispeech_prc.png", "prc_csv": "librispeech_prc_points.csv"}},
        {"id": "nsc_test", "label": "NSC clean, real labels (A1)", "mode": "A1", "values": {
            "gt": "../DATA/nsc_test.csv",
            "audio_dir": "../DATA/nsc_test",
            "transcripts": transcript_paths("nsc_test_"),
            "scores_csv": "les_test.csv",
            "review_html": "label_error_review_nsc_test.html"}},
        {"id": "nsc_noisy", "label": "NSC noisy, real labels (A1)", "mode": "A1", "values": {
            "gt": "../DATA/nsc_noisy.csv",
            "audio_dir": "../DATA/nsc_noisy",
            "transcripts": transcript_paths("nsc_noisy_"),
            "scores_csv": "les_noisy.csv",
            "review_html": "label_error_review_nsc_noisy.html"}},
        {"id": "blank", "label": "Blank (the doc's defaults)", "mode": "A1", "values": {}},
    ],
}

JOB_B = {
    "id": "job-b",
    "title": "Job B: annotation generation",
    "about": "Create transcripts when none exist: the models label what they agree on, and a "
             "human annotates the rest on a clickable page.",
    "modes": [],
    "steps": [
        TRANSCRIBE,
        {"id": "build", "title": "Build pseudo-labels", "script": "pseudo_label.py",
         "subcommand": "build", "cwd": "asr_annotation",
         "about": "Split the utterances into tiers by their number of contested words: auto "
                  "(the ROVER vote is the label), review (a human picks the disputed words) and "
                  "transcribe (a human corrects the draft). A word is contested when its share of "
                  "the model votes is below --min-agreement: 1.0 is strict, 0.6 accepts 2 of 3.",
         "fields": [
             field("transcripts", "--transcripts", "Transcript CSVs", "paths", required=True,
                   exists=True),
             field("out_dir", "--output-dir", "Output folder", default="pseudo_labels"),
             field("min_agreement", "--min-agreement", "Min agreement", "number", default="1.0"),
             field("auto_max", "--auto-max-contested", "Auto: max contested words", "number",
                   default="0"),
             field("review_max", "--review-max-contested", "Review: max contested words",
                   "number", default="2"),
             field("normalizer", "--normalizer", "Normalizer", "choice", default="whisper",
                   choices=sorted(NORMALIZERS)),
             field("build_true_labels", "--true-labels", "Hand labels for calibration "
                   "(optional)", exists=True,
                   help="Prints how accurate the auto tier is; leave empty if you have none."),
         ]},
        {"id": "page", "title": "Build the annotation page", "script": "annotate_queue.py",
         "cwd": "asr_annotation",
         "about": "Write the clickable annotation page for the queue into the output folder.",
         "fields": [
             field("out_dir", "--output-dir", "Output folder (from build)", default="pseudo_labels",
                   exists=True),
             field("audio_dir", "--audio-dir", "Audio folder", required=True, exists=True),
             field("annotation_html", "--output-html", "Page (output, optional)",
                   help="Empty = <output folder>/annotation.html."),
             field("embed_audio", "--embed-audio", "Embed audio (one large portable file)", "flag",
                   default=False),
         ]},
        {"id": "annotate", "title": "Annotate", "kind": "page", "cwd": "asr_annotation",
         "about": "Annotate all of the queue, part of it, or none: click the right reading of "
                  "every highlighted phrase, or type in the box, then Submit (Ctrl+Enter). "
                  "\"Save to server\" writes human_labels.csv into the output folder, where merge "
                  "finds it. Autocomplete gives every row you did not submit the models' ROVER "
                  "vote and merges; your submitted rows are always kept.",
         "fields": [
             field("out_dir", "--output-dir", "Output folder (from build)", default="pseudo_labels"),
             field("annotation_html", "--output-html", "Page (optional)",
                   help="Empty = <output folder>/annotation.html."),
         ]},
        {"id": "merge", "title": "Merge", "script": "pseudo_label.py", "subcommand": "merge",
         "cwd": "asr_annotation",
         "about": "Combine the auto labels with the human ones into final_labels.csv. A page "
                  "annotation beats an auto label, so spot-check corrections are applied. "
                  "--autocomplete gives the queue rows nobody annotated their ROVER vote; without "
                  "it or --allow-incomplete, merge stops if a queue row has no annotation yet.",
         "fields": [
             field("out_dir", "--output-dir", "Output folder (from build)", default="pseudo_labels",
                   exists=True),
             field("human_labels", "--human-labels", "Human labels CSV (optional)", exists=True,
                   help="Empty = <output folder>/human_labels.csv (written by Save to server)."),
             field("autocomplete", "--autocomplete", "Autocomplete (unannotated queue rows get "
                   "the ROVER vote; human labels always win)", "flag", default=False),
             field("allow_incomplete", "--allow-incomplete", "Allow incomplete (write only the "
                   "finished rows)", "flag", default=False),
         ]},
        {"id": "evaluate", "title": "Evaluate against true labels",
         "script": "evaluate_pseudo_labels.py", "cwd": "asr_annotation", "optional": True,
         "about": "Only if true labels exist: WER of the merged labels by where each came from "
                  "(auto, corrected, human), also for an incomplete merge.",
         "fields": [
             field("out_dir", "--output-dir", "Output folder (from build)", default="pseudo_labels",
                   exists=True),
             field("true_labels", "--true-labels", "True labels CSV", required=True, exists=True),
             field("normalizer", "--normalizer", "Normalizer", "choice", default="whisper",
                   choices=sorted(NORMALIZERS)),
             field("eval_csv", "--output-csv", "Per-utterance CSV (output, optional)"),
             field("show", "--show", "Worst rows to print", "number", default="10"),
         ]},
    ],
    "presets": [
        {"id": "nsc_test", "label": "NSC clean", "values": {
            "transcripts": transcript_paths("nsc_test_"),
            "audio_dir": "../DATA/nsc_test",
            "out_dir": "pseudo_labels_nsc",
            "true_labels": "../DATA/nsc_test.csv",
            "eval_csv": "pseudo_labels_nsc/evaluation.csv"}},
        {"id": "nsc_noisy", "label": "NSC noisy", "values": {
            "transcripts": transcript_paths("nsc_noisy_"),
            "audio_dir": "../DATA/nsc_noisy",
            "out_dir": "pseudo_labels_nsc_noisy",
            "true_labels": "../DATA/nsc_noisy.csv",
            "eval_csv": "pseudo_labels_nsc_noisy/evaluation.csv"}},
        {"id": "blank", "label": "Blank (the doc's defaults)", "values": {}},
    ],
}

PIPELINES = {p["id"]: p for p in (JOB_A, JOB_B)}


class StepError(ValueError):
    """Invalid form values; the message is shown to the user."""


# ---------------------------------------------------------------------------
# Values, paths and commands
# ---------------------------------------------------------------------------

def get_step(pipeline_id, step_id):
    pipeline = PIPELINES.get(pipeline_id)
    if pipeline is None:
        raise StepError(f"Unknown pipeline {pipeline_id!r}")
    for step in pipeline["steps"]:
        if step["id"] == step_id:
            return pipeline, step
    raise StepError(f"Unknown step {step_id!r}")


def defaults(pipeline):
    """Every key's default, from the fields (the doc's terminal defaults)."""
    out = {"model_ids": {}}
    for step in pipeline["steps"]:
        for f in step["fields"]:
            if f["default"] is not None:
                out.setdefault(f["key"], f["default"])
            else:
                out.setdefault(f["key"], [] if f["kind"] == "paths" else "")
    return out


def active_fields(step, mode):
    return [f for f in step["fields"] if not f["modes"] or not mode or mode in f["modes"]]


def step_cwd(step):
    return ROOT / step["cwd"]


def resolve(path, cwd):
    """Resolve a typed path like the terminal would (relative to cwd); must stay in ROOT."""
    p = (cwd / os.path.expanduser(path)).resolve()
    if p != ROOT and ROOT not in p.parents:
        raise StepError(f"{path}: outside {ROOT}, which is all the web app may access.")
    return p


def as_list(value):
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    return [line.strip() for line in str(value or "").splitlines() if line.strip()]


def model_for(csv_path, values):
    """(model id, extra flags) for a transcript CSV: typed override, else its name ending."""
    stem = Path(csv_path).stem
    typed = (values.get("model_ids") or {}).get(csv_path, "").strip()
    for m in MODELS:
        if (typed and typed == m["model"]) or (not typed and stem.endswith(m["name"])):
            return m["model"], m["extra"]
    return typed, []


def check_paths(step, values, mode, errors):
    cwd = step_cwd(step)
    for f in active_fields(step, mode):
        if f["kind"] not in ("path", "paths"):
            continue
        for path in as_list(values.get(f["key"])):
            try:
                p = resolve(path, cwd)
            except StepError as e:
                errors.append(str(e))
                continue
            if f["exists"] and not p.exists() and step.get("kind") != "transcribe":
                errors.append(f"{f['label']}: {path} not found")


def build_argv(step, values, mode):
    """argv after the script name, built only from the active fields."""
    argv = [step["subcommand"]] if step.get("subcommand") else []
    errors = []
    for f in active_fields(step, mode):
        v = values.get(f["key"])
        if f["kind"] == "flag":
            if v is True or str(v).lower() == "true":
                argv.append(f["flag"])
            continue
        if f["kind"] == "paths":
            items = as_list(v)
            if items:
                argv += [f["flag"], *items]
            elif f["required"]:
                errors.append(f"{f['label']} is required")
            continue
        text = str(v if v is not None else "").strip()
        if not text:
            if f["required"]:
                errors.append(f"{f['label']} is required")
            continue
        if f["kind"] == "number":
            try:
                float(text)
            except ValueError:
                errors.append(f"{f['label']}: {text!r} is not a number")
        if f["kind"] == "choice" and f["choices"] and text not in f["choices"]:
            errors.append(f"{f['label']}: {text!r} is not one of {', '.join(f['choices'])}")
        argv += [f["flag"], text]
    check_paths(step, values, mode, errors)
    return argv, errors


def transcribe_commands(step, values, rows=None):
    """One command per transcript CSV (all of them, or just `rows`)."""
    errors = []
    outputs = as_list(values.get("transcripts"))
    if not outputs:
        errors.append("Add at least one transcript CSV")
    audio = str(values.get("audio_dir") or "").strip()
    if not audio:
        errors.append("Audio folder is required")
    else:
        try:
            if not resolve(audio, step_cwd(step)).is_dir():
                errors.append(f"Audio folder: {audio} not found")
        except StepError as e:
            errors.append(str(e))
    commands = []
    for out in outputs:
        if rows is not None and out not in rows:
            continue
        model, extra = model_for(out, values)
        if not model:
            errors.append(f"{out}: unknown model; type its model id")
            continue
        try:
            resolve(out, step_cwd(step))
        except StepError as e:
            errors.append(str(e))
        argv = ["--model", model, "--audio-dir", audio, "--output-csv", out]
        if str(values.get("device") or "").strip():
            argv += ["--device", str(values["device"]).strip()]
        if values.get("fp16") in (True, "true"):
            argv.append("--fp16")
        commands.append(argv + extra)
    return commands, errors


def commands_for(pipeline_id, step_id, values, mode=None, rows=None):
    """
    The commands a step runs: list of {"argv", "cwd", "display"}, plus a list of
    errors that stop it from running. The display string is the terminal command.
    """
    pipeline, step = get_step(pipeline_id, step_id)
    values = {**defaults(pipeline), **(values or {})}
    if step.get("kind") == "page":
        return [], []
    if step.get("kind") == "transcribe":
        argvs, errors = transcribe_commands(step, values, rows)
    else:
        argv, errors = build_argv(step, values, mode)
        argvs = [argv]
    cwd = step_cwd(step)
    prefix = "" if step["cwd"] == "asr_annotation" else f"cd ../{step['cwd']} && "
    commands = [{
        "argv": [sys.executable, step["script"], *argv],
        "cwd": str(cwd),
        "display": prefix + "$PY " + " ".join(shlex.quote(a) for a in [step["script"], *argv]),
    } for argv in argvs]
    return commands, errors


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------

def _out(label, path, kind, cwd, role="output"):
    try:
        abs_path = resolve(path, cwd)
    except StepError:
        abs_path = None  # outside ROOT: listed, but never read or served
    return {"label": label, "path": path, "kind": kind, "role": role, "abs": abs_path}


def outputs_for(pipeline_id, step_id, values, mode=None):
    """The files a step reads for display (role input) or writes (role output)."""
    pipeline, step = get_step(pipeline_id, step_id)
    v = {**defaults(pipeline), **(values or {})}
    cwd = step_cwd(step)
    out_dir = str(v.get("out_dir") or "pseudo_labels").strip()
    page = str(v.get("annotation_html") or "").strip() or f"{out_dir}/annotation.html"
    sid = step_id
    items = []
    if sid == "plant":
        # Without a parameters JSON there is nothing to show (this preset's errors are
        # already planted); a run would use make_planted_errors.DEFAULTS
        params = str(v.get("params") or "").strip()
        if params:
            items.append(_out("Parameters", params, "text", cwd, "input"))
            try:
                p = make_planted_errors.load_params(resolve(params, cwd))
                items.append(_out("Planted annotations", p["output_csv"], "csv", cwd))
                items.append(_out("Answer key", p["key_csv"], "csv", cwd))
            except (OSError, ValueError, json.JSONDecodeError):
                pass
    elif sid == "transcribe":
        items += [_out(Path(p).stem, p, "csv", cwd) for p in as_list(v.get("transcripts"))]
    elif sid == "detect":
        items.append(_out("Scores", v["scores_csv"] or "label_error_scores.csv", "csv", cwd))
    elif sid == "review":
        items.append(_out("Review page", v["review_html"] or "label_error_review.html", "html", cwd))
    elif sid == "curves":
        items.append(_out("Chart", v["prc_png"] or "precision_recall_curves.png", "png", cwd))
        items.append(_out("Points", v["prc_csv"] or "precision_recall_points.csv", "csv", cwd))
    elif sid == "build":
        for name in ("auto_labels.csv", "review_queue.csv", "utterances.csv"):
            items.append(_out(name, f"{out_dir}/{name}", "csv", cwd))
    elif sid == "page":
        items.append(_out("Annotation page", page, "html", cwd))
    elif sid == "annotate":
        items.append(_out("Annotation page", page, "html", cwd, "input"))
        items.append(_out("Human labels (Save to server)", f"{out_dir}/human_labels.csv", "csv",
                          cwd))
    elif sid == "merge":
        human = str(v.get("human_labels") or "").strip() or f"{out_dir}/human_labels.csv"
        items.append(_out("Human labels", human, "csv", cwd, "input"))
        items.append(_out("Final labels", f"{out_dir}/final_labels.csv", "csv", cwd))
        if v.get("autocomplete") in (True, "true"):
            items.append(_out("Autocompleted rows (ROVER vote)", f"{out_dir}/autocompleted.csv",
                              "csv", cwd, "input"))
    elif sid == "evaluate":
        if str(v.get("eval_csv") or "").strip():
            items.append(_out("Per-utterance scores", v["eval_csv"], "csv", cwd))
    return items


def public_spec(pipeline):
    """The pipeline spec as sent to the browser."""
    return {
        "id": pipeline["id"], "title": pipeline["title"], "about": pipeline["about"],
        "modes": pipeline["modes"], "presets": pipeline["presets"],
        "defaults": defaults(pipeline), "models": MODELS,
        "steps": [{k: s.get(k) for k in ("id", "title", "script", "subcommand", "cwd", "kind",
                                          "about", "optional", "modes", "fields")}
                  for s in pipeline["steps"]],
    }
