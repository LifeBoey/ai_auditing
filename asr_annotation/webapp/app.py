"""
Local web app that walks through Job A (audit) and Job B (generate) of
ANNOTATION_PIPELINE.md: every step is a form over the script's own flags, shows
the equivalent terminal command, runs it, streams its log, and embeds what it
wrote (review / annotation pages, PR charts, CSV previews).

Run from asr_annotation/, in the same environment as the scripts:
    $PY -m uvicorn webapp.app:app --host 127.0.0.1 --port 8000
and open http://localhost:8000.

Everything under auditing/ is served read-only at /files/, so the generated
HTML pages find their audio by the same relative paths as on disk. The app
only reads and writes inside auditing/ and should only be bound to 127.0.0.1.
"""

import csv
import sys
import json
import codecs
import asyncio
import shutil
from pathlib import Path
from urllib.parse import quote, unquote

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from .runner import Busy, Runner
from .steps import (
    ASR, PIPELINES, ROOT, StepError, commands_for, get_step, outputs_for, public_spec, resolve,
)

HERE = Path(__file__).resolve().parent
PREVIEW_ROWS = 12
MAX_CELL = 160
MAX_TEXT = 20_000
MAX_LOG = 400_000

app = FastAPI(title="ASR annotation pipelines")
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
app.mount("/files", StaticFiles(directory=ROOT), name="files")
templates = Jinja2Templates(directory=HERE / "templates")
runner = Runner(HERE / "runs")


class StepRequest(BaseModel):
    pipeline: str
    step: str = ""
    mode: str | None = None
    values: dict = {}
    rows: list[str] | None = None   # transcribe: only these transcript CSVs


class SaveRequest(BaseModel):
    page_path: str
    csv: str


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    specs = [public_spec(p) for p in PIPELINES.values()]
    return templates.TemplateResponse(request, "home.html", {"pipelines": specs})


@app.get("/{pipeline_id}", response_class=HTMLResponse)
def pipeline_page(request: Request, pipeline_id: str):
    if pipeline_id not in PIPELINES:
        raise HTTPException(404, f"No pipeline {pipeline_id}")
    spec = {**public_spec(PIPELINES[pipeline_id]), "python": sys.executable}
    return templates.TemplateResponse(request, "pipeline.html", {"spec": spec})


# ---------------------------------------------------------------------------
# Commands, outputs, runs
# ---------------------------------------------------------------------------

def file_url(path):
    rel = path.relative_to(ROOT).as_posix()
    return f"/files/{quote(rel)}?v={int(path.stat().st_mtime)}"


def csv_preview(path):
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        reader = csv.reader(fh)
        header = next(reader, [])
        rows, total = [], 0
        for row in reader:
            if total < PREVIEW_ROWS:
                rows.append([c if len(c) <= MAX_CELL else c[:MAX_CELL] + "…" for c in row])
            total += 1
    return {"header": header, "rows": rows, "total": total}


def describe(item):
    out = {k: item[k] for k in ("label", "path", "kind", "role")}
    p = item["abs"]
    out["exists"] = bool(p and p.is_file())
    if not out["exists"]:
        return out
    out["url"] = file_url(p)
    out["size"] = p.stat().st_size
    if item["kind"] == "csv":
        out["preview"] = csv_preview(p)
    elif item["kind"] == "text":
        out["text"] = p.read_text(encoding="utf-8", errors="replace")[:MAX_TEXT]
    return out


def bad_request(errors):
    raise HTTPException(400, errors if isinstance(errors, list) else [str(errors)])


@app.post("/api/command")
def api_command(req: StepRequest):
    try:
        commands, errors = commands_for(req.pipeline, req.step, req.values, req.mode, req.rows)
    except StepError as e:
        bad_request(e)
    return {"commands": [c["display"] for c in commands], "errors": errors}


@app.post("/api/outputs")
def api_outputs(req: StepRequest):
    """The outputs of every step of the pipeline, as they are on disk now."""
    if req.pipeline not in PIPELINES:
        bad_request(f"Unknown pipeline {req.pipeline}")
    result = {}
    for step in PIPELINES[req.pipeline]["steps"]:
        items = outputs_for(req.pipeline, step["id"], req.values, req.mode)
        result[step["id"]] = [describe(i) for i in items]
    return {"steps": result}


@app.post("/api/run")
def api_run(req: StepRequest):
    try:
        pipeline, step = get_step(req.pipeline, req.step)
        commands, errors = commands_for(req.pipeline, req.step, req.values, req.mode, req.rows)
    except StepError as e:
        bad_request(e)
    if errors:
        bad_request(errors)
    if not commands:
        bad_request("Nothing to run.")
    title = f"{pipeline['title'].split(':')[0]}: {step['title']}"
    if len(commands) > 1:
        title += f" ({len(commands)} commands)"
    try:
        return runner.start(req.pipeline, req.step, title, commands)
    except Busy as e:
        raise HTTPException(409, [str(e)])


@app.get("/api/runs")
def api_runs(limit: int = 0):
    return {"runs": runner.history(limit or None), "current": runner.current()}


@app.get("/api/runs/{run_id}")
def api_run_detail(run_id: str):
    run = runner.get(run_id)
    if not run:
        raise HTTPException(404, ["No such run"])
    log = runner.log_path(run_id)
    text = log.read_bytes()[-MAX_LOG:].decode("utf-8", "replace") if log.exists() else ""
    return {**run, "log": text}


@app.post("/api/runs/{run_id}/stop")
def api_stop(run_id: str):
    return {"stopped": runner.stop(run_id)}


@app.get("/api/runs/{run_id}/stream")
async def api_stream(run_id: str):
    """Server-sent events: the log as it grows, then an "end" event with the run."""
    if not runner.get(run_id):
        raise HTTPException(404, ["No such run"])

    async def events():
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        pos = 0
        while True:
            finished = runner.get(run_id)["status"] != "running"
            log = runner.log_path(run_id)
            if log.exists():
                with open(log, "rb") as fh:
                    fh.seek(pos)
                    chunk = fh.read()
                    pos = fh.tell()
                text = decoder.decode(chunk)
                if text:
                    yield f"data: {json.dumps({'text': text})}\n\n"
            if finished:
                yield f"event: end\ndata: {json.dumps(runner.get(run_id))}\n\n"
                return
            await asyncio.sleep(0.4)

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache"})


# ---------------------------------------------------------------------------
# Save to server (annotate_queue.py's page)
# ---------------------------------------------------------------------------

@app.post("/api/save-human-labels")
def api_save_human_labels(req: SaveRequest):
    """Write the page's export as human_labels.csv next to the annotation page."""
    if not req.page_path.startswith("/files/"):
        bad_request("The page is not served from /files/.")
    try:
        page = resolve(unquote(req.page_path[len("/files/"):]), ROOT)
    except StepError as e:
        bad_request(e)
    folder = page.parent
    if not (folder / "utterances.csv").exists():
        bad_request(f"{folder.relative_to(ROOT)} is not a pseudo_label.py build folder "
                    f"(no utterances.csv).")
    rows = list(csv.reader(req.csv.splitlines()))
    if not rows or not {"file_name", "annotation"} <= set(rows[0]):
        bad_request("The CSV needs file_name and annotation columns.")
    target = folder / "human_labels.csv"
    if target.exists():
        shutil.copyfile(target, folder / "human_labels.prev.csv")
    target.write_text(req.csv, encoding="utf-8")
    return {"path": str(target.relative_to(ASR)), "rows": len(rows) - 1}
