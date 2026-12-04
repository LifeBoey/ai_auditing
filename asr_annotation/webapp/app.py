"""
Local web app for the ASR annotation jobs (see jobs.py): check a dataset's
transcripts, create transcripts for audio that has none, and (developer mode)
calibrate the checker. Datasets, connections and runs are kept in
asr_annotation/workspace/ (see store.py).

Run from asr_annotation/, in the same environment as the scripts:
    $PY -m uvicorn webapp.app:app --host 127.0.0.1 --port 8000
and open http://localhost:8000.

Everything under auditing/ is served read-only at /files/, so the review and
annotation pages find local audio by relative path. Audio on MinIO is served
read-only at /s3/c/<connection>/<bucket>/<key> with that connection's keys
(and at /s3/<bucket>/<key> with the environment's, for pages built by hand).
Audio in a ClearML dataset is served at /clearml/c/<connection>/<dataset id>/<path>.
Bind it to 127.0.0.1 only: it has no login.
"""

import csv
import json
import codecs
import asyncio
import shutil
import mimetypes
from pathlib import Path
from urllib.parse import unquote

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from audio_source import AUDIO_EXTS, s3_client

from . import external, jobs, store, transcripts
from .runner import Busy, Runner
from .store import ASR, ROOT, StoreError

HERE = Path(__file__).resolve().parent
MAX_LOG = 400_000

app = FastAPI(title="ASR annotation")
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
app.mount("/files", StaticFiles(directory=ROOT), name="files")
templates = Jinja2Templates(directory=HERE / "templates")
runner = Runner(HERE / "runs")


def fail(message, status=400):
    raise HTTPException(status, message if isinstance(message, str) else str(message))


def guard(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except StoreError as e:
        fail(str(e))


# ---------------------------------------------------------------------------
# Pages: one shell; the browser draws the page for the path
# ---------------------------------------------------------------------------

def asset_version():
    """Changes whenever app.js or app.css changes, so browsers never run an old copy."""
    return max(int((HERE / "static" / f).stat().st_mtime) for f in ("app.js", "app.css"))


def shell(request: Request):
    response = templates.TemplateResponse(request, "app.html", {"v": asset_version()})
    response.headers["Cache-Control"] = "no-cache"
    return response


for _path in ("/", "/datasets", "/connections", "/transcripts", "/transcripts/{ds}/{name}",
              "/new/{job}", "/run/{ds}/{name}"):
    app.add_api_route(_path, shell, methods=["GET"], response_class=HTMLResponse,
                      include_in_schema=False)


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------

class Body(BaseModel):
    model_config = {"extra": "allow"}


@app.get("/api/meta")
def api_meta():
    return {**jobs.public_jobs(), "python": jobs.PY, "root": str(ROOT)}


@app.get("/api/datasets")
def api_datasets():
    return {"datasets": store.datasets()}


@app.post("/api/datasets")
def api_dataset_create(body: Body):
    ds_id, _ = guard(store.save_dataset, None, body.model_dump())
    return {"id": ds_id}


@app.put("/api/datasets/{ds_id}")
def api_dataset_update(ds_id: str, body: Body):
    _, changed = guard(store.save_dataset, ds_id, body.model_dump())
    return {"id": ds_id, "audio_changed": changed}


@app.delete("/api/datasets/{ds_id}")
def api_dataset_delete(ds_id: str):
    guard(store.delete_dataset, ds_id)
    return {"ok": True}


@app.get("/api/datasets/{ds_id}/check")
def api_dataset_check(ds_id: str):
    ds = guard(store.dataset, ds_id)
    count, problem = external.count_audio(ds)
    return {"audio_files": count, "problem": problem}


@app.get("/api/browse/local")
def api_browse_local(path: str = ""):
    return guard(external.browse_local, path)


# ---------------------------------------------------------------------------
# Connections: MinIO, ClearML and model catalogue gateways
# ---------------------------------------------------------------------------

@app.get("/api/connections")
def api_connections():
    return store.public_connections()


@app.post("/api/connections/minio")
def api_minio_create(body: Body):
    return {"id": guard(store.save_minio, None, body.model_dump())}


@app.put("/api/connections/minio/{conn_id}")
def api_minio_update(conn_id: str, body: Body):
    return {"id": guard(store.save_minio, conn_id, body.model_dump())}


@app.post("/api/connections/minio/test")
def api_minio_test(body: Body):
    return external.test_minio(body.model_dump())


@app.get("/api/connections/minio/{conn_id}/browse")
def api_minio_browse(conn_id: str, bucket: str = "", prefix: str = ""):
    return guard(external.browse_minio, conn_id, bucket or None, prefix)


@app.post("/api/connections/clearml")
def api_clearml_create(body: Body):
    return {"id": guard(store.save_clearml, None, body.model_dump())}


@app.put("/api/connections/clearml/{conn_id}")
def api_clearml_update(conn_id: str, body: Body):
    return {"id": guard(store.save_clearml, conn_id, body.model_dump())}


@app.post("/api/connections/clearml/test")
def api_clearml_test(body: Body):
    return external.test_clearml(body.model_dump())


@app.get("/api/connections/clearml/{conn_id}/browse")
def api_clearml_browse(conn_id: str, dataset: str = "", folder: str = ""):
    return guard(external.browse_clearml, conn_id, dataset or None, folder)


@app.post("/api/connections/gateways")
def api_gateway_create(body: Body):
    return {"id": guard(store.save_gateway, None, body.model_dump())}


@app.put("/api/connections/gateways/{gateway_id}")
def api_gateway_update(gateway_id: str, body: Body):
    return {"id": guard(store.save_gateway, gateway_id, body.model_dump())}


@app.delete("/api/connections/{kind}/{item_id}")
def api_connection_delete(kind: str, item_id: str):
    if kind not in ("minio", "clearml", "gateways"):
        fail("Unknown kind.")
    guard(store.delete_connection, kind, item_id)
    return {"ok": True}


@app.post("/api/connections/gateways/test")
def api_gateway_test(body: Body):
    try:
        url = store.clean_gateway_url(body.model_dump().get("url"))
    except StoreError as e:
        return {"ok": False, "message": str(e), "models": []}
    return external.gateway_catalogue(url, fresh=True)


@app.get("/api/connections/gateways/{gateway_id}/models")
def api_gateway_models(gateway_id: str):
    gw = guard(store.gateway, gateway_id)
    return external.gateway_catalogue(gw["url"], fresh=True)


@app.get("/api/gateways/status")
def api_gateways_status():
    """Each gateway's catalogue (cached briefly; never starts a model)."""
    return {g["id"]: external.gateway_catalogue(g["url"]) for g in store.connections()["gateways"]}


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------

def task_of(run, step_id):
    """The last task of a step, from the runner's history."""
    tid = run.get("steps", {}).get(step_id, {}).get("task")
    return runner.get(tid) if tid else None


def view(run, dev=False):
    """A run as the run page draws it."""
    current = runner.current()
    steps = []
    for sid in jobs.visible_steps(run):
        info = run.get("steps", {}).get(sid, {})
        task = task_of(run, sid)
        running = bool(current and current.get("run") == run["id"] and current.get("step") == sid)
        done = jobs.step_done(run, sid)
        status = ("running" if running else
                  "failed" if task and task["status"] in ("failed", "stopped") and
                  task.get("end", "") >= info.get("ok_at", "") else
                  "stale" if done and info.get("stale") and sid != "transcribe" else
                  "done" if done else "todo")
        item = {"id": sid, **jobs.STEPS[sid], "status": status, "needs": jobs.needs(run, sid),
                "settings": jobs.settings_for(sid), "summary": jobs.summary(run, sid),
                "task": task}
        if dev:
            cmds, problem = jobs.commands(run, sid) if sid not in jobs.NO_TASK else ([], None)
            item["dev"] = {"commands": [c["display"] for c in cmds], "problem": problem,
                           "outputs": [{"path": str(p.relative_to(ASR)), "exists": p.exists(),
                                        "url": jobs.file_url(p) if p.exists() else None}
                                       for p in jobs.outputs(run, sid)]}
        steps.append(item)
    models = [jobs.resolve_model(m) for m in run["models"]]
    return {"run": run, "job": jobs.JOBS[run["job"]], "steps": steps, "models": models,
            "folder": str(jobs.run_dir(run["id"]).relative_to(ASR)),
            "busy": current if current and current.get("run") != run["id"] else None}


def run_id(ds, name):
    return f"{ds}/{name}"


@app.get("/api/runs")
def api_runs():
    out = []
    current = runner.current()
    for run in jobs.list_runs():
        steps = jobs.visible_steps(run)
        done = [s for s in steps if jobs.step_done(run, s)]
        nxt = next((s for s in steps if not jobs.step_done(run, s)), None)
        out.append({"id": run["id"], "job": run["job"], "title": jobs.JOBS[run["job"]]["title"],
                    "dataset": run["dataset"], "created": run.get("created"),
                    "updated": run.get("updated"), "steps": len(steps), "done": len(done),
                    "next": nxt and jobs.STEPS[nxt]["title"],
                    "running": bool(current and current.get("run") == run["id"])})
    return {"runs": out, "current": current}


class NewRun(BaseModel):
    job: str
    dataset: str


@app.post("/api/runs")
def api_run_create(req: NewRun):
    run = guard(jobs.create_run, req.job, req.dataset)
    return {"id": run["id"]}


@app.get("/api/runs/{ds}/{name}")
def api_run(ds: str, name: str, dev: bool = False):
    run = guard(jobs.load_run, run_id(ds, name))
    return view(run, dev)


class RunPatch(BaseModel):
    models: list | None = None
    settings: dict | None = None
    step: str | None = None     # the step whose settings changed


@app.patch("/api/runs/{ds}/{name}")
def api_run_patch(ds: str, name: str, req: RunPatch, dev: bool = False):
    run = guard(jobs.load_run, run_id(ds, name))
    if runner.current() and runner.current().get("run") == run["id"]:
        fail("Wait for the running step to finish before changing this run.", 409)
    if req.models is not None:
        models = guard(jobs.clean_models, req.models)
        if models != run["models"]:
            run["models"] = models
            jobs.mark_changed(run, "transcribe", include_self=False)
            store.remember_models(run["dataset"]["id"], models)
    if req.settings:
        allowed = {s["key"]: s for s in jobs.RUN_SETTINGS}
        for sid in jobs.JOBS[run["job"]]["steps"]:
            allowed.update({s["key"]: s for s in jobs.settings_for(sid)})
        changed = False
        for k, v in req.settings.items():
            if k not in allowed:
                fail(f"Unknown setting {k}.")
            if allowed[k]["kind"] == "number" and v not in (None, ""):
                try:
                    float(v)
                except (TypeError, ValueError):
                    fail(f"{allowed[k]['label']}: {v!r} is not a number.")
            if run["settings"].get(k) != v:
                run["settings"][k] = v
                changed = True
        local_only = all(k in ("device", "fp16") for k in req.settings)
        if changed and not local_only:  # how local models run doesn't change cached transcripts
            first = req.step if req.step in jobs.JOBS[run["job"]]["steps"] else (
                "find" if "find" in jobs.JOBS[run["job"]]["steps"] else "prepare")
            if "save" in req.settings or "save_message" in req.settings or \
                    "save_newer" in req.settings:
                first = None              # how to save doesn't change what was saved
            if req.settings.get("normalizer") is not None or "language" in req.settings:
                # used by every comparing step (and a new language means new transcripts)
                for sid in ("find", "curves", "prepare", "accuracy"):
                    jobs.mark_changed(run, sid)
            if first == "plant" and run["settings"].get("plant_mode") == "existing":
                # back to the dataset's own planted labels and key
                folder = jobs.run_dir(run["id"])
                ds_obj = guard(store.dataset, run["dataset"]["id"])
                if ds_obj.get("answer_key"):
                    (folder / "labels.csv").write_bytes((folder / "clean_labels.csv").read_bytes())
                    guard(external.copy_file, ds_obj, ds_obj["answer_key"], folder / "answer_key.csv")
            if first:
                jobs.mark_changed(run, first)
    jobs.save_run(run)
    return view(run, dev)


@app.delete("/api/runs/{ds}/{name}")
def api_run_delete(ds: str, name: str):
    current = runner.current()
    if current and current.get("run") == run_id(ds, name):
        fail("This run has a step running. Stop it first.", 409)
    guard(jobs.delete_run, run_id(ds, name))
    return {"ok": True}


class StepRun(BaseModel):
    force: bool = False
    only: list[int] | None = None   # transcribe: just these models (by position)


def on_finish(task):
    """Record a finished task on its run; a success makes later steps out of date."""
    try:
        run = jobs.load_run(task["run"])
    except StoreError:
        return
    sid = task["step"]
    info = run["steps"].setdefault(sid, {})
    info["task"] = task["id"]
    if sid == "transcribe":
        # Record which model wrote each transcript this task finished, even if a later
        # model failed: those transcripts are good and are reused.
        for m in (jobs.resolve_model(m) for m in run["models"]):
            path = jobs.cache_path(run, m)
            if m["slug"] and path.exists() and path.stat().st_mtime >= _ts(task["start"]):
                store.write_json(path.with_suffix(".json"),
                                 {"model": m.get("model"), "kind": m["kind"], "label": m["label"],
                                  "language": jobs.model_language(run, m)})
    if task["status"] == "ok":
        info["stale"] = False
        info["ok_at"] = task["end"]
        jobs.mark_changed(run, sid, include_self=False)
        if sid == "finish":       # keep the final transcripts apart from the run
            transcripts.save_from_run(run)
        if sid == "accuracy":
            result = jobs.summary(run, "accuracy") or {}
            transcripts.save_accuracy(run, result.get("wer"))
        if sid == "save":         # the dataset has a new version now
            try:
                external.forget_save_plan(store.dataset(run["dataset"]["id"]))
            except StoreError:
                pass
    jobs.save_run(run)


def _ts(iso):
    from datetime import datetime
    return datetime.fromisoformat(iso).timestamp() - 1


@app.post("/api/runs/{ds}/{name}/steps/{step_id}/run")
def api_step_run(ds: str, name: str, step_id: str, req: StepRun):
    run = guard(jobs.load_run, run_id(ds, name))
    if step_id not in jobs.visible_steps(run) or step_id in jobs.NO_TASK:
        fail("This step has nothing to run.")
    why = jobs.needs(run, step_id)
    if why:
        fail(why)
    cmds, problem = guard(jobs.commands, run, step_id, req.force, req.only, True)
    if problem and not cmds:
        fail(problem)
    title = f"{jobs.JOBS[run['job']]['title']} · {run['dataset']['name']}: {jobs.STEPS[step_id]['title']}"
    try:
        task = runner.start(run["id"], step_id, title, cmds, env=guard(jobs.task_env, run),
                            on_finish=on_finish)
    except Busy as e:
        fail(str(e), 409)
    run["steps"].setdefault(step_id, {})["task"] = task["id"]
    jobs.save_run(run)
    return task


# ---------------------------------------------------------------------------
# Created transcripts
# ---------------------------------------------------------------------------

@app.get("/api/transcripts")
def api_transcripts():
    return {"sets": transcripts.list_sets()}


@app.get("/api/transcripts/{ds}/{name}")
def api_transcript_set(ds: str, name: str):
    return guard(transcripts.get_set, f"{ds}/{name}")


@app.delete("/api/transcripts/{ds}/{name}")
def api_transcript_delete(ds: str, name: str):
    guard(transcripts.delete_set, f"{ds}/{name}")
    return {"ok": True}


class UseSet(BaseModel):
    name: str | None = None


@app.post("/api/transcripts/{ds}/{name}/use")
def api_transcript_use(ds: str, name: str, req: UseSet):
    dataset_id, how = guard(transcripts.use_set, f"{ds}/{name}", req.name)
    return {"dataset": dataset_id, "how": how}


# ---------------------------------------------------------------------------
# Tasks (the runner)
# ---------------------------------------------------------------------------

@app.get("/api/tasks/current")
def api_task_current():
    return {"current": runner.current()}


@app.get("/api/tasks/{task_id}")
def api_task(task_id: str):
    task = runner.get(task_id)
    if not task:
        fail("No such task", 404)
    log = runner.log_path(task_id)
    text = log.read_bytes()[-MAX_LOG:].decode("utf-8", "replace") if log.exists() else ""
    return {**task, "log": text}


@app.post("/api/tasks/{task_id}/stop")
def api_task_stop(task_id: str):
    return {"stopped": runner.stop(task_id)}


@app.get("/api/tasks/{task_id}/stream")
async def api_task_stream(task_id: str):
    """Server-sent events: the log as it grows, then an "end" event with the task."""
    if not runner.get(task_id):
        fail("No such task", 404)

    async def events():
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        pos = 0
        while True:
            finished = runner.get(task_id)["status"] != "running"
            log = runner.log_path(task_id)
            if log.exists():
                with open(log, "rb") as fh:
                    fh.seek(pos)
                    chunk = fh.read()
                    pos = fh.tell()
                text = decoder.decode(chunk)
                if text:
                    yield f"data: {json.dumps({'text': text})}\n\n"
            if finished:
                await asyncio.sleep(0.3)  # let on_finish record the result first
                yield f"event: end\ndata: {json.dumps(runner.get(task_id))}\n\n"
                return
            await asyncio.sleep(0.4)

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache"})


# ---------------------------------------------------------------------------
# Audio from MinIO
# ---------------------------------------------------------------------------

def stream_s3(client, bucket, key, range_header):
    """Stream one audio object read-only, passing the browser's Range on so seeking works."""
    if not key.lower().endswith(AUDIO_EXTS + (".opus",)):
        fail("Only audio files are served from S3.", 404)
    from botocore.exceptions import ClientError

    kwargs = {"Bucket": bucket, "Key": key}
    if range_header:
        kwargs["Range"] = range_header
    try:
        obj = client.get_object(**kwargs)
    except ClientError as e:
        code = e.response.get("Error", {}).get("Code", "")
        status = 416 if code == "InvalidRange" else 404 if code in (
            "NoSuchKey", "NoSuchBucket", "404") else 502
        fail(f"S3: {code}", status)
    except Exception as e:  # noqa: BLE001 - endpoint down, no credentials, ...
        fail(f"S3: {e}", 502)
    headers = {"Accept-Ranges": "bytes", "Content-Length": str(obj["ContentLength"]),
               "Cache-Control": "private, max-age=3600"}
    if obj.get("ContentRange"):
        headers["Content-Range"] = obj["ContentRange"]
    media = mimetypes.guess_type(key)[0] or obj.get("ContentType") or "application/octet-stream"
    return StreamingResponse(obj["Body"].iter_chunks(64 * 1024), media_type=media,
                             headers=headers, status_code=206 if obj.get("ContentRange") else 200)


@app.get("/s3/c/{conn_id}/{bucket}/{key:path}")
def s3_audio_connection(conn_id: str, bucket: str, key: str,
                        range: str | None = Header(default=None)):
    conn = guard(store.minio_connection, conn_id)
    return stream_s3(external.client_for(conn), bucket, key, range)


@app.get("/s3/{bucket}/{key:path}")
def s3_audio(bucket: str, key: str, range: str | None = Header(default=None)):
    return stream_s3(s3_client(), bucket, key, range)


@app.get("/clearml/c/{conn_id}/{dataset_id}/{path:path}")
def clearml_audio(conn_id: str, dataset_id: str, path: str,
                  range: str | None = Header(default=None)):
    """One audio file of a ClearML dataset, read in place (Range honoured, so seeking works)."""
    from clearml_source import ClearMLError
    if not path.lower().endswith(AUDIO_EXTS + (".opus",)):
        fail("Only audio files are served from ClearML.", 404)
    conn = guard(store.clearml_connection, conn_id)
    try:
        data = external.clearml_for(conn).dataset(dataset_id).read(path)
    except ClearMLError as e:
        fail(str(e), 404 if "is not in dataset" in str(e) else 502)
    media = mimetypes.guess_type(path)[0] or "application/octet-stream"
    headers = {"Accept-Ranges": "bytes", "Cache-Control": "private, max-age=86400"}
    size = len(data)
    if range and range.startswith("bytes="):
        start_s, _, end_s = range[len("bytes="):].split(",")[0].partition("-")
        try:
            if start_s:
                start, end = int(start_s), int(end_s) if end_s else size - 1
            else:
                start, end = max(size - int(end_s), 0), size - 1
        except ValueError:
            fail("Bad range.", 416)
        if start >= size:
            fail("Range not satisfiable.", 416)
        end = min(end, size - 1)
        headers["Content-Range"] = f"bytes {start}-{end}/{size}"
        return Response(data[start:end + 1], status_code=206, media_type=media, headers=headers)
    return Response(data, media_type=media, headers=headers)


# ---------------------------------------------------------------------------
# Save to server (annotate_queue.py's page)
# ---------------------------------------------------------------------------

class SaveRequest(BaseModel):
    page_path: str
    csv: str


@app.post("/api/save-human-labels")
def api_save_human_labels(req: SaveRequest):
    """Write the page's export as human_labels.csv next to the annotation page."""
    if not req.page_path.startswith("/files/"):
        fail("The page is not served from /files/.")
    page = guard(store.local_path, unquote(req.page_path[len("/files/"):]))
    folder = page.parent
    if not (folder / "utterances.csv").exists():
        fail(f"{folder.relative_to(ROOT)} is not an annotation queue folder (no utterances.csv).")
    rows = list(csv.reader(req.csv.splitlines()))
    if not rows or not {"file_name", "annotation"} <= set(rows[0]):
        fail("The CSV needs file_name and annotation columns.")
    target = folder / "human_labels.csv"
    if target.exists():
        shutil.copyfile(target, folder / "human_labels.prev.csv")
    target.write_text(req.csv, encoding="utf-8")
    # The run this queue belongs to: its final transcripts no longer include this work
    run_json = folder.parent / "run.json"
    if run_json.exists():
        try:
            run = jobs.load_run(str(folder.parent.relative_to(store.WORKSPACE)))
            jobs.mark_changed(run, "finish")
            jobs.save_run(run)
        except (StoreError, ValueError):
            pass
    return {"path": str(target.relative_to(ASR)), "rows": len(rows) - 1}
