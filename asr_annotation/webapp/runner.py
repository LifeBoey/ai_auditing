"""
Runs one job at a time in a background thread. A job is a list of commands run
one after another (stopping at the first failure); their output goes to
runs/<id>.log, and every job is recorded in runs/history.json.
"""

import os
import json
import signal
import threading
import subprocess
from datetime import datetime
from pathlib import Path


class Busy(RuntimeError):
    pass


def now():
    return datetime.now().isoformat(timespec="seconds")


class Runner:
    def __init__(self, runs_dir):
        self.runs_dir = Path(runs_dir)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.history_path = self.runs_dir / "history.json"
        self.lock = threading.Lock()
        self.proc = None
        self.stopping = False
        self.runs = []
        if self.history_path.exists():
            try:
                self.runs = json.loads(self.history_path.read_text(encoding="utf-8"))
            except ValueError:
                self.runs = []
        # Jobs that were running when the server last stopped
        for run in self.runs:
            if run["status"] == "running":
                run["status"] = "interrupted"
        self._save()

    def _save(self):
        tmp = self.history_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.runs, indent=1), encoding="utf-8")
        tmp.replace(self.history_path)

    def log_path(self, run_id):
        return self.runs_dir / f"{run_id}.log"

    def current(self):
        with self.lock:
            return next((dict(r) for r in self.runs if r["status"] == "running"), None)

    def get(self, run_id):
        with self.lock:
            return next((dict(r) for r in self.runs if r["id"] == run_id), None)

    def history(self, limit=None):
        with self.lock:
            runs = [dict(r) for r in reversed(self.runs)]
        return runs[:limit] if limit else runs

    def start(self, pipeline, step, title, commands):
        """commands: list of {"argv", "cwd", "display"}. Raises Busy if a job is running."""
        with self.lock:
            running = next((r for r in self.runs if r["status"] == "running"), None)
            if running:
                raise Busy(f"Busy: {running['title']} is running (started {running['start']}).")
            run_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            run = {"id": run_id, "pipeline": pipeline, "step": step, "title": title,
                   "commands": [c["display"] for c in commands], "cwd": commands[0]["cwd"],
                   "start": now(), "end": None, "status": "running", "exit_code": None}
            self.runs.append(run)
            self.stopping = False
            self._save()
        self.log_path(run_id).write_text("", encoding="utf-8")
        threading.Thread(target=self._run, args=(run_id, commands), daemon=True).start()
        return dict(run)

    def _run(self, run_id, commands):
        code, status = 0, "ok"
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        with open(self.log_path(run_id), "ab", buffering=0) as log:
            for c in commands:
                with self.lock:
                    stopped = self.stopping
                if stopped:
                    log.write(b"Stopped.\n")
                    status = "stopped"
                    break
                log.write(f"$ {c['display']}\n".encode())
                try:
                    proc = subprocess.Popen(c["argv"], cwd=c["cwd"], env=env,
                                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                            start_new_session=True)
                except OSError as e:
                    log.write(f"Could not start: {e}\n".encode())
                    code, status = 1, "failed"
                    break
                with self.lock:
                    self.proc = proc
                for chunk in iter(lambda: proc.stdout.read1(4096), b""):
                    log.write(chunk)
                code = proc.wait()
                with self.lock:
                    self.proc = None
                    stopped = self.stopping
                if stopped:
                    log.write(b"\nStopped.\n")
                    status = "stopped"
                    break
                if code != 0:
                    log.write(f"\nExited with code {code}.\n".encode())
                    status = "failed"
                    break
                log.write(b"\n")
        with self.lock:
            run = next(r for r in self.runs if r["id"] == run_id)
            run.update(end=now(), status=status, exit_code=code)
            self._save()

    def stop(self, run_id):
        with self.lock:
            run = next((r for r in self.runs if r["id"] == run_id), None)
            if not run or run["status"] != "running":
                return False
            self.stopping = True
            if self.proc and self.proc.poll() is None:
                os.killpg(self.proc.pid, signal.SIGTERM)
        return True
