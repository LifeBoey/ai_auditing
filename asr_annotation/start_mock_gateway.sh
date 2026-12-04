#!/usr/bin/env bash
# Start / stop the local stand-in for the Concord model catalogue gateway (mock_gateway.py).
#
# Usage, from asr_annotation:
#   PY=~/your/venv/bin/python ./start_mock_gateway.sh     # start on 127.0.0.1:8700
#   ./start_mock_gateway.sh stop
#   ./start_mock_gateway.sh status
#
# PORT defaults to 8700 (the catalogue's port), HOST to 127.0.0.1 (it has no
# authentication, like the real one; HOST=0.0.0.0 exposes it). Log: model_servers/gateway.log.
set -euo pipefail
cd "$(dirname "$0")"

PY=${PY:-python}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8700}
LOG=model_servers/gateway.log
mkdir -p model_servers
pattern="uvicorn mock_gateway:app --host [^ ]+ --port $PORT\$"

case "${1:-start}" in
  stop)
    if pkill -f "$pattern"; then
      for _ in $(seq 1 60); do pgrep -f "$pattern" >/dev/null || break; sleep 0.5; done
      echo "stopped :$PORT"
    else
      echo "not running"
    fi
    ;;
  status)
    curl -s --max-time 2 "http://localhost:$PORT/api/health" && echo || echo ":$PORT down"
    ;;
  start)
    if pgrep -f "$pattern" >/dev/null; then echo ":$PORT already running"; exit 0; fi
    nohup "$PY" -m uvicorn mock_gateway:app --host "$HOST" --port "$PORT" >"$LOG" 2>&1 &
    for _ in $(seq 1 60); do
      curl -s --max-time 1 "http://localhost:$PORT/api/health" >/dev/null && {
        echo "gateway up on http://$HOST:$PORT (models load on their first request; log: $LOG)"; exit 0; }
      sleep 0.5
    done
    echo "did not start; see $LOG"; exit 1
    ;;
  *) echo "usage: $0 [start|stop|status]"; exit 2 ;;
esac
