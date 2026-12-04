#!/usr/bin/env bash
# Start the three pipeline models as separate model servers (see model_server.py):
#
#   7001  facebook/wav2vec2-large-960h-lv60-self
#   7002  facebook/hubert-large-ls960-ft
#   7003  openai/whisper-large-v3-turbo   (--language en --chunk-length-s 30)
#
# Usage, from asr_annotation:
#   PY=~/your/venv/bin/python ./start_model_servers.sh        # start (skips running ones)
#   ./start_model_servers.sh stop                              # stop, and wait until they exit
#   ./start_model_servers.sh status                            # which ports answer /health
#
# Logs go to model_servers/<port>.log. HOST defaults to 127.0.0.1 (the servers
# have no authentication); set HOST=0.0.0.0 to expose them to other machines.
# Set HF_HUB_OFFLINE=1 to load the models from the local cache only.
set -euo pipefail
cd "$(dirname "$0")"

PY=${PY:-python}
HOST=${HOST:-127.0.0.1}
DIR=model_servers
mkdir -p "$DIR"

SERVERS=(
  "7001|facebook/wav2vec2-large-960h-lv60-self||"
  "7002|facebook/hubert-large-ls960-ft||"
  "7003|openai/whisper-large-v3-turbo|en|30"
)

pattern() { echo "uvicorn model_server:app --host [^ ]+ --port $1\$"; }
healthy() { curl -s --max-time 2 "http://localhost:$1/health" >/dev/null; }

case "${1:-start}" in
  stop)
    for entry in "${SERVERS[@]}"; do
      port=${entry%%|*}
      if pkill -f "$(pattern "$port")"; then
        for _ in $(seq 1 60); do pgrep -f "$(pattern "$port")" >/dev/null || break; sleep 0.5; done
        pgrep -f "$(pattern "$port")" >/dev/null && echo ":$port still running" || echo "stopped :$port"
      fi
    done
    ;;
  status)
    for entry in "${SERVERS[@]}"; do
      IFS='|' read -r port model _ <<<"$entry"
      if healthy "$port"; then echo ":$port up    $model"
      elif pgrep -f "$(pattern "$port")" >/dev/null; then echo ":$port loading  $model"
      else echo ":$port down  $model"; fi
    done
    ;;
  start)
    for entry in "${SERVERS[@]}"; do
      IFS='|' read -r port model language chunk <<<"$entry"
      if pgrep -f "$(pattern "$port")" >/dev/null; then
        echo ":$port already running, skipped"
        continue
      fi
      ASR_MODEL="$model" ASR_LANGUAGE="$language" ASR_CHUNK_LENGTH_S="$chunk" \
        setsid nohup "$PY" -m uvicorn model_server:app --host "$HOST" --port "$port" \
        >"$DIR/$port.log" 2>&1 &
      echo "starting :$port  $model  (log: $DIR/$port.log)"
    done
    echo "The models take about a minute to load; check with: $0 status"
    ;;
  *)
    echo "usage: $0 [start|stop|status]" >&2
    exit 2
    ;;
esac
