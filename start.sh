#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_DIR="$ROOT_DIR/backend"
HOST="${CEIVI_HOST:-0.0.0.0}"
PORT="${CEIVI_PORT:-8000}"
DEVICE="${CEIVI_DEVICE:-auto}"
VRAM_LIMIT="${CEIVI_VRAM_LIMIT_MB:-4500}"
PID_FILE="$BACKEND_DIR/.uvicorn.pid"
LOG_FILE="$BACKEND_DIR/server.log"

export CEIVI_DEVICE="$DEVICE"
export CEIVI_VRAM_LIMIT_MB="$VRAM_LIMIT"
export PYTHONPATH="$BACKEND_DIR:${PYTHONPATH:-}"

# Prefer project venv if user created one on RTX 2060 host, otherwise current python3
if [[ -x "$BACKEND_DIR/.venv/bin/python" ]]; then
  PYTHON_BIN="$BACKEND_DIR/.venv/bin/python"
elif [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
  PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
else
  PYTHON_BIN="$(command -v python3)"
fi

MODE="foreground"
if [[ "${1:-}" == "--bg" || "${1:-}" == "--daemon" ]]; then
  MODE="background"
elif [[ "${1:-}" == "--stop" ]]; then
  if [[ -f "$PID_FILE" ]]; then
    OLD_PID="$(cat "$PID_FILE")"
    if kill -0 "$OLD_PID" 2>/dev/null; then
      kill "$OLD_PID" && echo "[Ceivi Studio] Stopped server PID $OLD_PID"
    fi
    rm -f "$PID_FILE"
  else
    echo "[Ceivi Studio] No PID file found."
  fi
  exit 0
fi

echo "============================================================"
echo "  Ceivi Studio (曦微影像) — L2 Open-Source AI Server"
echo "  URL     : http://${HOST}:${PORT}"
echo "  Device  : ${CEIVI_DEVICE} (VRAM budget: ${CEIVI_VRAM_LIMIT_MB} MB)"
echo "  Python  : ${PYTHON_BIN}"
if [[ -f "$ROOT_DIR/frontend/dist/index.html" ]]; then
  echo "  Frontend: serving built static bundle (frontend/dist)"
else
  echo "  Frontend: dist not built yet (API-only mode; run vite dev on :5173)"
fi
echo "============================================================"

if [[ "$MODE" == "background" ]]; then
  if [[ -f "$PID_FILE" ]]; then
    OLD_PID="$(cat "$PID_FILE")"
    if kill -0 "$OLD_PID" 2>/dev/null; then
      echo "[Ceivi Studio] Stopping previous server PID $OLD_PID..."
      kill "$OLD_PID" || true
      sleep 1
    fi
  fi
  nohup "$PYTHON_BIN" -m uvicorn app.main:app \
    --app-dir "$BACKEND_DIR" \
    --host "$HOST" \
    --port "$PORT" \
    --workers 1 \
    >"$LOG_FILE" 2>&1 &
  NEW_PID=$!
  echo "$NEW_PID" > "$PID_FILE"
  echo "[Ceivi Studio] Started in background (PID $NEW_PID). Logs: $LOG_FILE"
  for _ in $(seq 1 30); do
    if curl -fsS "http://127.0.0.1:${PORT}/api/health" >/dev/null 2>&1; then
      echo "[Ceivi Studio] Health check passed: http://127.0.0.1:${PORT}/api/health"
      exit 0
    fi
    sleep 0.5
  done
  echo "[Ceivi Studio] Warning: server still warming up; check $LOG_FILE"
  exit 0
else
  exec "$PYTHON_BIN" -m uvicorn app.main:app \
    --app-dir "$BACKEND_DIR" \
    --host "$HOST" \
    --port "$PORT" \
    --workers 1
fi
