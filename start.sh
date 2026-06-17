#!/usr/bin/env bash
set -euo pipefail

if ! command -v docker >/dev/null 2>&1; then
  echo "Docker is required but was not found in PATH." >&2
  exit 1
fi

is_port_free() {
  local port="$1"

  if command -v lsof >/dev/null 2>&1; then
    ! lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1
    return
  fi

  if command -v python3 >/dev/null 2>&1; then
    python3 - "$port" <<'PY'
import socket
import sys

port = int(sys.argv[1])
sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
try:
    sock.bind(("0.0.0.0", port))
except OSError:
    sys.exit(1)
else:
    sys.exit(0)
finally:
    sock.close()
PY
    return
  fi

  # If we can't check, assume free.
  return 0
}

pick_free_port() {
  local base="$1"
  local port="$base"
  local tries=0
  while ! is_port_free "$port"; do
    port=$((port + 1))
    tries=$((tries + 1))
    if [[ "$tries" -gt 50 ]]; then
      echo "Could not find a free port starting from $base" >&2
      exit 1
    fi
  done
  echo "$port"
}

API_DEFAULT_PORT=8000
DASH_DEFAULT_PORT=8501

if [[ -n "${API_HOST_PORT:-}" ]]; then
  if ! is_port_free "$API_HOST_PORT"; then
    echo "API_HOST_PORT=$API_HOST_PORT is already in use. Choose another port (e.g. 8001)." >&2
    exit 1
  fi
else
  API_HOST_PORT="$(pick_free_port "$API_DEFAULT_PORT")"
fi

if [[ -n "${DASH_HOST_PORT:-}" ]]; then
  if ! is_port_free "$DASH_HOST_PORT"; then
    echo "DASH_HOST_PORT=$DASH_HOST_PORT is already in use. Choose another port (e.g. 8502)." >&2
    exit 1
  fi
else
  DASH_HOST_PORT="$(pick_free_port "$DASH_DEFAULT_PORT")"
fi

export API_HOST_PORT
export DASH_HOST_PORT

if [[ "$API_HOST_PORT" != "$API_DEFAULT_PORT" ]]; then
  echo "Host port $API_DEFAULT_PORT is in use; using API_HOST_PORT=$API_HOST_PORT"
fi
if [[ "$DASH_HOST_PORT" != "$DASH_DEFAULT_PORT" ]]; then
  echo "Host port $DASH_DEFAULT_PORT is in use; using DASH_HOST_PORT=$DASH_HOST_PORT"
fi

echo "API will be available at: http://localhost:$API_HOST_PORT"
echo "Dashboard will be available at: http://localhost:$DASH_HOST_PORT"

# Use docker compose v2 if available; fall back to legacy.
if docker compose version >/dev/null 2>&1; then
  docker compose up --build
else
  docker-compose up --build
fi
