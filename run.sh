#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DIST="$ROOT/frontend/dist"
STAMP="$DIST/.build_commit"
NEED_BUILD=0
BUILD_ONLY=0

HOST=127.0.0.1

for arg in "$@"; do
  case "$arg" in
    --build|-b) NEED_BUILD=1 ;;
    --build-only)
      NEED_BUILD=1
      BUILD_ONLY=1
      ;;
    --accept-lan)
      HOST=0.0.0.0
      export LORA_STUDIO_ACCEPT_LAN=1
      ;;
    *)
      echo "Unknown option: $arg (expected --build, --build-only or --accept-lan)" >&2
      exit 2
      ;;
  esac
done

if [[ ! -f "$DIST/index.html" ]]; then
  NEED_BUILD=1
fi

CUR_REV="$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || true)"
DIRTY="$(git -C "$ROOT" status --porcelain -- frontend 2>/dev/null || true)"

if [[ "$NEED_BUILD" -eq 0 && -n "$CUR_REV" ]]; then
  BUILT_REV=""
  [[ -f "$STAMP" ]] && BUILT_REV="$(tr -d '[:space:]' < "$STAMP")"
  if [[ "$BUILT_REV" != "$CUR_REV" || -n "$DIRTY" ]]; then
    NEED_BUILD=1
  fi
fi

if [[ "$NEED_BUILD" -eq 1 ]]; then
  echo "Building production frontend bundle..."
  pnpm --dir "$ROOT/frontend" build
  if [[ -n "$CUR_REV" && -z "$DIRTY" ]]; then
    echo "$CUR_REV" > "$STAMP"
  fi
  echo "Build complete!"
  echo
fi

if [[ "$BUILD_ONLY" -eq 1 ]]; then
  exit 0
fi

echo "Launching LoRA Dataset Studio at http://127.0.0.1:8000"
if [[ "$HOST" == "0.0.0.0" ]]; then
  echo "LAN access is ON with no password: anyone on this network can open any folder on this PC. Other devices: http://<this PC's IP address>:8000"
fi
if command -v xdg-open >/dev/null 2>&1; then
  xdg-open "http://127.0.0.1:8000" >/dev/null 2>&1 || true
elif command -v open >/dev/null 2>&1; then
  open "http://127.0.0.1:8000" >/dev/null 2>&1 || true
fi

exec uv run --project "$ROOT/backend" python -m uvicorn main:app --app-dir "$ROOT/backend" --host "$HOST" --port 8000
