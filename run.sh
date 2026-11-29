#!/usr/bin/env bash
# Serve jepa-viz on localhost.
set -euo pipefail
cd "$(dirname "$0")"

usage() {
  cat <<'HELP'
Usage: ./run.sh [options]

Starts the visualization on http://localhost:5273 and opens it in your browser.
Installs npm dependencies on first run. The trained model ships in public/model,
so nothing else is needed.

Options:
  --port N     Serve on port N (default 5273; the next free port is used if taken)
  --no-open    Do not open a browser window
  --build      Serve the optimized production build instead of the dev server
  --train      Retrain the model first, then serve. Needs uv; about half an
               hour on a CPU. Downloads Imagenette (99 MB) into training/data.
  -h, --help   Show this help

Other commands:
  npm test             Check the browser forward pass against PyTorch's answers
  npm run typecheck    Type-check the TypeScript
  cd training && uv run train.py --help    Training knobs
HELP
}

port=5273
open=--open
build=0
train=0
while [ $# -gt 0 ]; do
  case "$1" in
    --port) port="${2:?--port needs a number}"; shift 2 ;;
    --no-open) open=""; shift ;;
    --build) build=1; shift ;;
    --train) train=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

command -v node >/dev/null || { echo "Node.js 20 or newer is required: https://nodejs.org" >&2; exit 1; }
major="$(node -p 'process.versions.node.split(".")[0]')"
[ "$major" -ge 20 ] || { echo "Node.js 20 or newer is required; found $(node -v)." >&2; exit 1; }

if [ ! -d node_modules ] || [ package-lock.json -nt node_modules ]; then
  echo "Installing dependencies..."
  npm ci
  touch node_modules
fi

if [ "$train" -eq 1 ]; then
  command -v uv >/dev/null || { echo "--train needs uv: https://docs.astral.sh/uv/" >&2; exit 1; }
  (cd training && uv run train.py --name nano && uv run export.py out/nano.pt)
fi

[ -f public/model/nano-ijepa.bin ] || { echo "public/model/nano-ijepa.bin is missing. Run ./run.sh --train to create it." >&2; exit 1; }

if [ "$build" -eq 1 ]; then
  npm run build
  exec npx vite preview --port "$port" $open
fi
exec npx vite --port "$port" $open
