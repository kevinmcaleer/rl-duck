#!/usr/bin/env bash
# Set up duckgym on a Mac (Apple Silicon or Intel) or any Linux box. No GPU needed.
#
#   bash training/mac/setup.sh
#
# Installs uv if missing, clones Open_Duck_Playground next to rl-duck (for the duck's
# MuJoCo model and reference gaits), creates training/mac/.venv, downloads upstream's
# pretrained policy, and checks that it walks in the ported environment.
# Safe to run again.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RLDUCK="$(cd "$HERE/../.." && pwd)"
PLAYGROUND="${DUCK_PLAYGROUND:-$(dirname "$RLDUCK")/Open_Duck_Playground}"
PLAYGROUND_REPO="${PLAYGROUND_REPO:-https://github.com/apirrone/Open_Duck_Playground}"
BASELINE_URL="https://github.com/apirrone/Open_Duck_Mini/raw/v2/BEST_WALK_ONNX_2.onnx"

echo "== 1/4 uv"
if ! command -v uv >/dev/null && [ ! -x "$HOME/.local/bin/uv" ]; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"

echo "== 2/4 Open_Duck_Playground (model + reference gaits) at $PLAYGROUND"
if [ -d "$PLAYGROUND/.git" ]; then
  git -C "$PLAYGROUND" pull --ff-only || echo "  not updated (local edits), carrying on"
else
  git clone --depth 1 "$PLAYGROUND_REPO" "$PLAYGROUND"
fi

echo "== 3/4 Python environment (MuJoCo, PyTorch, ONNX) in $HERE/.venv"
cd "$HERE"
uv sync

echo "== 4/4 Baseline: upstream's pretrained policy in the ported environment"
mkdir -p "$HERE/baselines"
if [ ! -f "$HERE/baselines/BEST_WALK_ONNX_2.onnx" ]; then
  curl -fsSL -o "$HERE/baselines/BEST_WALK_ONNX_2.onnx" "$BASELINE_URL" \
    || echo "  couldn't download the baseline; skipping the check"
fi
if [ -f "$HERE/baselines/BEST_WALK_ONNX_2.onnx" ]; then
  DUCK_PLAYGROUND="$PLAYGROUND" uv run python -m duckgym eval baselines/BEST_WALK_ONNX_2.onnx --seconds 10 --repeats 2
fi

cat <<MSG

Ready. From $HERE:
  uv run python -m duckgym bench                     # how fast is this Mac?
  caffeinate -dims uv run python -m duckgym train walk_m1 --preset m1
  uv run tensorboard --logdir runs                   # then open http://localhost:6006
MSG
