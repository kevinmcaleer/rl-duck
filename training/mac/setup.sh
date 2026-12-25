#!/usr/bin/env bash
# Set up the Mac trainer (run once, from anywhere):
#
#   bash training/mac/setup.sh
#
# Clones Open_Duck_Playground next to rl-duck (only its model files and
# reference gait are used: no JAX), installs uv if needed and makes the
# Python environment in training/mac/.venv. Safe to run again.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
RLDUCK=$(cd "$HERE/../.." && pwd)
PG="${DUCK_PLAYGROUND:-$(dirname "$RLDUCK")/Open_Duck_Playground}"

if [ ! -d "$PG/playground/open_duck_mini_v2" ]; then
  echo "== Cloning Open_Duck_Playground into $PG"
  git clone --depth 1 https://github.com/apirrone/Open_Duck_Playground "$PG"
fi
if ! command -v uv >/dev/null; then
  echo "== Installing uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
echo "== Python environment"
cd "$HERE"
uv sync
echo "== Check"
DUCK_PLAYGROUND="$PG" uv run python -c "
import torch, mujoco
from duckmac.envs import Walk
env = Walk(16)
print('MuJoCo', mujoco.__version__, '| torch', torch.__version__, '| MPS', torch.backends.mps.is_available(), '| duck OK')
"
echo
echo "Ready. Next, from $HERE:"
echo "  uv run python -m duckmac.bench                      # how fast this Mac trains"
echo "  uv run python -m duckmac.train --env walk --run walk_mac1"
