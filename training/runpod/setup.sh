#!/usr/bin/env bash
# One-command setup of an Open_Duck_Playground training box on a RunPod GPU pod.
#
# Use a pod with an NVIDIA GPU (RTX 4090 or L40S is plenty), an Ubuntu + CUDA 12
# template, and a network volume mounted at /workspace so checkpoints survive a
# pod stop. Then, in the pod's terminal:
#
#   curl -fsSL https://raw.githubusercontent.com/kevinmcaleer/rl-duck/main/training/runpod/setup.sh | bash
#
# or, from a clone of rl-duck:  bash training/runpod/setup.sh
#
# Re-running is safe: it updates the clone and re-syncs the environment.
set -euo pipefail

WORKDIR="${WORKDIR:-/workspace}"
PLAYGROUND_REPO="${PLAYGROUND_REPO:-https://github.com/apirrone/Open_Duck_Playground}"
PLAYGROUND_DIR="$WORKDIR/Open_Duck_Playground"

echo "== 1/5 GPU check"
if ! command -v nvidia-smi >/dev/null; then
  echo "nvidia-smi not found: this pod has no NVIDIA GPU. Pick a GPU pod." >&2
  exit 1
fi
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
driver_major=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
if [ "$driver_major" -lt 525 ]; then
  echo "Driver $driver_major is too old for JAX with CUDA 12 (needs 525 or newer)." >&2
  exit 1
fi

echo "== 2/5 System packages"
SUDO=""
[ "$(id -u)" -ne 0 ] && SUDO="sudo"
export DEBIAN_FRONTEND=noninteractive
$SUDO apt-get update -qq
$SUDO apt-get install -y -qq git git-lfs build-essential tmux libgl1 libegl1 libosmesa6 >/dev/null

echo "== 3/5 uv"
if ! command -v uv >/dev/null && [ ! -x "$HOME/.local/bin/uv" ]; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
# Keep uv's cache on the volume so a new pod doesn't re-download JAX and TensorFlow.
export UV_CACHE_DIR="$WORKDIR/.uv-cache"

echo "== 4/5 Open_Duck_Playground and rl-duck"
mkdir -p "$WORKDIR"
RLDUCK_DIR="$WORKDIR/rl-duck"
if [ -d "$RLDUCK_DIR/.git" ]; then
  git -C "$RLDUCK_DIR" pull --ff-only || echo "rl-duck: not updated (local branch), carrying on"
else
  git clone https://github.com/kevinmcaleer/rl-duck "$RLDUCK_DIR"
fi
if [ -d "$PLAYGROUND_DIR/.git" ]; then
  git -C "$PLAYGROUND_DIR" pull --ff-only || echo "Playground: not updated (local edits), carrying on"
else
  git clone "$PLAYGROUND_REPO" "$PLAYGROUND_DIR"
fi
cd "$PLAYGROUND_DIR"
# Open_Duck_Playground has no lock file and unpinned dependencies. Resolve them as
# of its last upstream commit (Aug 2025): MuJoCo 4.x dropped `mujoco.mjx`, which
# the Playground imports, and newer mujoco_playground needs it too.
PIN_DATE="${PIN_DATE:-2025-08-06T00:00:00Z}"
if ! grep -q '^exclude-newer' pyproject.toml; then
  printf '\n[tool.uv]\nexclude-newer = "%s"\n' "$PIN_DATE" >> pyproject.toml
  rm -f uv.lock
fi
uv sync

echo "== 5/5 JAX sees the GPU?"
export MUJOCO_GL=egl
# The RunPod PyTorch image points LD_LIBRARY_PATH at its own CUDA, which stops
# JAX loading the CUDA 12 libraries it installed ("Unable to load cuSPARSE").
unset LD_LIBRARY_PATH
uv run python - <<'PY'
import sys
import jax
from mujoco import mjx  # noqa: F401  (fails if MuJoCo is too new for the Playground)
devices = jax.devices()
print("JAX", jax.__version__, devices)
if not any(d.platform == "gpu" for d in devices):
    sys.exit("JAX is running on CPU only: check the CUDA 12 driver on this pod.")
PY

cat >> "$HOME/.bashrc" <<RC

# Open Duck training (added by rl-duck setup.sh)
export PATH="\$HOME/.local/bin:\$PATH"
export UV_CACHE_DIR="$WORKDIR/.uv-cache"
export MUJOCO_GL=egl
unset LD_LIBRARY_PATH
RC

echo
echo "Ready. Start the baseline walk (300M steps) with:"
echo "  bash $RLDUCK_DIR/training/runpod/train.sh walk_baseline"
