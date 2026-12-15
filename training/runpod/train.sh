#!/usr/bin/env bash
# Start (or resume) an Open_Duck_Playground training run inside tmux, so it keeps
# going if your SSH or web terminal disconnects.
#
#   bash train.sh <run_name> [env] [task] [num_timesteps]
#   bash train.sh walk_baseline                       # joystick, flat_terrain_backlash, 300M
#   bash train.sh standing_test standing flat_terrain 150000000
#
# Re-attach with:  tmux attach -t <run_name>
# TensorBoard:     bash train.sh --tensorboard   (then open port 6006 in RunPod's Connect menu)
set -euo pipefail

WORKDIR="${WORKDIR:-/workspace}"
PLAYGROUND_DIR="$WORKDIR/Open_Duck_Playground"
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="$WORKDIR/.uv-cache"
export MUJOCO_GL=egl
# JAX must use its own pip CUDA libraries, not the image's (see setup.sh).
unset LD_LIBRARY_PATH
cd "$PLAYGROUND_DIR"

if [ "${1:-}" = "--tensorboard" ]; then
  exec tmux new-session -d -s tensorboard \
    "uv run tensorboard --logdir $WORKDIR/checkpoints --host 0.0.0.0 --port 6006"
fi

RUN="${1:?usage: train.sh <run_name> [env] [task] [num_timesteps]}"
ENV_NAME="${2:-joystick}"
TASK="${3:-flat_terrain_backlash}"
STEPS="${4:-300000000}"
OUT="$WORKDIR/checkpoints/$RUN"
mkdir -p "$OUT"

# Resume from the newest checkpoint folder of this run, if there is one.
RESUME=""
latest=$(find "$OUT" -mindepth 1 -maxdepth 1 -type d | sort | tail -1 || true)
if [ -n "$latest" ]; then
  echo "Resuming from $latest"
  RESUME="--restore_checkpoint_path $latest"
fi

tmux new-session -d -s "$RUN" \
  "uv run playground/open_duck_mini_v2/runner.py --env $ENV_NAME --task $TASK \
     --num_timesteps $STEPS --output_dir $OUT $RESUME 2>&1 | tee -a $OUT/train.log"

echo "Training '$RUN' started in tmux. Attach: tmux attach -t $RUN (detach: Ctrl-b d)"
echo "Checkpoints and ONNX files: $OUT"
