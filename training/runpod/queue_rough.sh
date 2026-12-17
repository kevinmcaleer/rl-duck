#!/usr/bin/env bash
# After queue_stand_b.sh: the rough-ground walk again (walk_m9), after the
# first try ran out of GPU memory. Smaller height field, 4096 envs.
set -uo pipefail
W=/workspace; PG=$W/Open_Duck_Playground; RL=$W/rl-duck
export PATH="$HOME/.local/bin:$PATH" UV_CACHE_DIR=$W/.uv-cache MUJOCO_GL=egl
unset LD_LIBRARY_PATH
while ! grep -q "STAND B DONE\|trained stand_m7b" $W/queue_b.log 2>/dev/null; do sleep 30; done
cd "$PG"
uv run python "$RL/training/rough/install.py" "$PG"
out=$W/checkpoints/walk_m9
latest=$(find "$out" -mindepth 1 -maxdepth 1 -type d | sort | tail -1)
echo "== $(date -u +%H:%M) train walk_m9 from $latest"
uv run playground/open_duck_mini_v2/runner.py --env rough --task rough_terrain_duck \
  --num_timesteps 150000000 --output_dir "$out" --restore_checkpoint_path "$latest" >> "$out/train.log" 2>&1
echo "== $(date -u +%H:%M) trained walk_m9"
last() { ls "$W/checkpoints/$1"/*.onnx | sort -t_ -k5 -n | tail -1; }
JAX_PLATFORMS=cpu uv run python "$RL/training/eval/skill_eval.py" rough 20 \
  "$(last walk_m6b)" "$(last walk_m9)" > $W/eval_rough.log 2>&1 &
JAX_PLATFORMS=cpu uv run python "$RL/training/render/render_learning.py" --run $out --env rough \
  --task rough_terrain_duck --label "Learning to walk on rough ground" --resumed-from walk_m6b \
  --ducks 100 --seconds 8 --out $W/videos/walk_m9.mp4 > $W/render_walk_m9.log 2>&1 &
wait
echo "== $(date -u +%H:%M) ROUGH DONE"
