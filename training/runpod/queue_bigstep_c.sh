#!/usr/bin/env bash
# Bigger-step walk, third try (walk_m12c): replay the reference motions in the sim
# (does the duck physically make those steps?), then continue walk_m6b with the
# bigger-step reference plus foot-lift and air-time rewards, score and film.
set -uo pipefail
W=/workspace; PG=$W/Open_Duck_Playground; RL=$W/rl-duck; RUN=${RUN:-walk_m12c}
export PATH="$HOME/.local/bin:$PATH" UV_CACHE_DIR=$W/.uv-cache MUJOCO_GL=egl
unset LD_LIBRARY_PATH
cd "$PG"
uv run python "$RL/training/bigstep/install.py" "$PG"
D=playground/open_duck_mini_v2/data
echo "== $(date -u +%H:%M) replay references"
for pkl in $D/polynomial_coefficients.pkl $D/polynomial_coefficients_bigstep.pkl; do
  for hold in "" held; do
    JAX_PLATFORMS=cpu PYTHONPATH=$PG uv run python "$RL/training/eval/replay_ref.py" $pkl 0.15 $hold 2>&1 | tail -1
  done
done
out=$W/checkpoints/$RUN; mkdir -p "$out"
[ -z "$(find "$out" -mindepth 1 -maxdepth 1 -type d)" ] && \
  cp -r "$(find $W/checkpoints/walk_m6b -mindepth 1 -maxdepth 1 -type d | sort | tail -1)" "$out/"
latest=$(find "$out" -mindepth 1 -maxdepth 1 -type d | sort | tail -1)
echo "== $(date -u +%H:%M) train $RUN from $latest"
uv run playground/open_duck_mini_v2/runner.py --env bigstep --task flat_terrain_backlash \
  --num_timesteps 150000000 --output_dir "$out" --restore_checkpoint_path "$latest" >> "$out/train.log" 2>&1
echo "== $(date -u +%H:%M) trained $RUN"
last() { ls "$W/checkpoints/$1"/*.onnx | sort -t_ -k5 -n | tail -1; }
JAX_PLATFORMS=cpu uv run python "$RL/training/eval/gait_size.py" bigstep 0.15 \
  "$(last walk_m6b)" "$(last $RUN)" > $W/gait_$RUN.log 2>&1
cat $W/gait_$RUN.log | tail -5
JAX_PLATFORMS=cpu uv run python "$RL/training/render/render_learning.py" --run $out --env bigstep \
  --label "Learning to take bigger steps" --resumed-from walk_m6b --ducks 100 --seconds 6 \
  --command 0.15 0 0 0 0 0 0 --out $W/videos/$RUN.mp4 > $W/render_$RUN.log 2>&1
cp "$PG/$D/polynomial_coefficients_bigstep.pkl" "$out/"
echo "== $(date -u +%H:%M) BIGSTEP C DONE"
