#!/usr/bin/env bash
# Bigger-step walk (walk_m12): make the reference motions, train from scratch
# (the reference changed, so walk_m6b can't be continued), score and film.
set -uo pipefail
W=/workspace; PG=$W/Open_Duck_Playground; RL=$W/rl-duck
export PATH="$HOME/.local/bin:$PATH" UV_CACHE_DIR=$W/.uv-cache MUJOCO_GL=egl
unset LD_LIBRARY_PATH
echo "== $(date -u +%H:%M) making reference motions"
bash "$RL/training/bigstep/make_refs.sh" > $W/bigstep_refs.log 2>&1 || { echo "refs failed"; exit 1; }
cd "$PG"
uv run python "$RL/training/bigstep/install.py" "$PG"
out=$W/checkpoints/walk_m12; mkdir -p "$out"
echo "== $(date -u +%H:%M) train walk_m12"
uv run playground/open_duck_mini_v2/runner.py --env bigstep --task flat_terrain_backlash \
  --num_timesteps 300000000 --output_dir "$out" >> "$out/train.log" 2>&1
echo "== $(date -u +%H:%M) trained walk_m12"
JAX_PLATFORMS=cpu uv run python "$RL/training/render/render_learning.py" --run $out --env bigstep \
  --label "Learning to take bigger steps" --ducks 100 --seconds 6 --command 0.15 0 0 0 0 0 0 \
  --out $W/videos/walk_m12.mp4 > $W/render_walk_m12.log 2>&1
cp "$PG/playground/open_duck_mini_v2/data/polynomial_coefficients_bigstep.pkl" "$out/"
echo "== $(date -u +%H:%M) BIGSTEP DONE"
