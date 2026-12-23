#!/usr/bin/env bash
# One-leg stand (oneleg_m13) and jump (jump_m14): train from scratch (their
# action scales differ from posture's, so posture_m2 can't be continued),
# score and film. Logs: /workspace/queue_tricks.log, evals /workspace/eval_<env>.log.
set -uo pipefail
W=/workspace; PG=$W/Open_Duck_Playground; RL=$W/rl-duck
export PATH="$HOME/.local/bin:$PATH" UV_CACHE_DIR=$W/.uv-cache MUJOCO_GL=egl
unset LD_LIBRARY_PATH
cd "$PG"
last() { ls "$W/checkpoints/$1"/*.onnx | sort -t_ -k5 -n | tail -1; }
for job in "oneleg oneleg_m13 Learning_to_stand_on_one_leg" "jump jump_m14 Learning_to_jump"; do
  set -- $job; env=$1; run=$2; label=${3//_/ }
  uv run python "$RL/training/$env/install.py" "$PG"
  out=$W/checkpoints/$run; mkdir -p "$out"
  echo "== $(date -u +%H:%M) train $run"
  uv run playground/open_duck_mini_v2/runner.py --env $env --task flat_terrain_backlash \
    --num_timesteps 150000000 --output_dir "$out" >> "$out/train.log" 2>&1
  echo "== $(date -u +%H:%M) trained $run"
  JAX_PLATFORMS=cpu uv run python "$RL/training/eval/skill_eval.py" $env 10 "$(last $run)" \
    > $W/eval_$env.log 2>&1 &
  JAX_PLATFORMS=cpu uv run python "$RL/training/render/render_learning.py" --run $out --env $env \
    --task flat_terrain_backlash --label "$label" --ducks 100 --seconds 6 \
    --command 0 1 0 0 0 0 0 --out $W/videos/$run.mp4 > $W/render_$run.log 2>&1 &
done
wait
grep -v -i "warn\|asarray\|Poly ref" $W/eval_oneleg.log $W/eval_jump.log
echo "== $(date -u +%H:%M) TRICKS DONE"
