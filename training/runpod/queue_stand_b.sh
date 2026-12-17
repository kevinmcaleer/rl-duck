#!/usr/bin/env bash
# After queue_new_skills.sh: push-proof standing again with milder shoves
# (stand_m7b), scored against posture_m2 and stand_m7 under the same shoves.
set -uo pipefail
W=/workspace; PG=$W/Open_Duck_Playground; RL=$W/rl-duck
export PATH="$HOME/.local/bin:$PATH" UV_CACHE_DIR=$W/.uv-cache MUJOCO_GL=egl
unset LD_LIBRARY_PATH
while ! grep -q "ALL DONE" $W/queue.log; do sleep 30; done
cd "$PG"
cp "$RL/training/stand/stand.py" playground/open_duck_mini_v2/stand.py
out=$W/checkpoints/stand_m7b; mkdir -p "$out"
[ -z "$(find "$out" -mindepth 1 -maxdepth 1 -type d)" ] && \
  cp -r "$(find $W/checkpoints/posture_m2 -mindepth 1 -maxdepth 1 -type d | sort | tail -1)" "$out/"
latest=$(find "$out" -mindepth 1 -maxdepth 1 -type d | sort | tail -1)
echo "== $(date -u +%H:%M) train stand_m7b"
uv run playground/open_duck_mini_v2/runner.py --env stand --task flat_terrain_backlash \
  --num_timesteps 100000000 --output_dir "$out" --restore_checkpoint_path "$latest" >> "$out/train.log" 2>&1
last() { ls "$W/checkpoints/$1"/*.onnx | sort -t_ -k5 -n | tail -1; }
echo "== $(date -u +%H:%M) trained stand_m7b"
JAX_PLATFORMS=cpu uv run python "$RL/training/eval/skill_eval.py" stand 20 \
  "$(last posture_m2)" "$(last stand_m7)" "$(last stand_m7b)" > $W/eval_stand_b.log 2>&1 &
JAX_PLATFORMS=cpu uv run python "$RL/training/render/render_learning.py" --run $out --env stand \
  --task flat_terrain_backlash --label "Learning to catch itself when pushed" --resumed-from posture_m2 \
  --ducks 100 --seconds 8 --out $W/videos/stand_m7.mp4 --command 0 0 0 0 0 0 0 > $W/render_stand_m7b.log 2>&1 &
wait
echo "== $(date -u +%H:%M) STAND B DONE"
