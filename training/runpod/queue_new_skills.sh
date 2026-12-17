#!/usr/bin/env bash
# Train, score and film the five new skills one after another (M7-M11).
#
#   nohup bash training/runpod/queue_new_skills.sh > /workspace/queue.log 2>&1 &
#
# Each run that continues an older policy starts from a copy of that policy's
# newest checkpoint. Renders and evals run on the CPU while the next run
# trains on the GPU. A run whose ONNX files already exist is skipped, so the
# script can be started again after a stop.
set -uo pipefail
W=/workspace
PG=$W/Open_Duck_Playground
RL=$W/rl-duck
export PATH="$HOME/.local/bin:$PATH" UV_CACHE_DIR=$W/.uv-cache MUJOCO_GL=egl
unset LD_LIBRARY_PATH
cd "$PG"

for i in stand safefall rough express lookat; do uv run python "$RL/training/$i/install.py" "$PG"; done

newest_ckpt() { find "$W/checkpoints/$1" -mindepth 1 -maxdepth 1 -type d | sort | tail -1; }

train() {  # run env task steps [resume_from_run]
  local run=$1 env=$2 task=$3 steps=$4 from=${5:-}
  local out=$W/checkpoints/$run
  if ls "$out"/*.onnx >/dev/null 2>&1 && [ -f "$out/.done" ]; then echo "== $run already done"; return; fi
  mkdir -p "$out"
  local resume=""
  if [ -n "$from" ] && [ -z "$(find "$out" -mindepth 1 -maxdepth 1 -type d)" ]; then
    cp -r "$(newest_ckpt "$from")" "$out/"
  fi
  local latest; latest=$(find "$out" -mindepth 1 -maxdepth 1 -type d | sort | tail -1)
  [ -n "$latest" ] && resume="--restore_checkpoint_path $latest"
  echo "== $(date -u +%H:%M) train $run ($env, $task, $steps) $resume"
  uv run playground/open_duck_mini_v2/runner.py --env "$env" --task "$task" \
    --num_timesteps "$steps" --output_dir "$out" $resume >> "$out/train.log" 2>&1
  touch "$out/.done"
  echo "== $(date -u +%H:%M) trained $run"
}

film() {  # run env task label resumed_from seconds extra...
  local run=$1 env=$2 task=$3 label=$4 from=$5 secs=$6; shift 6
  (
    JAX_PLATFORMS=cpu uv run python "$RL/training/render/render_learning.py" --run "$W/checkpoints/$run" \
      --env "$env" --task "$task" --label "$label" ${from:+--resumed-from "$from"} \
      --ducks 100 --seconds "$secs" --out "$W/videos/$run.mp4" "$@" > "$W/render_$run.log" 2>&1
    echo "== $(date -u +%H:%M) filmed $run"
  ) &
}

score() {  # env seconds onnx...
  local env=$1 secs=$2; shift 2
  (JAX_PLATFORMS=cpu uv run python "$RL/training/eval/skill_eval.py" "$env" "$secs" "$@" \
     > "$W/eval_$env.log" 2>&1; echo "== $(date -u +%H:%M) scored $env") &
}

last_onnx() { ls "$W/checkpoints/$1"/*.onnx | sort -t_ -k5 -n | tail -1; }
first_onnx() { ls "$W/checkpoints/$1"/*.onnx | sort -t_ -k5 -n | head -1; }

train stand_m7 stand flat_terrain_backlash 100000000 posture_m2
film stand_m7 stand flat_terrain_backlash "Learning to catch itself when pushed" posture_m2 8 --command 0 0 0 0 0 0 0
score stand 20 "$(last_onnx posture_m2)" "$(last_onnx stand_m7)"

train safefall_m8 safefall flat_terrain_backlash_body 100000000
film safefall_m8 safefall flat_terrain_backlash_body "Learning to fall safely" "" 3 --command 0 0 0 0 0 0 0
score safefall 3 "$(first_onnx safefall_m8)" "$(last_onnx safefall_m8)"

train walk_m9 rough rough_terrain_duck 150000000 walk_m6b
film walk_m9 rough rough_terrain_duck "Learning to walk on rough ground" walk_m6b 8
score rough 20 "$(last_onnx walk_m6b)" "$(last_onnx walk_m9)"

train express_m10 express flat_terrain_backlash 100000000 posture_m2
film express_m10 express flat_terrain_backlash "Learning to dance" posture_m2 8
score express 10 "$(last_onnx posture_m2)" "$(last_onnx express_m10)"

train lookat_m11 lookat flat_terrain_backlash 100000000 posture_m2
film lookat_m11 lookat flat_terrain_backlash "Learning to look at things" posture_m2 8
score lookat 10 "$(last_onnx posture_m2)" "$(last_onnx lookat_m11)"

wait
echo "== $(date -u +%H:%M) ALL DONE"
