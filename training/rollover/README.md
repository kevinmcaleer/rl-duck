# Roll-over policy: from its back to its front or side

The get-up policy stands up from face down or a side every time, but only 6%
of the time from flat on its back. `rollover.py` teaches just the roll: every
episode starts on its back (the get-up start bank, back starts only, some
rolled a little to one side), and the reward grows as the trunk's forward axis
turns from pointing up to pointing down, with a bonus once it is off its back.
The switcher then hands over to get-up.

## Train (on the pod)

```
cd /workspace/Open_Duck_Playground
uv run python /workspace/rl-duck/training/rollover/install.py .
bash /workspace/rl-duck/training/runpod/train.sh rollover_m5 rollover flat_terrain_backlash_body 100000000
```

## Video

```
uv run python /workspace/rl-duck/training/render/render_learning.py \
  --run /workspace/checkpoints/rollover_m5 --env rollover --task flat_terrain_backlash_body \
  --label "Learning to roll over" --ducks 64 --seconds 6 --command 0 0 0 0 0 0 0 \
  --out /workspace/videos/rollover_m5.mp4
```

## Results (rollover_m5, 2026-12-16)

Learned within 15M steps; stopped at 86M. In sim, from flat on its back: off
its back after 6 s 100% of the time (it ends face down), and the get-up
policy (getup_m4b) then stands up 100% of the time.
