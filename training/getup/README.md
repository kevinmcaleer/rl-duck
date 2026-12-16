# Get-up policy: from sitting, face down, on its back or side

`getup.py` builds on the sit env and its body-collision model. When the env is
built it makes a bank of 512 resting start states on the CPU: the duck is
dropped sitting, face down, on its back, on a side or crouched and wobbly, with random joints and
heading, and left to settle for 2 s with its servos holding. Each episode
starts from one of them, and the policy learns to stand back up in the
walk's home pose.

Rewards: how far the trunk points up and how high the centre of mass is (both
dense, so a duck lying flat still learns),  joints near home,
a bonus for standing (upright, tall, both feet down), feet on the floor, and
small penalties for torque, jerky actions and, once standing, moving about.
No fall termination, 8 s episodes, action scale 1.0.

Getting up from the back is the hardest case: the duck has to roll over
first. The per-start-kind results show whether it learned that.

## Train (on the pod)

```
cd /workspace/Open_Duck_Playground
uv run python /workspace/rl-duck/training/getup/install.py .
bash /workspace/rl-duck/training/runpod/train.sh getup_m4b getup flat_terrain_backlash_body 300000000
```

## Video

```
uv run python /workspace/rl-duck/training/render/render_learning.py \
  --run /workspace/checkpoints/getup_m4b --env getup --task flat_terrain_backlash_body \
  --label "Learning to get up" --ducks 64 --seconds 8 --command 0 0 0 0 0 0 0 \
  --out /workspace/videos/getup_m4.mp4
```

## Results (getup_m4b, 2026-12-16)

The first run (all rewards gated on being upright) barely learned. With dense
uprightness and centre-of-mass rewards, at 236M steps, standing after 8 s in sim:

| Start | Standing |
|---|---|
| Face down | 100% |
| On a side | 100% |
| Crouched, wobbly | 67% |
| Sitting (bank) | 38% |
| On its back | 6% |
| After the sit policy (sit_m3) | 84% |

Getting up from the back is still out of reach: it needs a roll-over move.
