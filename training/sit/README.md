# Sit policy: on its bottom, soles facing forward

`sit.py` is a Playground env built on the rl-duck posture env. Every episode
starts standing; the duck learns to lower itself onto the back of the trunk,
lean back about 49 degrees and turn its soles to face forward, then hold still.

It needs a duck whose body can touch the floor. Upstream only the soles
collide, so `training/common/body_collision.py` adds a box per link (its mesh
bounding box, collides with the floor only, no mass) and registers the task
`flat_terrain_backlash_body`. The get-up policy uses the same model.

Rewards: trunk box on the floor, lean-back near 0.85 rad, soles facing the
duck's heading, a weak hint towards the leg pose a kinematic search found
(hip 0.15, knee 0.75, ankle 0), and penalties for the head or neck touching
the floor, body speed, torque and jerky actions. No pushes, no fall
termination, 6 s episodes.

**Action scale is 1.0** (walk and posture use 0.25), so the legs can reach
the pose. The runtime switcher uses each policy's own scale.

## Train (on the pod)

```
cd /workspace/rl-duck && git pull
cd /workspace/Open_Duck_Playground
python /workspace/rl-duck/training/duck_changes/apply.py .     # M1 model changes, first
python /workspace/rl-duck/training/posture/install.py .
uv run python /workspace/rl-duck/training/sit/install.py .
bash /workspace/rl-duck/training/runpod/train.sh sit_m3 sit flat_terrain_backlash_body 300000000
```

## Video

```
uv run python /workspace/rl-duck/training/render/render_learning.py \
  --run /workspace/checkpoints/sit_m3 --env sit --task flat_terrain_backlash_body \
  --label "Learning to sit" --ducks 64 --seconds 6 --command 0 0 0 0 0 0 0 \
  --out /workspace/videos/sit_m3.mp4
```

## Results (sit_m3, 2026-12-16)

Training plateaued by 85M steps; stopped at 150M. In sim the policy sits on its
bottom 100% of the time with the soles facing forward (0.91), and never puts
its head on the floor. It chose to sit upright (lean about 0 degrees) rather
than lean back 49 degrees as the reward hinted, which is steadier and makes
getting up easier.
