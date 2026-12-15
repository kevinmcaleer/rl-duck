# Posture policy: crouch, stand tall, neck and head

`posture.py` is a Playground env built on upstream `standing`. The duck stands
still and follows a 7-number command, the same slots as the walk:

    [height, 0, 0, neck_pitch, head_pitch, head_yaw, head_roll]

`height` runs from -1 (crouch) through 0 (the walk's home pose) to +1 (tall).
In the model, -1 is 1.2 cm lower than home and +1 is 2.8 cm higher. The crouch
is shallow because the model's knee limit is 1.57 rad and home already bends
the knee 1.37 rad. To crouch deeper, the feet would have to move out from under
the body.

Head commands are added to the head targets at servo speed, as in the M1 walk
and on the Pi. The observation is the walk's 101 numbers, with the gait phase
fixed at (1, 0).

Rewards: alive, trunk height tracking (exp, 1 cm -> 0.37), head on target,
upright, small torques and action changes, feet flat and still, hip yaw and
roll near home. Pushes stay on. Commands change every 5 s.

## Train (on the pod)

```
cd /workspace/rl-duck && git pull
python training/duck_changes/apply.py /workspace/Open_Duck_Playground   # M1 model changes
python training/posture/install.py /workspace/Open_Duck_Playground
bash training/runpod/train.sh posture_m2 posture flat_terrain_backlash 300000000
```

## Video

```
uv run python /workspace/rl-duck/training/render/render_learning.py \
  --run /workspace/checkpoints/posture_m2 --env posture --label "Learning to crouch and stand tall" \
  --ducks 64 --seconds 8 --out /workspace/videos/posture_m2.mp4
```

The runtime side (a stick for height while in posture mode) comes with the
skill switcher.
