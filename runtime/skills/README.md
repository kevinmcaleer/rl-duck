# Skill switcher

`skills.py` runs several policies on the duck and switches between them from
the Xbox controller: walk, posture (crouch and stand tall), sit and get up.
Only `--walk` is required; each other skill is there when you pass its ONNX.

```
cd ~/Open_Duck_Mini_Runtime/scripts
python ~/rl-duck/runtime/skills/skills.py \
    --walk ~/walk_m1.onnx --posture ~/posture_m2.onnx \
    --sit ~/sit_m3.onnx --getup ~/getup_m4b.onnx -p 32 --cutoff_frequency 40
```

It needs the gamepad fix from `runtime/gamepad`, which adds neck control on the
right stick.

| Control | Walk | Posture | Sitting |
|---|---|---|---|
| RB | switch to posture | switch to walk | |
| LB | faster gait (hold) | sit down | get up, then posture |
| d-pad up / down | gait frequency | taller / lower (hold) | |
| left stick | walk | head pitch and yaw | |
| right stick | turn | neck pitch and head roll | |
| Y | head mode | (always head mode) | |
| A / B / X / triggers | pause / sound / projector / antennas | same | same |

**Auto get-up** (with `--getup`): while walking or in posture, if the IMU says
the duck has tipped past about 66 degrees for half a second, it switches to
the get-up policy. Once it has been upright for a second (and get-up has run
for at least 2 s) it goes back to the skill it was in.

**Roll-over** (with `--rollover` as well): the IMU tells which way up the
duck landed. If its forward axis points up (accel x / |accel| above 0.7, so
it is on its back) it runs the roll-over policy until it is on its front or
side for half a second, then get-up. Face down or on a side, it goes straight
to get-up. No button press is needed for any of this.

The duck holds still for 0.3 s while it switches, and each policy starts with
a fresh action history. Posture always starts at normal height.

Sit and get-up use an action scale of 1.0 (walk and posture 0.25). Posture,
sit and get-up were trained with their joint targets limited to servo speed
(5.24 rad/s), so the switcher applies the same limit, starting from where the
joints are when the skill starts. `--save_obs` writes `robot_saved_obs.pkl`
as before.
