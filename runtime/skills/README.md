# Skill switcher

`skills.py` runs more than one policy on the duck and switches between them
from the Xbox controller. Right now there are two skills: walk, and posture
(crouch and stand tall).

```
cd ~/Open_Duck_Mini_Runtime/scripts
python ~/rl-duck/runtime/skills/skills.py \
    --walk ~/walk_m1.onnx --posture ~/posture_m2.onnx -p 32 --cutoff_frequency 40
```

It needs the gamepad fix from `runtime/gamepad`, which adds neck control on the
right stick.

| Control | Walk | Posture |
|---|---|---|
| RB | switch to posture | switch to walk |
| d-pad up / down | gait frequency | taller / lower (hold) |
| left stick | walk | head pitch and yaw |
| right stick | turn | neck pitch and head roll |
| Y | head mode | (always head mode) |
| A / B / X / triggers | pause / sound / projector / antennas | same |

The duck holds still for 0.3 s while it switches, and each policy starts with
a fresh action history. Posture always starts at normal height.

Sit and get-up will be added here once they are trained. `--save_obs` writes
`robot_saved_obs.pkl` as before.
