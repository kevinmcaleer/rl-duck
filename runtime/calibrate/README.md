# 3D motor calibration

A web page with a 3D duck that follows the real servos. Use it to:

1. **Check each servo** is the joint it should be and turns the right way.
2. **Set each joint's zero** by lining the real duck up with the 3D model
   (writes `joints_offsets` in `~/duck_config.json`, the same values
   `find_soft_offsets.py` makes).
3. **Measure each joint's real end stops** by hand, and keep a safe range a few
   degrees inside them.
4. **Write that safe range into the servos themselves**, so no program
   (walk, skills, a test script, a wrong offset) can drive a joint into its end
   stop again.

Unlike `find_soft_offsets.py`, nothing moves quickly: every servo starts limp,
and a joint only gets torque when you press **Hold** on it. Then only that joint
moves, at about 26 °/s and 35 % torque, it can't leave its safe range, and it
lets go by itself if it pushes against something for more than half a second.

## Run it

Stop any walk or skills script first, so nothing else uses the servo bus. Lay
the duck on its back or hang it up: all servos go limp when it starts.

```
workon open-duck_mini-runtime
pip install pyserial            # usually there already
python ~/rl-duck/runtime/calibrate/calibrate.py
```

Then open **http://bdx01.local:8000** on your computer (it prints the address).
`Esc` or **ALL LIMP** turns every servo off. Ctrl+C on the Pi turns them all off
and puts back each held servo's speed and torque settings.

To try the page without the duck: `python calibrate.py --sim`.

Options: `--port /dev/ttyACM0`, `--http 8000`, `--config ~/duck_config.json`,
`--limits ~/duck_joint_limits.json`.

## For each joint

Click a joint in the list (or click its part on the 3D duck). The blue ghost
shows where that joint would be at 0°, and the arc shows its range: grey is the
range in the simulator model, green is the safe range, red ticks are the end
stops you marked, blue is zero.

0. **Check direction.** Move the joint a little by hand. The same joint should
   move the same way on screen. If another joint moves, or it moves the wrong
   way, the servo ID or wiring is wrong: fix that before going on.
1. **Set zero.** Move the joint by hand until it matches the ghost, press **Set
   zero here**, then nudge (±0.2°, ±1°) until model and duck look the same.
2. **End stops.** Push the joint gently until it first touches (don't force it)
   and press **Mark min stop here**, then the other way and **Mark max stop
   here**. The safe range is the model's range cut to 5° inside your stops (the
   margin can be changed on the page).
3. **Test.** Press **Hold** and use the slider. It can't go outside the safe
   range. **Release** turns it back off.

Then press **Save offsets & limits** (backs up `duck_config.json` first and
writes `~/duck_joint_limits.json`), and **Write limits to servos…**, which shows
the table of what it will write before writing it.

The servo limits are the STS3215's own min/max position (EEPROM, kept when the
power is off). A servo given a goal past them stops at the limit. They are
computed from the **saved** offsets, so if you change offsets later (here or
with `find_soft_offsets.py`) write the limits again. **Clear limits** puts every
servo back to its full range.

## Model

`web/duck_model.json` is the Open Duck Mini v2 MuJoCo model from
apirrone/Open_Duck_Playground (the one the policies are trained on), exported by
`tools/export_model.py`. Joint angles mean the same thing on the page, in the
simulator and in the runtime. three.js (MIT, `web/vendor/`) is included so the
page works without internet.
