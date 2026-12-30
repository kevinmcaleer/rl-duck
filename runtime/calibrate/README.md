# 3D motor calibration

A web page with a 3D duck that follows the real servos. Use it to:

1. **Check each servo** is the joint it should be and turns the right way.
2. **Set each joint's zero** by lining the real duck up with the 3D model
   (writes `joints_offsets` in `~/duck_config.json`, the same values
   `find_soft_offsets.py` makes).
3. **Set each joint's MIN and MAX** by moving it there by hand.
4. **Lock MIN and MAX into the servos themselves**, so no program
   (walk, skills, a test script, a wrong offset) can drive a joint past them.
5. **Turn torque on** for all joints and **move slowly to poses** (standing,
   zero, head up/down/left/right, or poses you save).

The view shows four angles at once: front, side, top and a quarter view you
can orbit (**Single view** switches to one big view). Scroll over a fixed view
to zoom it.

**EMERGENCY STOP** (the red button, Space or Esc) sends one broadcast packet
that turns torque off on every servo at once. The Pi also does this by itself
if the page stops talking to it for 1.5 s while any torque is on (closed tab,
Wi-Fi drop).

Unlike `find_soft_offsets.py`, nothing moves quickly: every servo starts limp,
and only gets torque when you turn it on (one joint, or **Torque ON** for all).
Powered joints run at 35 % torque by default (20/35/50/70 % on the toolbar),
the servo's own top speed is held to about 26 °/s, poses ramp all joints
together at 10 °/s by default, nothing can be sent past MIN/MAX, and a joint
lets go by itself if it pushes at near its torque level for more than half a
second. 35 % is for a duck that is hung up or lying down; it may not hold the
duck standing on the floor.

## Run it

Stop any walk or skills script first, so nothing else uses the servo bus. Lay
the duck on its back or hang it up: all servos go limp when it starts.

```
workon open-duck_mini-runtime
pip install pyserial            # usually there already
python ~/rl-duck/runtime/calibrate/calibrate.py
```

Then open **http://bdx01.local:8000** on your computer (it prints the address).
Ctrl+C on the Pi turns them all off and puts back each powered servo's speed
and torque settings.

To try the page without the duck: `python calibrate.py --sim`.

Options: `--port /dev/ttyACM0`, `--http 8000`, `--config ~/duck_config.json`,
`--limits ~/duck_joint_limits.json`.

Each row in the joint list has a torque switch: **ON** holds that servo where it
is, **off** lets it go limp. Any number can be on at once. A joint outside its
MIN/MAX can still be switched on: it holds where it is, and a move or pose takes
it back inside slowly.

Under each row's name sit its **MIN** field, its slider and its **MAX** field.
Type a value in MIN or MAX and press Enter, or press **here** to use where the
servo is now. With the row's torque **ON**, drag the slider to move that servo
(it can't go past MIN or MAX). The selected row opens its extra controls
underneath: fine-tune zero (±0.2°, ±1°), **Lock into servo** and its locked
state, **Clear MIN/MAX**, the cushion, and the servo's readings.

Each row also has **set 0** (blue: call where the servo is now 0°; only when it
is limp; an **undo** button appears until you save) and **→ 0°** (orange: turn
torque on for that servo and move it slowly to 0° at the pose speed).

## For each joint

Click a joint in the list (or click its part on the 3D duck, or use the up and
down arrow keys). The selected servo turns magenta and pulses in every view
with a name tag pointing at it, the other parts fade back (untick **fade other
parts** to stop that), and the magenta banner over the controls shows its ID,
name and angle: every button under the banner acts on that servo. The blue ghost
shows where that joint would be at 0°, and the arc shows its range: grey is the
range in the simulator model, green is the safe range, red ticks are the end
stops you marked, blue is zero.

0. **Check direction.** Move the joint a little by hand. The same joint should
   move the same way on screen. If another joint moves, or it moves the wrong
   way, the servo ID or wiring is wrong: fix that before going on.
1. **Set zero.** Move the joint by hand until it matches the ghost, press **Set
   zero here**, then nudge (±0.2°, ±1°) until model and duck look the same.
2. **MIN and MAX.** With the joint limp, move it by hand to the furthest it
   should ever go one way and press **Set MIN here**, then the other way and
   **Set MAX here**. Press **Lock into servo** to save and write that joint's
   limits into its servo; the tag next to it says whether the servo is locked.
   The limits are also kept inside the simulator model's range. An optional
   cushion (degrees inside MIN/MAX, 0 by default) applies to all joints.
3. **Test.** Press **Torque on** and use the slider. It can't go past MIN or
   MAX. **Torque off** turns it back off.

## Poses

Press **Torque ON (all joints)**, pick a pose, pick a speed and press **Move
slowly**. All joints start and finish together. **Stop moving** holds them
where they are. **Save current as pose…** stores the duck's current pose in
`~/duck_poses.json` (pose it by hand with torque off, or with the sliders).
Any joint whose MIN/MAX is tighter than the pose stops at its limit.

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
