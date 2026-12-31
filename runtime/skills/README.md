# Skill switcher

`skills.py` runs several policies on the duck and switches between them from
the Xbox controller: walk, posture (crouch and stand tall), sit and get up.
Only `--walk` is required; each other skill is there when you pass its ONNX.

## Work on the page without the duck (--sim)

On any computer with Python 3 and numpy (a Mac is fine; no servos, IMU, GPIO,
runtime or policy files needed):

```
git clone https://github.com/kevinmcaleer/rl-duck && cd rl-duck   # or git pull
python3 -m pip install --user numpy                                # once, if missing
python3 runtime/skills/skills.py --sim
```

Then open http://localhost:8001. This is the real `skills.py`: the same
skill switching, buttons, keys, web requests, emergency stop and saved skill
on/off settings. Only the duck is pretend (`runtime/skills/sim/`): the
"servos" follow their targets, the IMU says upright, and every skill is loaded
with made-up motions (no learning, no physics). A Simulation card on the page
knocks the duck over (face down or on its back) or stands it up, to try the
fall, roll-over and get-up flow; get-up stands it after 2 s. The terminal keys
work too when it runs in a terminal. Edit `web/app.js`, `web/index.html` or
`web/style.css` and reload the page; restart for changes to the Python.

The skill on/off choices go to `~/duck_skills_enabled.json` on that computer,
not the duck's.

## One command: every policy in ~/policies

```
~/rl-duck/runtime/skills/duck_skills.sh
```

It activates the runtime's virtualenv (`open-duck_mini-runtime`), sets
`DUCK_IMU_REMAP` for this duck, and loads the newest `<skill>_*.onnx` in
`~/policies` for each skill (walk, posture, sit, getup, rollover, safefall,
express, lookat, oneleg, jump), leaving out any it can't find. It prints what
it loaded, then runs `skills.py ... -p 32 --cutoff_frequency 40`. Extra
arguments go to `skills.py` (`--keyboard`, `--web 0`, `--fall safefall` ...).
Pin or drop one skill with its name in capitals: `WALK=~/policies/walk_m6b.onnx`
or `JUMP=none`. Big-step walks (`walk_m12*`) are skipped unless pinned, since
they need `--walk_ref`.

To make it `duck-skills` from anywhere, once:

```
echo "alias duck-skills='~/rl-duck/runtime/skills/duck_skills.sh'" >> ~/.bashrc && source ~/.bashrc
```

## By hand

```
cd ~/Open_Duck_Mini_Runtime/scripts
python ~/rl-duck/runtime/skills/skills.py \
    --walk ~/walk_m1.onnx --posture ~/posture_m2.onnx \
    --sit ~/sit_m3.onnx --getup ~/getup_m4b.onnx -p 32 --cutoff_frequency 40
```

## Live web page: current skill and the 3D duck

While `skills.py` runs it serves a page at `http://bdx01.local:8001` (or the
Pi's IP, port 8001) that shows which skill is running, what it is doing, the
commands going into the policy, and the 3D model from the calibration page
posed from the joint angles the control loop reads from the servos, tilted by
the IMU. The feet light up green when their contact switches are pressed, and
"show targets" adds a blue ghost of where the policy is sending each joint.
Everything the app prints (skill changes, fall detected, ...) is listed too.

### Driving from the page (WASD)

Tick **Drive from this page**, then hold the keys:

| Key | Does |
|---|---|
| `W` / `S` | walk forward / backward |
| `A` / `D` | turn left / right |
| `Q` / `E` | step sideways left / right |
| Shift | full speed (otherwise the speed slider) |
| space | pause / go (Xbox A) |
| `R` | walk <-> posture (Xbox RB) |
| `G` | get up |
| `1` `2` `3` | stand / crouch / sit (also buttons) |
| `L` | eyes on / off (works without ticking Drive) |
| `+` / `-` | eyes brighter / dimmer (works without ticking Drive) |
| `B` | eyes blinking on / off, as does tapping an eye on the 3D duck (works without ticking Drive) |

**Stand, crouch, sit.** Stand and crouch go to the posture skill and ease the
height to normal (0) or fully down (-1); from sitting they get up first (needs
`--getup`). Sit goes to posture for a second first if the duck is walking.
The buttons are greyed out, and the page says which flag to add, when their
policy isn't loaded. The d-pad (or `+` `-`) still sets the height by hand.

**Turning skills off and on.** Click a skill under "Skills loaded" to turn it
off (crossed out) or back on. A skill that's off never starts, from a button,
the pad or by itself: with get-up off, a fall leaves the duck limp until you
stand it up and press A or space. Turning off the skill that's running stops
it safely: a standing skill goes to posture (or walk), and get-up, roll-over,
safe fall go limp and wait to be stood up (sit gets up first if get-up is on).
Walk is always on. The choice is saved in `~/duck_skills_enabled.json` and
applied at the next start; a skill only shows here if it was loaded, so load
them all (`duck-skills`) and turn off what you don't want.

**Eyes on the 3D duck.** The model has eyes drawn on its face (placed from
`left_eye.stl` / `right_eye.stl`), which light up, dim and blink with the real
ones. Click or tap an eye to switch blinking on or off; dragging across it still
turns the view. Blinking works like the runtime's `eyes.py`: dark for 0.1 s
every 1 to 4 s, from a small thread that doesn't slow the control loop. Turning
blinking on also turns the eyes on.

**Eyes.** The Eyes card turns the eye LEDs (GPIO24 left, GPIO23 right) on and
off and steps the brightness (5 to 100%, starts at 35%). Dimming is PWM from
lgpio's own thread (`sudo apt install python3-lgpio` if it says on/off only),
so it costs the control loop nothing and doesn't touch the ears' hardware PWM.
If `expression_features.eyes` is on in `duck_config.json`, the runtime's
blinking is stopped the first time you use the eyes, since it holds the same
pins. Dimming lowers the average current, not the peak, so the LEDs still need
their series resistors.

The red **EMERGENCY STOP** button in the top right (or Esc, whether or not
driving is ticked) turns torque off on every servo at once: the duck goes limp
and falls, and `skills.py` stays paused until you restart it. The control loop
cuts torque on its next step; if it hasn't within 0.3 s, the web server does it
itself.

The duck walks only while a key is held. The page sends the keys 10 times a
second; if nothing arrives for 0.4 s (keys released, tab closed or hidden,
Wi-Fi gone) the walk command goes back to 0. Leaving the tab or unticking the
box stops it too. While the page drives, it overrides the pad's left and right
sticks for walking; the pad's buttons still work. WASD only walks in the walk
skill.

The body tilt graph shows roll (orange, + = leaning to the duck's right) and
pitch (blue, + = nose down) from the IMU for the last 5 s, with the average
and range. The walk policy keeps stepping at zero command, so the body sways
from side to side: one reading (or one screenshot) can catch it mid-sway. An
average near 0 that swings both ways is that sway; an average well away from
0 is a real lean.

The joint table lists each joint's angle as the servos report it, next to the
standing pose the policies expect. A joint far from it while the duck stands
(red) has a wrong zero in `~/duck_config.json`: fix it with the calibration
page. The policies see these same numbers.

Apart from driving, the page only watches. It reads no extra servo
data, so it does not slow the control loop (publishing a step takes a few
microseconds; the JSON is built in the web server's thread when the page asks).

- `--web 8002` uses another port, `--web 0` turns the page off.
- The calibration page (port 8000) opens the servo bus itself, so run one or
  the other, not both.
- Try the page without the duck: `python live_view.py --demo`, then open
  `http://localhost:8001`. It cycles through made-up skills.

The model and three.js are served from `../calibrate/web`, so keep both
folders of the repo together.

## iPad remote

`http://bdx01.local:8001/ipad` (or the Pi's IP) is a touch remote laid out for
an iPad mini, either way up. In Safari, Share > Add to Home Screen opens it
full screen. It works alongside the page above, on the same server.

| Control | Does |
|---|---|
| Drive pad | hold to walk, turn or step sideways; let go and it stops (same 0.4 s timeout). From stand or crouch it stands up and goes into the walk by itself |
| Stand / Crouch | the posture skill, as above |
| Pause / Go, Get up | as above (Go also carries on after a limp fall) |
| Eyes, `-` `+`, Blink | eye LEDs, brightness, blinking. Tapping an eye on the 3D duck switches blinking |
| Ears, Wiggle | little ear flicks now and then, or one wiggle. Tapping an ear on the 3D duck switches them |
| Head pad, Tilt | aims the head and keeps it there, up to 0.5 rad left/right, 0.6 up/down, 0.4 tilt; Centre goes back |
| Nod, Shake | what they say (while walking or standing) |
| Camera | live feed; the arrows make it bigger. Photo flashes the eyes. Record makes an .mp4, 10 minutes at most |
| Follow face | turns the head to keep a face in the middle of the picture. Touching the head pad takes over |
| STOP | emergency stop: torque off, restart `skills.py` to go on |

Follow face moves the head only: it doesn't turn or walk after you. It goes by
where the head servos really are when each picture is taken, so slow servos or
pictures don't make it swing past. How fast it moves is `FOLLOW_SPEED` and
`FOLLOW_EASE` at the top of `head_ears.py`: lower is calmer.

The first time you switch it on, the duck turns its head a little left, right, up
and down for about 10 seconds and watches how the picture moves. That tells it
which way to turn to bring a face to the middle, whatever way round the servos
and camera are fitted. Have it standing, pointed at something with detail in it
(not a blank wall), and keep still. The terminal says what it found, and the
answer is kept in `~/duck_face_follow.json`. If it still turns the wrong way,
or you refit the camera or a head servo, tap **Wrong way? Recheck** on the feed.

**Setting up the camera**, once, on the Pi:

```
sudo apt install -y python3-picamera2 python3-opencv opencv-data ffmpeg
```

The camera runs in its own low-priority process (`../camera/camera_server.py`,
system Python), started when the page first wants it, and the camera closes a
few seconds after the last viewer leaves. The feed is on port 8002
(`--camera_port`). Photos and videos go to `~/pictures`, so they're in the
pictures share too. The picture is turned 90 degrees clockwise, as
`duck_snap.py` does; `--camera_rotate 0` leaves it. If something is missing the
page says what, under the camera.

Anyone on your Wi-Fi can open these pages, and so drive the duck and see its
camera. Don't forward the ports to the internet.

With `--sim` the camera is a made-up room with somebody walking about, so
Follow face can be tried too (no video files are made). Head directions and
following are checked by `python3 -m unittest test_head_ears`.

## No Xbox pad: drive it from the terminal

If no gamepad is connected, `skills.py` says so and takes keys from the
terminal it runs in (an SSH session works). Pass `--keyboard` to use the keys
even with a pad connected. A terminal only sends presses, not releases, so the
arrow keys step a speed up or down and it stays until you change it or press
`s`. Switching between walk and posture puts every speed back to 0.

| Key | Does |
|---|---|
| `1` `2` `3` | stand / crouch / sit (needs `--posture`, and `--sit` for sit) |
| `o` | eyes on / off |
| `>` `<` | eyes brighter / dimmer (`+` `-` stay the d-pad) |
| `n` | eyes blinking on / off (`b` is the B button here) |
| `g` | get up now (rolls over first if on its back; needs `--getup`, and `--rollover` for its back) |
| `w` `s` | walk: faster forward / backward (each press steps the speed) |
| `a` `d` | walk: turn left / right |
| `q` `e` | walk: step sideways left / right |
| Enter or `0` | stop: every speed and head position back to 0 |
| space | pause / unpause (Xbox A) |
| arrows | walk: same as `w` `s` `a` `d`; posture: head pitch and yaw |
| `[` `]` | walk: sideways; posture: head roll |
| `i` `k` | neck up / down |
| `r` / `l` | RB (walk / posture) / LB (sit, get up from sitting, faster gait) |
| `+` `-` | d-pad up / down (taller / lower in posture, gait frequency in walk) |
| `,` `.` | IMU pitch trim -/+ 0.5 deg |
| `b` `x` `y` | B, X, Y as on the pad |
| `z` `c` | left / right trigger on / off (one leg) |
| `j` | both triggers for a moment (jump) |
| `h` | show the keys |
| Ctrl-C | stop and turn off |

To get it up from face down:

```
python ~/rl-duck/runtime/skills/skills.py --walk ~/policies/walk_m6b.onnx \
    --getup ~/policies/getup_m4b.onnx --rollover ~/policies/rollover_m5.onnx -p 32
```

Lying down for half a second already starts the auto get-up once it is
unpaused; `g` starts it at once. If the SSH connection drops, the script stops
with it.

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

**Gentle get-up** (a `getup_gentle_*.onnx` from the Mac trainer's
`--env getup_gentle`): one policy that gets up from its back too, so with it
skills.py leaves roll-over out even if `--rollover` is given, and allows 12 s
before a try counts as failed (`--recovery_timeout` sets that for any get-up).

The duck holds still for 0.3 s while it switches, and each policy starts with
a fresh action history. Posture always starts at normal height.

Sit and get-up use an action scale of 1.0 (walk and posture 0.25). Posture,
sit and get-up were trained with their joint targets limited to servo speed
(5.24 rad/s), so the switcher applies the same limit, starting from where the
joints are when the skill starts. `--save_obs` writes `robot_saved_obs.pkl`
as before.

## New skills (stand_m7, safefall_m8, walk_m9, express_m10, lookat_m11)

- **Push-proof standing** (stand_m7) uses the posture commands, so pass it as
  `--posture`. It takes a step to catch itself when bumped.
- **Rough-ground walk** (walk_m9) is a walk: pass it as `--walk`.
- **Safe fall** (`--safefall --fall safefall`; the default fall is now limp,
  see below): while walking, in posture, a gesture or
  look-at, if the IMU shows the duck tipped past about 25 degrees and still
  turning over faster than 1 rad/s for two steps, the safe-fall policy runs for
  1.5 s to keep the head off the floor and slow the landing. Then, if it
  caught itself, it goes back to walking or posture; otherwise it rolls over
  (when on its back) and gets up as before.
- **Gestures** (`--express`): in posture, **Y** nods, **B** does a wiggle
  dance, **X** looks around. Each gesture is a short script of moving commands
  fed to the express policy (`gesture_command` in skills.py); when it ends the
  duck goes back to the posture policy. In the walk B and X keep their sound
  and projector jobs.
- **Look-at** (`--lookat`): RB now cycles walk → posture → look-at → walk.
  In look-at the left stick steers where the duck looks. Camera code should
  call `set_look_target(yaw, pitch)` (each -1..1) instead. The look-at policy's
  head actions are scaled by 1.5 rad (legs 0.25), as in training.

```
python ~/rl-duck/runtime/skills/skills.py \
    --walk ~/walk_m9.onnx --posture ~/stand_m7.onnx \
    --sit ~/sit_m3.onnx --getup ~/getup_m4b.onnx --rollover ~/rollover_m5.onnx \
    --safefall ~/safefall_m8.onnx --fall safefall --express ~/express_m10.onnx --lookat ~/lookat_m11.onnx \
    -p 32 --cutoff_frequency 40
```

## Run log: what it was told against what it did

Every run writes a log to `~/duck_logs` (one `.bin` + `.json` per run, the
newest 40 are kept, about 1.7 MB a minute). Each control step records the
skill, the command, the IMU (and how old its sample was), every joint's real
angle and speed, the policy's actions, the goal it asked for, the goal really
sent (after the speed limit, filter and head commands), the foot switches and
the gait clock. Everything the app prints goes in too, with times.
`--log_dir none` turns it off.

Read it with:

    python ~/rl-duck/runtime/diagnose/run_report.py               # newest log
    python ~/rl-duck/runtime/diagnose/run_report.py --skill posture --plot sway.png

It prints the loop timing, the stance (body lean, each joint's home pose,
goal, real angle, sag, left/right differences), the sway (frequency, size,
which joints swing with it and how late they follow, what the foot switches
did) and plain-language hints. `--plot` needs matplotlib (copy the two files
to a Mac if the Pi lacks it). `--selftest` shows a report on a made-up log.

A useful recording: start `duck-skills`, let it stand still in walk (sticks
centred) for 30 s, switch to posture and let it stand 30 s, Ctrl-C.

## Falls and servo bus errors

- **Limp fall** (default, `--fall limp`): when a fall starts (tipped past about
  25 degrees and turning over faster than 1 rad/s for two steps), every servo
  goes limp, so the fall draws no current and no joint fights the floor. Once
  the duck has lain still (gyro under 0.5 rad/s) for 0.5 s, or after 5 s at
  most, the torque comes back on where the joints are and it rolls over (on
  its back) or gets up. Without `--getup` it stays limp and paused: stand it up
  and press **A** (space in the terminal or on the web page), and it eases to the start pose. `--fall safefall` runs the
  safe-fall policy instead, and `--fall none` does nothing special.
- **Soft start** (`--soft_start 3`, the default; 0 for the runtime's own): the
  runtime's start-up sets the start pose at stiffness 2 and then jumps every
  servo to full stiffness at once, the biggest current spike of a run and the
  one that reset the Pi. Instead each goal slides from where the joint is to
  the start pose over 3 s while the stiffness rises. If a joint is still far
  from the pose after that, it says the legs are pushing on something: start
  with the duck held up or on its feet, not lying down.
- **Servo errors at start-up**: if the servos don't answer while skills.py
  starts (an `OSError: Parsing error` in `set_kps`, say), it runs
  `bus_check.py` instead of showing a traceback: it lists any other program
  holding the servo port, asks each servo three times on its own, names the
  ones that miss, and prints the servo supply voltage. Run it on its own with
  `python ~/rl-duck/runtime/skills/bus_check.py`.
- **Servo bus errors**: "Parsing error" or timeouts mean a servo's reply came
  back garbled or not at all. After 5 failed reads in a row the app pauses
  holding its pose, asks each servo on its own three times and prints the ones
  that don't answer. If every servo answers, a supply dip under load is the
  likelier cause than a loose plug. Press **A** or space to go on. Stand, crouch, sit and walk/posture switching are ignored while limp; g still gets it up.

## Bigger-step walk (walk_m12)

The bigger-step walk imitates its own reference motions (longer, slower,
higher steps), and the gait phase period comes from that file. Copy
`polynomial_coefficients_bigstep.pkl` to the Pi and pass it:

```
python ~/rl-duck/runtime/skills/skills.py --walk ~/walk_m12.onnx \
    --walk_ref ~/polynomial_coefficients_bigstep.pkl ...
```

## One-leg stand and jump (oneleg_m13, jump_m14)

- **One leg** (`--oneleg`): in posture, pull the **left trigger** all the way
  to lift the left foot, the **right trigger** for the right foot; let go and
  it goes back to posture. (The d-pad's left/right already trims the IMU pitch
  bias.) Action scale 0.5.
- **Jump** (`--jump`): in posture, pull **both triggers** all the way. It hops
  for 1.5 s (`JUMP_SECONDS`), stands for 1.5 s (`JUMP_SETTLE`), then goes back
  to posture. The antennas follow the triggers as usual. Action scale 1.0.

Try both with the duck on a soft surface and a hand ready: neither has been
tried on the real duck.

```
python ~/rl-duck/runtime/skills/skills.py --walk ~/walk_m6b.onnx \
    --posture ~/posture_m2.onnx --oneleg ~/oneleg_m13.onnx --jump ~/jump_m14.onnx \
    -p 32 --cutoff_frequency 40
```

## When recovery fails

Roll-over and get-up now give up after 8 s (`RECOVERY_TIMEOUT`) and try again;
after 2 failures in a row (`RECOVERY_TRIES`) the duck pauses (press A to go
on) instead of thrashing until the battery sags. If get-up finds itself on
its back for a second, it switches to roll-over (get-up alone can't stand up
from its back).

Auto get-up and roll-over read which way up the duck is from the IMU, so the
IMU axes must be right: on this duck `export DUCK_IMU_REMAP="0,1,0, 1,0,0, 0,0,-1"`
(put it in `~/.bashrc`). skills.py warns at start if it isn't set. Without it,
front/back and left/right are swapped, so lying on its back looks like lying
on its front and it runs get-up instead of roll-over.
