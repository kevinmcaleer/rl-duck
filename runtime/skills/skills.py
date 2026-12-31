"""Run several duck skills and switch between them from the Xbox controller.

Skills: walk, posture (crouch / stand tall with neck and head), sit, get up,
roll over, safe falling, expressive gestures and look-at.

    cd ~/Open_Duck_Mini_Runtime/scripts
    python ~/rl-duck/runtime/skills/skills.py \
        --walk ~/walk_m1.onnx --posture ~/posture_m2.onnx \
        --sit ~/sit_m3.onnx --getup ~/getup_m4b.onnx -p 32 --cutoff_frequency 40

Controls
    RB            switch walk <-> posture (the duck pauses for a moment)
    Walk          as before: left stick walks, right stick turns,
                  Y toggles head mode, LB faster gait, d-pad up/down gait frequency
    Posture       d-pad up / down: taller / lower (hold to keep going)
                  left stick: head pitch (up/down) and yaw (left/right)
                  right stick: neck pitch (up/down) and head roll (left/right)
    LB in posture sit down (needs --sit)
    LB when sitting get up (needs --getup), then back to posture
    Auto get-up   with --getup, if the duck lies tilted more than ~65 degrees
                  for half a second while walking or in posture, it runs the
                  get-up policy and then goes back to what it was doing.
                  With --rollover too, if it landed on its back (IMU accel x
                  pointing up) it rolls over first, then gets up
    Limp fall     (default, --fall limp) if the duck tips past ~25 degrees while
                  turning over faster than 1 rad/s when walking or in posture,
                  every servo goes limp (torque off), so the fall pulls no
                  current and nothing fights the floor. Once it has lain still
                  for LIMP_STILL_SECONDS the torque comes back where the joints
                  are and it gets up as above. Without --getup it stays limp and
                  paused: stand it up and press A (it eases to the start pose).
    Safe fall     with --safefall and --fall safefall, it runs the safe-fall
                  policy for 1.5 s instead (head kept off the floor, fall
                  slowed), then gets up as above
    Bus errors    after BUS_FAIL_STEPS failed servo reads in a row ("Parsing
                  error", timeouts) it pauses holding its pose, asks each servo
                  on its own and prints which ones don't answer. A goes on.
    Gestures      with --express, in posture: Y nod, B wiggle dance,
                  X look around (B and X keep their sound and projector jobs
                  in the walk)
    Look-at       with --lookat, RB goes walk -> posture -> look-at -> walk;
                  in look-at the left stick says where to look (left/right,
                  up/down), until the camera code feeds set_look_target()
    One leg       with --oneleg, in posture: pull the left trigger all the way to
                  lift the left foot, the right trigger for the right foot;
                  let go to put it down
    Jump          with --jump, in posture: pull both triggers all the way to
                  hop for JUMP_SECONDS, then it settles and goes back to posture
    A pause, B sound, X projector, triggers antennas, as before

Web page: http://<pi>:8001 shows the skill and a 3D duck; tick "Drive from
this page" to walk with W A S D (see live_view.py). http://<pi>:8001/ipad is a
touch remote for an iPad mini, with the camera (see README.md).

No Xbox pad? With no gamepad found (or with --keyboard) it is driven from the
terminal it runs in, over SSH too: see keyboard_controller.py, or press h.
g gets the duck up (rolling over first if it is on its back).

Push-proof standing (stand_m7) takes the posture commands: pass it as
--posture. The rough-ground walk (walk_m9) is a walk: pass it as --walk.

It reuses RLWalk from v2_rl_walk_mujoco.py for the hardware, the IMU, the
observation and the gamepad, and only changes which policy runs and what goes
into the 7-number command:
    walk     [vx, vy, yaw, neck, head_pitch, head_yaw, head_roll]
    posture  [height, 0, 0, neck, head_pitch, head_yaw, head_roll]
             height -1 (crouch) .. 0 (normal) .. +1 (tall); gait phase fixed (1, 0)
    sit, getup, rollover, safefall [0, 0, 0, 0, 0, 0, 0]; gait phase fixed (1, 0)
    express  [height, sway, twist, neck, head_pitch, head_yaw, head_roll]
    lookat   [height, look_yaw, look_pitch, 0, 0, 0, 0]; head actions x 1.5 rad
    oneleg   [0, side, 0, neck, head_pitch, head_yaw, head_roll]; side +1 lifts
             the left foot, -1 the right; action scale 0.5
    jump     [0, jump, 0, 0, 0, 0, 0]; jump 1 hops, 0 stands; action scale 1.0

Sit and get-up were trained with an action scale of 1.0 (walk and posture
0.25), and every policy but the walk was trained with its targets limited to
servo speed (5.24 rad/s), so the same limit is applied here.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SIM = "--sim" in sys.argv  # no duck: the stand-in runtime in sim/ (see --sim)
if SIM:
    os.environ["DUCK_SIM"] = "1"
    sys.path.insert(0, os.path.join(HERE, "sim"))
else:
    RUNTIME = os.environ.get("DUCK_RUNTIME", os.path.expanduser("~/Open_Duck_Mini_Runtime"))
    SCRIPTS = os.path.join(RUNTIME, "scripts")
    sys.path.insert(0, SCRIPTS)
    os.chdir(SCRIPTS)  # the walk script loads its files relative to scripts/

from mini_bdx_runtime.onnx_infer import OnnxInfer  # noqa: E402
from mini_bdx_runtime.rl_utils import make_action_dict  # noqa: E402
import v2_rl_walk_mujoco  # noqa: E402
from v2_rl_walk_mujoco import HOME_DIR, RLWalk  # noqa: E402
from keyboard_controller import KeyboardController, have_joystick  # noqa: E402
from camera_link import CameraLink  # noqa: E402
from head_ears import DirectionCheck, EarMoves, HeadControl, directions  # noqa: E402
from live_view import LiveView, _Tee  # noqa: E402
from run_log import RunLog  # noqa: E402

HEIGHT_RATE = 1.0  # height command units per second while the d-pad is held
SWITCH_PAUSE = 0.3  # s of holding still when switching skill
ACTION_SCALE = {"sit": 1.0, "getup": 1.0, "rollover": 1.0, "safefall": 1.0,
                "oneleg": 0.5, "jump": 1.0}  # others: --action_scale
CROUCH_HEIGHT = -1.0  # posture height command for "crouch" (stand is 0)
WALK_HEIGHT = 0.1  # asked to walk while crouched: stand up to within this of normal first
SIT_AFTER_POSTURE = 1.0  # s in posture before sitting when asked to sit while walking
JUMP_SECONDS = 1.5  # s of jump command per trigger pull
JUMP_SETTLE = 1.5  # s of standing command after it, before posture
LOOKAT_HEAD_SCALE = 1.5  # rad: look-at's head actions (5-8) were trained with this
TIP_UPRIGHTNESS = 0.9  # accel z / |accel| below this (~25 deg) ...
TIP_RATE = 1.0  # ... while the gyro reads above this (rad/s): a fall has started
TIP_STEPS = 2  # for this many control steps in a row
SAFEFALL_SECONDS = 1.5
MAX_MOTOR_VELOCITY = 5.24  # rad/s, the training limit for posture, sit, get-up
FALL_UPRIGHTNESS = 0.4  # accel z / |accel| below this counts as fallen (~66 deg)
FALL_SECONDS = 0.5
ON_BACK = 0.7  # accel x / |accel| above this: lying on its back (forward axis up)
ROLLED = 0.3  # roll-over is done once below this for ROLLED_SECONDS
ROLLED_SECONDS = 0.5
UP_UPRIGHTNESS = 0.95  # get-up is done once above this ...
UP_SECONDS = 1.0  # ... for this long
GETUP_MIN_SECONDS = 2.0  # and has run at least this long
RECOVERY_TIMEOUT = 8.0  # s: roll-over or get-up that hasn't finished by then has failed
GENTLE_RECOVERY_TIMEOUT = 12.0  # s: the gentle get-up rolls off its back itself, so it gets longer
RECOVERY_TRIES = 2  # failed recoveries in a row before it stops and pauses
LIMP_STILL_RATE = 0.5  # rad/s: gyro below this counts as lying still after a limp fall
LIMP_STILL_SECONDS = 0.5  # ... for this long, then torque back on and get up
LIMP_MIN_SECONDS = 0.5  # stay limp at least this long
LIMP_MAX_SECONDS = 5.0  # get up anyway after this long, still or not
BUS_FAIL_STEPS = 5  # failed servo reads in a row before it stops and checks each servo
SKILL_SETTINGS = os.path.expanduser("~/duck_skills_enabled.json")  # skills turned off on the web page
STANDING = ("walk", "posture", "express", "lookat", "oneleg", "jump")
# Limits of the head commands: neck, pitch, yaw, roll (rad), as the Xbox pad's.
HEAD_LOW, HEAD_HIGH = np.array([-0.34, -0.78, -0.5, -0.5]), np.array([1.1, 0.78, 0.5, 0.5])
SOFT_START_SECONDS = 3.0  # start-up: ease to the start pose and stiffness over this long (--soft_start)
SOFT_START_KP = 2  # stiffness the soft start begins from (the runtime's "low kps")
SOFT_START_MISS = 0.35  # rad: a joint this far from the start pose after it is pushing on something
SOFT_START_RATE = 25  # goal and stiffness updates per second during the soft start
EXPECTED_IMU_REMAP = "0,1,0, 1,0,0, 0,0,-1"  # Kev's duck (rl-duck runtime/bno085)


def gesture_command(name, t, height=0.0):
    """The express policy's 7 commands for a gesture t seconds in, None when done.

    [height, sway, twist, neck_pitch, head_pitch, head_yaw, head_roll]
    """
    length = {"nod": 2.5, "dance": 6.0, "look_around": 5.0}[name]
    if t >= length:
        return None
    # Ease in and out over 0.4 s so the start and end are smooth.
    env = min(1.0, t / 0.4, (length - t) / 0.4)
    w = 2 * np.pi
    c = np.zeros(7)
    c[0] = height
    if name == "nod":
        c[3] = 0.15 * np.sin(w * 1.2 * t)
        c[4] = 0.45 * np.sin(w * 1.2 * t)
    elif name == "dance":
        c[0] = height + 0.4 * np.sin(w * 2.0 * t)
        c[1] = np.sin(w * 1.0 * t)
        c[2] = 0.6 * np.sin(w * 1.0 * t + np.pi / 2)
        c[6] = 0.3 * np.sin(w * 1.0 * t)
    else:  # look_around
        c[5] = 1.2 * np.sin(w * 0.25 * t)
        c[4] = 0.3 * np.sin(w * 0.5 * t)
    c[1:] *= env
    return c


class Skills(RLWalk):
    def __init__(
        self, walk_onnx, posture_onnx=None, sit_onnx=None, getup_onnx=None, rollover_onnx=None,
        safefall_onnx=None, express_onnx=None, lookat_onnx=None, oneleg_onnx=None,
        jump_onnx=None, fall="limp", **kwargs,
    ):
        super().__init__(walk_onnx, commands=True, **kwargs)
        self.policies = {"walk": self.policy}
        for name, path in (
            ("posture", posture_onnx),
            ("sit", sit_onnx),
            ("getup", getup_onnx),
            ("rollover", rollover_onnx),
            ("safefall", safefall_onnx),
            ("express", express_onnx),
            ("lookat", lookat_onnx),
            ("oneleg", oneleg_onnx),
            ("jump", jump_onnx),
        ):
            if path:
                self.policies[name] = OnnxInfer(path, awd=True)
        self.loaded = dict(self.policies)  # every policy given; self.policies holds the ones turned on
        self.base_action_scale = self.action_scale
        self.skill = "walk"
        self.height = 0.0
        self.walk_head_mode = False
        self.policy_targets = None  # servo-speed limiting, None = off (walk)
        self.after_getup = "walk"
        self.fallen_for = 0.0
        self.up_for = 0.0
        self.skill_started = time.time()
        self.tipping_for = 0
        self.gesture = None  # (name, start time) while express plays one
        self.look = np.zeros(2)  # look-at target, -1..1 each
        self.failed_recoveries = 0
        self.back_for = 0.0  # time on its back while get-up runs
        self.side = 0.0  # one-leg: +1 lift left foot, -1 right
        self.jump_started = 0.0
        self.live = None  # LiveView when the web page is on (--web)
        self.web_driving = False
        self.estopped = False
        self.fall = fall  # "limp", "safefall" or "none": what happens when a fall starts
        self.recovery_timeout = RECOVERY_TIMEOUT  # make_skills sets it from --recovery_timeout
        self.limp_since = None  # time the servos went limp for a fall, None = torque on
        self.still_for = 0.0
        self.limp_waiting = False  # limp with no get-up: waiting for A once stood up
        self.bus_failures = 0  # failed servo reads in a row
        self.height_target = None  # stand / crouch: height eases to this at HEIGHT_RATE
        self.eye_lights = None  # EyeLights, made on the first eye request
        self.walk_when_up = False  # asked to walk while crouched: walk once stood up
        self.head_joints = None  # the head's real (yaw, pitch), from the servos
        self.head = HeadControl()  # page pad, nod/shake, face follow
        self.ears = EarMoves()
        self.ears_moving = False
        self.camera = None  # CameraLink when the web page is on
        self.sit_at = None  # time to sit, after a short spell in posture (sit asked while walking)
        self.run_log = None  # RunLog (--log_dir): every step's command, IMU, joints, targets

    def start_run_log(self, folder, meta=None):
        """Record every control step from now on (see run_log.py), and every printed line as an event."""
        meta = dict(meta or {})
        meta.update(home=[float(x) for x in self.init_pos], control_freq=self.control_freq,
                    pid=list(self.pid), cutoff_frequency=getattr(self.action_filter, "cutoff_frequency", None),
                    action_scale=float(self.base_action_scale) if np.ndim(self.base_action_scale) == 0 else None,
                    pitch_bias=getattr(self, "pitch_bias", None),
                    imu_remap=os.environ.get("DUCK_IMU_REMAP"),
                    policies={k: getattr(v, "path", None) or getattr(v, "onnx_model_path", None)
                              for k, v in self.loaded.items()})
        try:
            self.run_log = RunLog(folder, meta)
        except OSError as e:
            print(f"No run log: {e}")
            return
        sys.stdout = _Tee(sys.stdout, self.run_log.event)

    soft_start = SOFT_START_SECONDS  # main() sets it from --soft_start before the duck is made

    def start(self):
        """Turn the servos on gently (RLWalk.__init__ calls this).

        The runtime's own start-up sets the start pose at stiffness 2, waits,
        then jumps every servo to full stiffness at once: all 14 then drive
        flat out together, the biggest current spike of the whole run, and the
        one that resets the Pi. Here each joint's goal slides from where it is
        to the start pose while the stiffness rises with it, so no servo is
        ever far from its goal.
        """
        kps = [self.pid[0]] * 14
        kds = [self.pid[2]] * 14
        kps[5:9] = [8, 8, 8, 8]  # lower head kps, as the runtime does
        hwi = self.hwi
        names = list(hwi.joints.keys())
        ids = list(hwi.joints.values())
        soft = self.soft_start and self.soft_start > 0
        now = None
        if soft:
            for _ in range(3):
                now = hwi.get_present_positions()
                if now is not None and len(now) == len(names):
                    break
                time.sleep(0.05)
            if now is None or len(now) != len(names):
                print("Soft start: couldn't read the servos, using the runtime's start-up")
                soft = False
            else:
                # Goals where the joints are now, before any stiffness is written,
                # so nothing jumps whatever goal the servos were left with.
                now = np.array(now, dtype=float)
                hwi.set_position_all(make_action_dict(now, names))
        hwi.set_kps(kps)  # some runtime versions write these to the servos straight away
        hwi.set_kds(kds)
        if not soft:
            hwi.turn_on()
            time.sleep(2)
            return
        target_kp = np.array(kps, dtype=float)
        start_kp = np.full(len(ids), float(SOFT_START_KP))
        hwi.io.set_kps(ids, [int(k) for k in start_kp])
        goal = np.array([hwi.init_pos[n] for n in names], dtype=float)
        try:
            hwi.io.enable_torque(ids)
        except Exception:  # noqa: BLE001  (an older rustypot may not have it)
            pass
        steps = max(1, int(self.soft_start * SOFT_START_RATE))
        print(f"Soft start: easing to the start pose over {self.soft_start:.1f} s")
        for k in range(1, steps + 1):
            x = k / steps
            a = x * x * (3 - 2 * x)  # smooth in and out
            hwi.set_position_all(make_action_dict(now + a * (goal - now), names))
            kp = start_kp + min(1.0, 2 * x) * (target_kp - start_kp)  # full stiffness by half way
            hwi.io.set_kps(ids, [int(round(v)) for v in kp])
            time.sleep(1 / SOFT_START_RATE)
        print("Soft start: done")
        got = hwi.get_present_positions()
        if got is not None and len(got) == len(names):
            err = np.abs(np.array(got, dtype=float) - goal)
            worst = int(np.argmax(err))
            if err[worst] > SOFT_START_MISS:
                print(f"Soft start: {names[worst]} is {err[worst]:.2f} rad short of the start pose,")
                print("  so the legs are pushing on something and the servos are working hard.")
                print("  Start with the duck held up or standing on its feet, not lying down.")
        time.sleep(0.5)

    def set_look_target(self, yaw, pitch):
        """Where to look, -1..1 each: yaw left (+) / right, pitch up (+) / down.

        The camera code should call this; until then the left stick does.
        """
        self.look = np.clip([yaw, pitch], -1.0, 1.0)

    def load_skill_settings(self):
        """Turn off the skills that were off last time (saved by the web page)."""
        try:
            with open(SKILL_SETTINGS) as f:
                off = json.load(f).get("disabled", [])
        except (OSError, ValueError):
            return
        off = [k for k in off if k in self.loaded and k != "walk"]
        for k in off:
            self.policies.pop(k, None)
        if off:
            print("Turned off (from last time, " + SKILL_SETTINGS + "): " + ", ".join(off))

    def disabled(self):
        return [k for k in self.loaded if k not in self.policies]

    def set_skill_enabled(self, name, on):
        """Turn a loaded skill on or off (web page). Remembered in SKILL_SETTINGS."""
        if name not in self.loaded:
            print(f"{name} isn't loaded: start skills.py with --{name}")
            return False
        if name == "walk":
            print("Walk can't be turned off: the other skills start and end in it")
            return False
        if on == (name in self.policies):
            return False
        if on:
            self.policies[name] = self.loaded[name]
            print(f"Turned on: {name}")
        else:
            self.policies.pop(name)
            print(f"Turned off: {name}")
        try:
            with open(SKILL_SETTINGS, "w") as f:
                json.dump({"disabled": self.disabled()}, f)
        except OSError as e:
            print(f"Couldn't save {SKILL_SETTINGS}: {e}")
        if self.live is not None:
            self.live.disabled = self.disabled()
        if not on and self.skill == name:
            return self.leave_disabled_skill()
        return False

    def leave_disabled_skill(self):
        """The running skill was just turned off: stop it safely. True (it switched)."""
        name = self.skill
        if name in ("getup", "rollover", "safefall", "sit"):
            # Stop moving: go limp and wait to be stood up (A or space), as after a
            # fall with no get-up. From sitting, get up instead if that's on.
            if name == "sit" and "getup" in self.policies:
                self.after_getup = "posture" if "posture" in self.policies else "walk"
                self.switch_skill("getup")
                return True
            print(f"{name} turned off while running: going limp. Stand it up and press A or space")
            self.go_limp()
            self.paused = True
            self.limp_waiting = True
            return True
        self.gesture = None
        self.switch_skill("posture" if "posture" in self.policies else "walk")
        return True

    def switch_skill(self, new=None):
        """Change skill. With no name, RB's cycle: walk <-> posture."""
        if new is None:
            cycle = [k for k in ("walk", "posture", "lookat") if k in self.policies]
            new = cycle[(cycle.index(self.skill) + 1) % len(cycle)] if self.skill in cycle else "walk"
        if new not in self.policies:  # turned off on the web page
            fallback = "posture" if new in STANDING and "posture" in self.policies else "walk"
            print(f"{new} is turned off: {fallback} instead")
            new = fallback
        if self.limp_since is not None:
            self.torque_back_on()
        pad = self.xbox_controller
        if new in ("posture", "lookat") and self.skill == "walk":
            # Posture uses the head-mode stick mapping for the head.
            self.walk_head_mode = pad.head_control_mode
            pad.head_control_mode = True
            self.height = 0.0
        elif new == "walk":
            pad.head_control_mode = self.walk_head_mode
        if new != "posture":
            self.sit_at = None
            self.walk_when_up = False
        self.skill = new
        self.policy = self.policies[new]
        self.action_scale = ACTION_SCALE.get(new, self.base_action_scale)
        if new == "lookat":
            self.action_scale = np.full(self.num_dofs, self.base_action_scale)
            self.action_scale[5:9] = LOOKAT_HEAD_SCALE
        # A fresh action history: each policy only knows its own.
        self.last_action = np.zeros(self.num_dofs)
        self.last_last_action = np.zeros(self.num_dofs)
        self.last_last_last_action = np.zeros(self.num_dofs)
        # Speed limiting starts from where the joints are now, as in training.
        self.policy_targets = None
        if new != "walk":
            pos = self.hwi.get_present_positions(ignore=["left_antenna", "right_antenna"])
            if pos is not None and len(pos) == self.num_dofs:
                self.policy_targets = np.array(pos, dtype=float)
                self.policy_targets[5:9] = self.init_pos[5:9]
        self.fallen_for = 0.0
        self.up_for = 0.0
        self.tipping_for = 0
        self.back_for = 0.0
        self.skill_started = time.time()
        print(f"Skill: {new}")
        time.sleep(SWITCH_PAUSE)

    def check_fall_and_rise(self, gyro, accel, dt):
        """Limp or safe fall and auto get-up: watch the IMU and switch skills. True if switched."""
        norm = np.linalg.norm(accel)
        if norm < 1e-3:
            return False
        upright = accel[2] / norm
        on_back = accel[0] / norm  # +1 when the forward axis points up
        standing = ("walk", "posture", "express", "lookat", "oneleg", "jump")
        if self.limp_since is not None:
            return self.limp_step(gyro, on_back, dt)
        safefall = self.fall == "safefall" and "safefall" in self.policies
        if self.skill in standing and (self.fall == "limp" or safefall):
            tipping = upright < TIP_UPRIGHTNESS and np.linalg.norm(gyro) > TIP_RATE
            self.tipping_for = self.tipping_for + 1 if tipping else 0
            if self.tipping_for >= TIP_STEPS:
                self.after_getup = "walk" if self.skill == "walk" else "posture"
                self.gesture = None
                if self.fall == "limp":
                    self.go_limp()
                else:
                    print("Falling: safe fall")
                    self.switch_skill("safefall")
                return True
        if self.skill == "safefall" and "getup" not in self.policies:
            if time.time() - self.skill_started < SAFEFALL_SECONDS:
                return False
            if upright > TIP_UPRIGHTNESS:
                print("Caught itself")
                self.switch_skill(self.after_getup)
            else:
                print("Safe fall done. Get-up is off: going limp, stand it up and press A or space")
                self.go_limp()
                self.paused = True
                self.limp_waiting = True
            return True
        if "getup" not in self.policies:
            return False
        if self.skill == "safefall":
            if time.time() - self.skill_started < SAFEFALL_SECONDS:
                return False
            if upright > TIP_UPRIGHTNESS:
                print("Caught itself")
                self.switch_skill(self.after_getup)
            elif on_back > ON_BACK and "rollover" in self.policies:
                self.switch_skill("rollover")
            else:
                self.switch_skill("getup")
            return True
        if self.skill in standing:
            self.fallen_for = self.fallen_for + dt if upright < FALL_UPRIGHTNESS else 0.0
            if self.fallen_for >= FALL_SECONDS:
                self.after_getup = "walk" if self.skill == "walk" else "posture"
                self.gesture = None
                if on_back > ON_BACK and "rollover" in self.policies:
                    print("Fall detected: on its back, rolling over")
                    self.switch_skill("rollover")
                else:
                    print("Fall detected")
                    self.switch_skill("getup")
                return True
        elif self.skill in ("rollover", "getup"):
            ran = time.time() - self.skill_started
            if self.skill == "rollover":
                self.up_for = self.up_for + dt if on_back < ROLLED else 0.0
                if self.up_for >= ROLLED_SECONDS:
                    print("Rolled over")
                    self.switch_skill("getup")
                    return True
            else:
                self.up_for = self.up_for + dt if upright > UP_UPRIGHTNESS else 0.0
                if self.up_for >= UP_SECONDS and ran >= GETUP_MIN_SECONDS:
                    print("Back on its feet")
                    self.failed_recoveries = 0
                    self.switch_skill(self.after_getup)
                    return True
                # Get-up can't stand up from its back: roll over first.
                self.back_for = self.back_for + dt if on_back > ON_BACK else 0.0
                if self.back_for >= 1.0 and "rollover" in self.policies:
                    print("On its back: rolling over first")
                    self.switch_skill("rollover")
                    return True
            if ran > self.recovery_timeout:
                self.failed_recoveries += 1
                if self.failed_recoveries >= RECOVERY_TRIES:
                    print(f"{self.skill} failed {RECOVERY_TRIES} times: pausing (A to go on)")
                    self.failed_recoveries = 0
                    self.paused = True
                    self.switch_skill(self.after_getup)
                    return True
                print(f"{self.skill} timed out, trying again")
                nxt = "rollover" if on_back > ON_BACK and "rollover" in self.policies else "getup"
                self.switch_skill(nxt)
                return True
        return False

    def go_limp(self):
        """A fall has started: torque off on every servo until the duck lies still."""
        print("Falling: going limp")
        try:
            self.hwi.turn_off()
        except Exception as e:  # noqa: BLE001
            print(f"Going limp: torque off failed: {e}")
        self.limp_since = time.time()
        self.still_for = 0.0
        self.tipping_for = 0
        self.fallen_for = 0.0

    def limp_step(self, gyro, on_back, dt):
        """While limp: wait until it lies still, then get up. Always True (no policy step)."""
        time.sleep(dt)  # no policy step while limp: keep the loop at the control rate
        lying = time.time() - self.limp_since
        self.still_for = self.still_for + dt if np.linalg.norm(gyro) < LIMP_STILL_RATE else 0.0
        if self.estopped or self.paused:
            return True
        settled = self.still_for >= LIMP_STILL_SECONDS and lying >= LIMP_MIN_SECONDS
        if not (settled or lying >= LIMP_MAX_SECONDS):
            return True
        if "getup" not in self.policies:
            print("Lying still. Get-up is off or not loaded: stand it up and press A or space (it eases to the start pose)")
            self.paused = True
            self.limp_waiting = True
            return True
        self.failed_recoveries = 0
        if on_back > ON_BACK and "rollover" in self.policies:
            print("Lying still: on its back, rolling over")
            self.switch_skill("rollover")  # switch_skill turns the torque back on
        else:
            print("Lying still: getting up")
            self.switch_skill("getup")
        return True

    def torque_back_on(self, ease=False):
        """End a limp fall: torque back on, holding the joints where they are now.

        With ease, the start-up routine instead: low stiffness, move to the start
        pose, full stiffness (about 2 s; for when it has been stood back up).
        """
        self.limp_since = None
        self.limp_waiting = False
        if self.estopped:
            return
        try:
            if ease:
                self.hwi.turn_on()
            else:
                pos = self.hwi.get_present_positions()
                if pos is not None:
                    self.hwi.set_position_all(make_action_dict(pos, list(self.hwi.joints.keys())))
                self.hwi.io.enable_torque(list(self.hwi.joints.values()))
            print("Torque back on")
        except Exception as e:  # noqa: BLE001
            print(f"Torque back on failed: {e}")

    def bus_fault(self):
        """The servo reads keep failing: hold the pose, pause and say which servos don't answer."""
        print(f"SERVO BUS: {self.bus_failures} failed reads in a row. Pausing, holding the pose.")
        self.paused = True
        silent = []
        for name, sid in self.hwi.joints.items():
            ok = 0
            err = ""
            for _ in range(3):
                try:
                    self.hwi.io.read_present_position([sid])
                    ok += 1
                except Exception as e:  # noqa: BLE001
                    err = str(e)
            if ok < 3:
                silent.append(f"{name} (ID {sid}): {3 - ok}/3 failed, {err}")
        if silent:
            print("  Servos with failed replies when asked on their own:")
            for line in silent:
                print("   ", line)
            print("  Check those plugs and the cable runs between them and the servo board.")
        else:
            print("  Every servo answers when asked on its own now. A short supply dip")
            print("  (battery sag under load) fits that better than a loose plug.")
        print("  Press A or space (terminal or web page) to go on.")

    def emergency_stop(self):
        """Torque off on every servo (the duck goes limp) and stay paused until restarted."""
        if not self.estopped:
            self.estopped = True
            self.paused = True
            if self.camera is not None and self.camera.follow:
                self.camera.send("follow", on=False)
            try:
                self.hwi.turn_off()
            except Exception as e:  # noqa: BLE001
                print(f"Emergency stop: torque off failed: {e}")
            print("EMERGENCY STOP: torque off on all servos. Restart skills.py to go again.")
        if self.live is not None:
            self.live.estop_done = True

    def publish(self, obs=None):
        """Hand the live web page what this step did (no extra servo reads)."""
        if self.live is None:
            return
        extra = {"height": self.height, "height_target": self.height_target}
        if self.gesture:
            extra["gesture"] = self.gesture[0]
        if obs is None:
            self.live.publish(self.skill, self.paused, self.skill_started, extra=extra)
            return
        n = len(self.last_commands)
        pos = obs[6 + n: 6 + n + self.num_dofs] + np.asarray(self.init_pos)
        self.live.publish(self.skill, self.paused, self.skill_started, q=pos,
                          target=self.motor_targets, accel=obs[3:6], gyro=obs[0:3],
                          feet=obs[-4:-2], commands=self.last_commands, extra=extra)

    def pose_request(self, what):
        """Stand, crouch or sit from the web page or the terminal. True if it switched."""
        need = "sit" if what == "sit" else "posture"
        if need not in self.policies or "posture" not in self.policies:
            print(f"Can't {what}: start skills.py with --posture ~/policies/posture_m2.onnx"
                  + (" --sit ~/policies/sit_m3.onnx" if what == "sit" else ""))
            return False
        if self.skill in ("getup", "rollover", "safefall"):
            print(f"Can't {what} now: busy with {self.skill}")
            return False
        self.sit_at = None
        self.walk_when_up = False
        if what == "sit":
            if self.skill == "sit":
                print("Already sitting")
                return False
            if self.skill == "posture":
                print("Sit")
                self.switch_skill("sit")
                return True
            # Sit was trained from standing in posture: get there first.
            print("Sit: standing still first")
            self.height_target = 0.0
            self.switch_skill("posture")
            self.sit_at = time.time() + SIT_AFTER_POSTURE
            return True
        self.height_target = 0.0 if what == "stand" else CROUCH_HEIGHT
        print("Stand" if what == "stand" else "Crouch")
        if self.skill == "sit":
            if "getup" not in self.policies:
                print("Getting up from sitting needs --getup ~/policies/getup_m4b.onnx")
                return False
            self.after_getup = "posture"
            self.switch_skill("getup")
            return True
        if self.skill != "posture":
            self.switch_skill("posture")
            return True
        return False

    def ensure_eyes(self):
        """The eye LEDs, taken over from the runtime on first use. None if they can't be driven."""
        if self.eye_lights is None:
            if getattr(self.duck_config, "eyes", False) and getattr(self, "eyes", None) is not None:
                # The runtime's blinking eyes hold the same pins: stop them first.
                try:
                    self.eyes.stop()
                except Exception as e:  # noqa: BLE001
                    print(f"Eyes: couldn't stop the runtime's blinking: {e}")
                self.duck_config.eyes = False
            try:
                from eye_lights import EyeLights

                self.eye_lights = EyeLights()
            except Exception as e:  # noqa: BLE001
                print(f"Eyes: {e}")
                return None
            if self.live is not None:
                self.live.eye_lights = self.eye_lights
        return self.eye_lights

    def eye_request(self, what):
        """Eyes on/off, blinking on/off, brighter, dimmer (web page and terminal)."""
        if self.ensure_eyes() is None:
            return
        el = self.eye_lights
        if what == "eyes":
            el.toggle()
        elif what == "eyes_blink":
            el.toggle_blink()
        else:
            el.step(1 if what == "eyes_up" else -1)
        print(f"Eyes {'on' if el.on else 'off'}" + (f", brightness {el.level}%" if el.on and el.dimmable else "")
              + (", blinking" if el.on and el.blink else ""))

    def ear_request(self, what):
        """Ear movements on/off, or one wiggle."""
        if not self.duck_config.antennas and not SIM:
            try:  # the ears aren't on in duck_config.json: take them now
                from mini_bdx_runtime.antennas import Antennas

                self.antennas = Antennas()
                self.duck_config.antennas = True
            except Exception as e:  # noqa: BLE001
                print(f"Ears: {e}")
                return
        if what == "ears":
            self.ears.toggle()
            print(f"Ears {'on' if self.ears.on else 'off'}")
        else:
            self.ears.wiggle()

    def ear_step(self, left_trigger, right_trigger):
        """The ears' own movements, else the pad's triggers."""
        pos = self.ears.step()
        if self.duck_config.antennas:
            left, right = (right_trigger, left_trigger) if pos is None else pos
            self.antennas.set_position_left(left)
            self.antennas.set_position_right(right)

    def camera_request(self, what):
        """Camera requests from the page. True if it switched skill."""
        cam = self.camera
        if cam is None:
            return False
        if what == "photo":
            eyes = self.ensure_eyes()
            if eyes is not None:
                eyes.flash()
            cam.send("photo")
        elif what in ("record_on", "record_off"):
            cam.send("record", on=what == "record_on")
        elif what == "follow_off":
            cam.send("follow", on=False)
            if self.head.check is not None:
                self.head.aim([0, 0, 0])
        elif what in ("follow_on", "follow_check") and not self.estopped:
            self.head.gesture = None
            if what == "follow_check" or not self.head.checked:
                print("Face follow: checking which way the picture moves when the head turns")
                self.head.check, self.asked, cam.look = DirectionCheck(), None, None
            cam.send("follow", on=True)
            if self.skill == "lookat":  # it aims the head itself
                self.switch_skill("posture")
                return True
        return False

    def walk_request(self):
        """The iPad's drive pad was pressed: get into the walk. True if it switched."""
        if self.skill == "lookat":
            self.switch_skill("walk")
            return True
        if self.skill == "posture":
            if self.height < -WALK_HEIGHT:
                if not self.walk_when_up:
                    print("Walk: standing up first")
                self.height_target = 0.0
                self.walk_when_up = True
                return False
            self.switch_skill("walk")
            return True
        if self.skill != "walk":
            print(f"Can't walk now: busy with {self.skill}")
        return False

    def head_step(self, commands, dt):
        """Add the page's head aim (or the face being followed) to the 4 head commands."""
        if self.live is not None:
            aim = self.live.take_head()
            if aim is not None:
                self.head.aim(aim)
                if self.camera is not None and self.camera.follow:
                    self.camera.send("follow", on=False)
                    self.camera.follow = False
        if self.camera is not None and self.camera.follow:
            if self.head.check is not None:
                self.follow_check()
            else:
                self.head.view = self.camera.view or self.head.view
                self.head.follow(self.camera.face, self.camera.face_n, self.camera.taken)
        elif self.head.check is not None and self.head.check.t > 10:  # switched off, or no camera
            self.head.check = None
            self.head.target = np.zeros(3)
        else:
            self.head.following = False
        head = self.head.step(dt, self.head_joints)
        if self.skill in ("walk", "posture", "oneleg"):
            commands[3:7] = np.clip(commands[3:7] + head, HEAD_LOW, HEAD_HIGH)
        if SIM and self.camera is not None and self.camera.running():
            self.sim_head = getattr(self, "sim_head", 0) + 1
            if self.sim_head % 5 == 0:  # the pretend camera looks where the head points
                self.camera.send("head", v=[float(head[2]), float(head[1])])

    def follow_check(self):
        """Pass DirectionCheck's questions to the camera and its answers back."""
        check, cam = self.head.check, self.camera
        if cam.look is not None:
            check.answer(*cam.look)
            cam.look = self.asked = None
        if check.done:
            self.head.check = None
            self.head.target = np.zeros(3)
            if check.shift is None:
                print("Face follow: couldn't tell which way the picture moves. Using the usual directions;")
                print("  point the duck at something with detail in it, keep still, and tap Recheck.")
                return
            self.head.ways, self.head.checked = directions(check.shift), True
            (xy, xp), (yy, yp) = check.shift
            usual = np.array_equal(self.head.ways, np.eye(2))
            print(f"Face follow: {'directions as expected' if usual else 'directions differ from the model, corrected'}"
                  f" (yaw {xy:+.2f} {yy:+.2f}, pitch {xp:+.2f} {yp:+.2f} per rad)")
            if not SIM:
                try:
                    self.head.save(cam.rotate)
                except OSError as e:
                    print(f"Face follow: couldn't save that: {e}")
        elif check.ask is not None and check.ask != self.asked:
            self.asked = check.ask
            cam.send("look", id=check.ask)

    def handle_request(self):
        """Keyboard and web page actions (no Xbox button for these). True if it switched."""
        take = getattr(self.xbox_controller, "take_request", None)
        req = take() if take else None
        if req is None and self.live is not None:
            req = self.live.take_request()
            if req == "pause" and self.estopped:
                print("Emergency stop is on: restart skills.py to go again")
                return False
            if req == "pause":  # the page's button toggles
                self.paused = not self.paused
                print("PAUSE (web page)" if self.paused else "UNPAUSE (web page)")
                return False
            if req == "switch" and self.limp_since is None:
                if "posture" in self.policies and self.skill in ("walk", "posture", "lookat"):
                    self.switch_skill()
                    return True
                print(f"Can't switch walk/posture from {self.skill}" if "posture" in self.policies
                      else "No posture policy: start with --posture")
                return False
        if req in ("sim_front", "sim_back", "sim_up") and hasattr(self, "sim_tilt"):
            self.sim_tilt = {"sim_front": "front", "sim_back": "back", "sim_up": "upright"}[req]
            print(f"(sim) duck is now {'lying on its ' + self.sim_tilt if req != 'sim_up' else 'stood up'}")
            return False
        if isinstance(req, tuple) and req[0] in ("enable", "disable"):
            return self.set_skill_enabled(req[1], req[0] == "enable")
        if req in ("eyes", "eyes_up", "eyes_down", "eyes_blink"):
            self.eye_request(req)
            return False
        if req in ("ears", "ears_wiggle"):
            self.ear_request(req)
            return False
        if req in ("nod", "shake"):
            self.head.play(req)
            return False
        if req in ("photo", "record_on", "record_off", "follow_on", "follow_off", "follow_check"):
            return self.camera_request(req)
        if self.limp_since is not None and req in ("stand", "crouch", "sit", "switch", "walk"):
            if self.limp_waiting:
                print(f"Can't {req} while limp: stand it up and press A or space first")
            else:
                print(f"Can't {req} while limp after a fall: it gets up by itself once still (g gets up now)")
            return False
        if req in ("stand", "crouch", "sit"):
            return self.pose_request(req)
        if req == "walk":
            return self.walk_request()
        if req == "pause":
            self.paused = True
            print("PAUSE")
        elif req == "getup":
            if "getup" not in self.policies:
                print("No get-up policy: start with --getup (and --rollover for its back)")
                return False
            if self.skill in ("walk", "posture", "express", "lookat", "oneleg", "jump", "sit"):
                self.after_getup = "posture" if "posture" in self.policies else "walk"
            self.gesture = None
            self.failed_recoveries = 0
            if self.paused:
                self.paused = False
                print("UNPAUSE")
            print("Get up (rolls over first if it is on its back)")
            self.switch_skill("getup")
            return True
        return False

    def run(self):
        i = 0
        dt = 1 / self.control_freq
        try:
            print("Starting. RB: walk / posture. LB in posture: sit; LB again: get up.")
            remap = os.environ.get("DUCK_IMU_REMAP")
            if "getup" in self.policies and remap is None and not SIM:
                print("WARNING: DUCK_IMU_REMAP is not set, so the IMU uses its default axes.")
                print(f"  On this duck that swaps front/back and left/right. Run: export DUCK_IMU_REMAP=\"{EXPECTED_IMU_REMAP}\"")
            start_t = time.time()
            while True:
                t = time.time()
                if self.live is not None and self.live.estop_requested and not self.estopped:
                    self.emergency_stop()
                self.last_commands, self.buttons, left_trigger, right_trigger = (
                    self.xbox_controller.get_last_command()
                )
                b = self.buttons
                if self.handle_request():
                    continue
                if self.limp_since is not None:
                    # Limp after a fall: only A / space, the e-stop and get-up (g) act.
                    if b.A.triggered:
                        self.paused = not self.paused
                        print("PAUSE" if self.paused else "UNPAUSE")
                    if self.estopped:
                        self.paused = True
                    if self.paused:
                        self.publish()
                        time.sleep(0.1)
                        continue
                    if self.limp_waiting:
                        # Unpaused after a limp fall with no get-up: it has been stood up.
                        self.torque_back_on(ease=True)
                        self.switch_skill(self.after_getup)
                        continue
                    obs = self.get_obs()
                    if obs is None:
                        time.sleep(dt)
                    else:
                        self.check_fall_and_rise(obs[0:3], obs[3:6], dt)
                    continue

                if b.RB.triggered and "posture" in self.policies and self.skill in ("walk", "posture", "lookat"):
                    self.switch_skill()
                    continue
                if b.LB.triggered:
                    if self.skill == "posture" and "sit" in self.policies:
                        self.switch_skill("sit")
                        continue
                    if self.skill == "sit" and "getup" in self.policies:
                        self.after_getup = "posture" if "posture" in self.policies else "walk"
                        self.switch_skill("getup")
                        continue

                if self.skill == "walk":
                    if b.dpad_up.triggered:
                        self.phase_frequency_factor_offset += 0.05
                    if b.dpad_down.triggered:
                        self.phase_frequency_factor_offset -= 0.05
                    self.phase_frequency_factor = 1.3 if b.LB.is_pressed else 1.0
                elif self.skill == "posture":
                    if b.dpad_up.is_pressed or b.dpad_down.is_pressed:
                        self.height_target = None  # the d-pad takes over
                    if b.dpad_up.is_pressed:
                        self.height = min(1.0, self.height + HEIGHT_RATE * dt)
                    if b.dpad_down.is_pressed:
                        self.height = max(-1.0, self.height - HEIGHT_RATE * dt)
                    if self.height_target is not None:
                        step = HEIGHT_RATE * dt
                        self.height += float(np.clip(self.height_target - self.height, -step, step))
                    if self.sit_at is not None and time.time() >= self.sit_at:
                        self.sit_at = None
                        print("Sit")
                        self.switch_skill("sit")
                        continue
                    if self.walk_when_up and self.height > -WALK_HEIGHT:
                        self.switch_skill("walk")
                        continue

                gestures = self.skill == "posture" and "express" in self.policies
                if gestures and (b.Y.triggered or b.B.triggered or b.X.triggered):
                    name = "nod" if b.Y.triggered else "dance" if b.B.triggered else "look_around"
                    self.gesture = (name, time.time())
                    print(f"Gesture: {name}")
                    self.switch_skill("express")
                    continue
                if self.skill == "express" and self.gesture is None:
                    self.switch_skill("posture")
                    continue

                # One trigger pulled fully: one leg (left trigger lifts the left
                # foot). Both: jump. (The d-pad's left/right trims the IMU pitch.)
                lt_on, rt_on = left_trigger > 0.9, right_trigger > 0.9
                both = lt_on and rt_on
                if (self.skill == "posture" and "oneleg" in self.policies and (lt_on != rt_on)
                        and min(left_trigger, right_trigger) < 0.2):
                    self.side = 1.0 if lt_on else -1.0
                    print("One leg:", "left foot up" if lt_on else "right foot up")
                    self.switch_skill("oneleg")
                    continue
                if self.skill == "oneleg" and not both and not (lt_on or rt_on):
                    self.switch_skill("posture")
                    continue
                if (self.skill in ("posture", "oneleg") and "jump" in self.policies and both):
                    self.switch_skill("jump")
                    self.jump_started = time.time()
                    continue
                if self.skill == "jump" and time.time() - self.jump_started > JUMP_SECONDS + JUMP_SETTLE:
                    self.switch_skill("posture")
                    continue
                if b.X.triggered and self.duck_config.projector and not gestures:
                    self.projector.switch()
                if b.B.triggered and self.duck_config.speaker and not gestures:
                    self.sounds.play_random_sound()
                self.ear_step(left_trigger, right_trigger)
                if b.A.triggered:
                    self.paused = not self.paused
                    print("PAUSE" if self.paused else "UNPAUSE")

                if self.estopped:
                    self.paused = True  # nothing un-pauses after an emergency stop
                if self.paused:
                    self.publish()
                    time.sleep(0.1)
                    continue

                commands = np.array(self.last_commands, dtype=float)
                web = self.live.drive() if self.live is not None else None
                if web is not None or self.web_driving:
                    if web is None and hasattr(self.xbox_controller, "walk"):
                        self.xbox_controller.walk[:] = 0  # terminal keys: don't walk off on old speeds
                    self.web_driving = web is not None
                if web is not None and self.skill == "walk":
                    commands[0:3] = web
                self.head_step(commands, dt)
                if self.skill == "posture":
                    commands[0:3] = [self.height, 0.0, 0.0]
                elif self.skill in ("sit", "getup", "rollover", "safefall"):
                    commands[:] = 0.0
                elif self.skill == "oneleg":
                    commands[0:3] = [0.0, self.side, 0.0]
                elif self.skill == "jump":
                    hop = time.time() - self.jump_started < JUMP_SECONDS
                    commands[:] = [0.0, 1.0 if hop else 0.0, 0, 0, 0, 0, 0]
                elif self.skill == "express":
                    name, started = self.gesture
                    cmd = gesture_command(name, time.time() - started, self.height)
                    if cmd is None:
                        self.gesture = None  # finished: back to posture next step
                        cmd = np.array([self.height, 0, 0, 0, 0, 0, 0.0])
                    commands[:] = cmd
                elif self.skill == "lookat":
                    # The left stick in head mode moves head pitch (slot 4) and
                    # yaw (slot 5): use it to steer the look target instead.
                    stick = np.array([commands[5], commands[4]])
                    if np.any(np.abs(stick) > 0.05):
                        self.set_look_target(stick[0] / 1.5, stick[1] / 0.78)
                    commands[:] = [self.height, self.look[0], self.look[1], 0, 0, 0, 0]
                self.last_commands = commands

                if self.skill != "walk":
                    self.imitation_phase = np.array([1.0, 0.0])
                obs = self.get_obs()
                if obs is None:
                    self.bus_failures += 1
                    if self.bus_failures >= BUS_FAIL_STEPS:
                        self.bus_fault()
                        self.bus_failures = 0
                    continue
                self.bus_failures = 0
                n = 6 + len(commands)
                neck, pitch, yaw = obs[n + 5: n + 8]  # where the servos really are, from the start pose
                self.head_joints = (yaw, neck + pitch)
                if self.check_fall_and_rise(obs[0:3], obs[3:6], dt):
                    continue
                if self.skill == "walk":  # same order as v2_rl_walk_mujoco.py
                    self.imitation_i += (
                        self.phase_frequency_factor + self.phase_frequency_factor_offset
                    )
                    self.imitation_i %= self.PRM.nb_steps_in_period
                    a = self.imitation_i / self.PRM.nb_steps_in_period * 2 * np.pi
                    self.imitation_phase = np.array([np.cos(a), np.sin(a)])
                if self.save_obs:
                    self.saved_obs.append(obs)

                action = self.policy.infer(obs)
                self.last_last_last_action = self.last_last_action.copy()
                self.last_last_action = self.last_action.copy()
                self.last_action = action.copy()

                self.motor_targets = self.init_pos + action * self.action_scale
                want = self.motor_targets.copy()
                if self.policy_targets is not None:
                    step = MAX_MOTOR_VELOCITY * dt
                    self.motor_targets = np.clip(
                        self.motor_targets, self.policy_targets - step, self.policy_targets + step
                    )
                    self.policy_targets = self.motor_targets.copy()
                if self.action_filter is not None:
                    self.action_filter.push(self.motor_targets)
                    filtered = self.action_filter.get_filtered_action()
                    if time.time() - start_t > 1:
                        self.motor_targets = filtered
                self.prev_motor_targets = self.motor_targets.copy()
                self.motor_targets[5:9] = commands[3:] + self.motor_targets[5:9]

                self.hwi.set_position_all(
                    make_action_dict(self.motor_targets, list(self.hwi.joints.keys()))
                )
                self.publish(obs)
                if self.run_log is not None:
                    age = getattr(self.imu, "sample_age", None)
                    self.run_log.step(
                        step_s=time.time() - t, skill=self.skill, kp=self.pid[0], commands=commands,
                        obs=obs, action=action, want=want, sent=self.motor_targets,
                        imu_age=age() if age else float("nan"),
                    )
                i += 1
                if i % 50 == 0 and self.skill == "posture":
                    print(f"height {self.height:+.2f}", end="\r")

                took = time.time() - t
                if took > dt:
                    print("Policy control budget exceeded by", round(took - dt, 3))
                time.sleep(max(0, dt - took))
        except KeyboardInterrupt:
            if self.camera is not None:
                self.camera.close()
            if self.duck_config.antennas:
                self.antennas.stop()
            if self.duck_config.eyes:
                self.eyes.stop()
            if self.eye_lights is not None:
                self.eye_lights.close()
            if self.duck_config.projector:
                self.projector.stop()
            self.feet_contacts.stop()
        if self.save_obs:
            import pickle

            pickle.dump(self.saved_obs, open("robot_saved_obs.pkl", "wb"))
        print("TURNING OFF")
        if self.run_log is not None:
            self.run_log.close()


def is_gentle_getup(path):
    """True for a getup_gentle_*.onnx (duckmac --env getup_gentle): it gets off its back itself."""
    return bool(path) and os.path.basename(str(path)).startswith("getup_gentle")


def make_skills(a):
    """The Skills app from the parsed arguments (this talks to the servos)."""
    duck = Skills(
        a.walk,
        a.posture,
        a.sit,
        a.getup,
        a.rollover,
        a.safefall,
        a.express,
        a.lookat,
        a.oneleg,
        a.jump,
        fall=a.fall,
        duck_config_path=a.duck_config_path,
        action_scale=a.action_scale,
        pid=[a.p, a.i, a.d],
        control_freq=a.control_freq,
        pitch_bias=a.pitch_bias,
        save_obs=a.save_obs,
        cutoff_frequency=a.cutoff_frequency,
    )
    duck.recovery_timeout = a.recovery_timeout
    return duck


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--walk", required=not SIM, help="walk ONNX")
    p.add_argument("--sim", action="store_true",
                   help="no duck: pretend servos, IMU and policies (every skill), to work on the web page "
                        "on any computer. Only needs numpy")
    p.add_argument("--posture", default=None, help="posture ONNX (crouch / stand tall)")
    p.add_argument("--sit", default=None, help="sit ONNX")
    p.add_argument("--getup", default=None, help="get-up ONNX (also turns on auto get-up)")
    p.add_argument("--rollover", default=None, help="roll-over ONNX (used when it lands on its back)")
    p.add_argument("--recovery_timeout", type=float, default=None,
                   help=f"seconds a get-up or roll-over may take before it counts as failed (default "
                        f"{RECOVERY_TIMEOUT:g}; {GENTLE_RECOVERY_TIMEOUT:g} with a getup_gentle_*.onnx)")
    p.add_argument("--walk_ref", default=None,
                   help="reference file the walk was trained with (bigstep: polynomial_coefficients_bigstep.pkl)")
    p.add_argument("--safefall", default=None, help="safe-fall ONNX (runs when a fall starts with --fall safefall)")
    p.add_argument("--fall", choices=("limp", "safefall", "none"), default="limp",
                   help="when a fall starts: limp = torque off until it lies still, then get up "
                        "(default); safefall = run the --safefall policy; none = keep the current policy")
    p.add_argument("--express", default=None, help="expressive gestures ONNX (Y/B/X in posture)")
    p.add_argument("--lookat", default=None, help="look-at ONNX (RB cycles to it after posture)")
    p.add_argument("--oneleg", default=None, help="one-leg ONNX (d-pad left/right in posture)")
    p.add_argument("--jump", default=None, help="jump ONNX (both triggers in posture)")
    p.add_argument("--duck_config_path", default=f"{HOME_DIR}/duck_config.json")
    p.add_argument("-a", "--action_scale", type=float, default=0.25)
    p.add_argument("-p", type=int, default=30)
    p.add_argument("-i", type=int, default=0)
    p.add_argument("-d", type=int, default=0)
    p.add_argument("-c", "--control_freq", type=int, default=50)
    p.add_argument("--pitch_bias", type=float, default=0, help="deg")
    p.add_argument("--cutoff_frequency", type=float, default=None)
    p.add_argument("--save_obs", action="store_true")
    p.add_argument("--web", type=int, default=8001,
                   help="port of the live web page (current skill + 3D duck); 0 turns it off")
    p.add_argument("--camera_port", type=int, default=8002, help="port of the camera feed for the iPad page")
    p.add_argument("--camera_rotate", type=int, default=90, choices=(0, 90, 180, 270),
                   help="turn the camera picture clockwise, degrees")
    p.add_argument("--keyboard", action="store_true",
                   help="drive from this terminal even if an Xbox pad is connected")
    p.add_argument("--log_dir", default="~/duck_logs",
                   help="folder for the run log: every control step's command, IMU, joint angles and "
                        "targets (runtime/diagnose/run_report.py reads it); 'none' turns it off")
    p.add_argument("--soft_start", type=float, default=SOFT_START_SECONDS,
                   help="s to ease into the start pose and full stiffness (0 = the runtime's sudden start-up)")
    a = p.parse_args()
    Skills.soft_start = a.soft_start
    if is_gentle_getup(a.getup):
        # Trained from every start, its back too: handing over to roll-over would only interrupt it.
        if a.rollover:
            print(f"Gentle get-up loaded: it gets off its back itself, so roll-over is not used ({os.path.basename(a.rollover)})")
            a.rollover = None
        if a.recovery_timeout is None:
            a.recovery_timeout = GENTLE_RECOVERY_TIMEOUT
    if a.recovery_timeout is None:
        a.recovery_timeout = RECOVERY_TIMEOUT
    if a.sim:
        # Every skill, with made-up motions unless a file is given (its name picks the motion).
        for k in ("walk", "posture", "sit", "getup", "rollover", "safefall", "express", "lookat", "oneleg", "jump"):
            if not getattr(a, k) and not (k == "rollover" and is_gentle_getup(a.getup)):
                setattr(a, k, f"sim:{k}")
        a.cutoff_frequency = None
    if a.fall == "safefall" and not a.safefall:
        p.error("--fall safefall needs --safefall <onnx>")
    if a.safefall and a.fall != "safefall":
        print(f"Note: --safefall is loaded but --fall is {a.fall}; add --fall safefall to use it")
    if a.sim:
        if sys.stdin.isatty():  # terminal keys work too; with no terminal, only the page
            v2_rl_walk_mujoco.XBoxController = KeyboardController
    elif a.keyboard or not have_joystick():
        if not a.keyboard:
            print("No Xbox pad found: using keyboard control in this terminal")
        # RLWalk makes its controller from this name when it starts.
        v2_rl_walk_mujoco.XBoxController = KeyboardController
    try:
        duck = make_skills(a)
    except OSError as e:  # rustypot: "Parsing error", timeouts, ... before the first step
        print(f"\nThe servos didn't answer while starting up: {e}")
        import bus_check

        bus_check.check()
        print("Then run skills.py again.")
        sys.exit(1)
    duck.load_skill_settings()
    if a.log_dir and a.log_dir.lower() != "none":
        duck.start_run_log(a.log_dir, meta={"sim": a.sim, "argv": sys.argv[1:]})
    if a.web:
        names = [n for n in duck.hwi.joints if "antenna" not in n]
        duck.live = LiveView(names, list(duck.loaded), a.web)
        duck.live.capture_stdout()
        # If the control loop doesn't take the page's emergency stop within
        # ESTOP_BACKUP s (stuck on the bus, say), the web thread cuts torque itself.
        duck.live.on_estop = duck.emergency_stop
        duck.live.disabled = duck.disabled()
        duck.live.sim = a.sim
        duck.camera = duck.live.camera = CameraLink(a.sim, a.camera_port, a.camera_rotate)
        duck.live.ears, duck.live.head = duck.ears, duck.head
        if not a.sim:
            duck.head.load(a.camera_rotate)
        duck.live.start()
    if a.sim:
        print("Simulated duck: nothing here moves a real servo. Page: "
              f"http://localhost:{a.web}" if a.web else "Simulated duck (--web 0: no page)")
    if a.walk_ref:
        # The gait phase period comes from the reference file the walk imitated.
        from mini_bdx_runtime.poly_reference_motion import PolyReferenceMotion

        duck.PRM = PolyReferenceMotion(os.path.expanduser(a.walk_ref))
        print("Walk reference:", a.walk_ref, "steps per gait cycle:", duck.PRM.nb_steps_in_period)
    if isinstance(duck.xbox_controller, KeyboardController):
        duck.xbox_controller.imu = duck.imu  # , and . trim the pitch bias
    duck.run()


if __name__ == "__main__":
    main()
