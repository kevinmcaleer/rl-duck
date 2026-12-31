"""A closer model of the duck's Feetech STS3215 bus servos, and of the battery they share.

The Playground model gives every servo a fixed spring (kp 17.1 Nm/rad), a
fixed torque limit (3.23 Nm) and a small constant friction. That is the
Rhoban BAM "M1" fit of an STS3215 at exactly 7.4 V. Three things a real duck
does are missing from it, and policies trained without them ask for more than
the real servos can give:

1. Supply voltage. The servo's firmware turns position error into a PWM duty
   cycle, so both its stiffness and its top torque scale with the supply:
   about 4.2 Nm stall on a full 2S pack (8.4 V), 3.2 Nm on a flat one (6.4 V).
2. One battery for 14 servos. A stalled servo draws about 3 A. The pack sags
   by (its resistance x the total current), so when several servos push hard
   at once (a get-up) they all lose torque together, and if the supply drops
   far enough the Pi reboots. Here that is a "brownout" and ends the episode.
3. Gear friction that grows with load (BAM "M3"): a servo carrying 2 Nm has
   about 0.5 Nm of friction, not the 0.07 Nm of the Playground model, so a
   loaded joint ignores small corrections.

How it is done: the MuJoCo position actuators stay, so the physics is as
fast as before, and their numbers become per-duck values that follow the
state. With supply voltage V and the servo constants below:

    duty    = clip(error_gain * firmware_kp * (target - angle), +-max_pwm)
    torque  = kt/R * (duty * V)  -  kt^2/R * speed       (DC motor + back-EMF)

    actuator kp         = error_gain * firmware_kp * V * kt / R
    actuator forcerange = max_pwm * V * kt / R
    joint damping       = friction_viscous + kt^2 / R
    joint frictionloss  = friction_base + load_friction * |load - motor torque|

    motor current   = (duty * V - kt * speed) / R
    battery current = idle + max(0, sum(duty * motor current))
    V               = battery volts - battery ohms * battery current

V and the friction are refreshed `updates_per_step` times per control step
from the forces MuJoCo reports. The constants are BAM's fit of the 7.4 V
STS3215 (github.com/Rhoban/bam, params/feetech_sts3215_7_4V/m3.json), and
`python -m duckmac.servofit` replaces them with a fit of recordings from your
own duck (runtime/diagnose/servo_record.py).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np


@dataclass
class ServoParams:
    """One STS3215. Defaults: Rhoban BAM, feetech_sts3215_7_4V, model M3."""

    kt: float = 1.2650  # Nm/A at the output shaft (= V per rad/s)
    R: float = 2.4529  # ohm, motor winding
    error_gain: float = 0.166  # duty per (firmware P x rad of error), measured by BAM
    error_gain_ratio: float = 1.1787  # fitted correction of error_gain
    max_pwm: float = 0.97  # the most duty the firmware gives
    armature: float = 0.0235  # kg m^2, rotor inertia seen through the 1:345 gears
    friction_base: float = 0.0556  # Nm, always there
    load_friction: float = 0.2116  # Nm of friction per Nm through the gears
    friction_viscous: float = 0.0315  # Nm per rad/s
    battery_ohms: float = 0.0  # fitted pack + wiring resistance (0 = not measured)

    @classmethod
    def load(cls, path: str | Path | None) -> "ServoParams":
        """From a servofit JSON (or BAM's own m1/m3 files); no path gives the defaults."""
        if not path:
            return cls()
        data = json.loads(Path(path).expanduser().read_text())
        data = data.get("servo", data)
        if "load_friction_base" in data:  # BAM's name
            data["load_friction"] = data["load_friction_base"]
        elif "load_friction" not in data and "friction_base" in data:
            data["load_friction"] = 0.0  # a BAM m1/m2 file: no load friction
        names = {f.name for f in fields(cls)}
        return cls(**{k: float(v) for k, v in data.items() if k in names})

    def save(self, path: str | Path, **extra) -> None:
        Path(path).expanduser().write_text(json.dumps({"servo": asdict(self), **extra}, indent=2))

    # What one servo can do at supply voltage v
    def stall_torque(self, v: float) -> float:
        return self.max_pwm * v * self.kt / self.R

    def stiffness(self, v: float, firmware_kp: float = 32.0) -> float:
        return self.error_gain * self.error_gain_ratio * firmware_kp * v * self.kt / self.R

    def damping(self) -> float:
        return self.friction_viscous + self.kt**2 / self.R

    def no_load_speed(self, v: float) -> float:
        return max(0.0, self.stall_torque(v) - self.friction_base) / self.damping()

    def stall_amps(self, v: float) -> float:
        return self.max_pwm * v / self.R


class ServoModel:
    """Per-duck servo and battery state on top of a mujoco.batch.Batch.

    update() is called after every few physics substeps: it reads the forces of
    the last substep and sets voltage, actuator gains and joint friction for
    the next ones.
    """

    def __init__(self, batch, model, act_dofs: np.ndarray, cfg, rng: np.random.Generator) -> None:
        self.cfg = cfg
        self.rng = rng
        self.p = ServoParams.load(cfg.get("params", ""))
        self.dofs = np.asarray(act_dofs)
        self.n, self.nu = batch.nsim, model.nu
        n, nu = self.n, self.nu
        self._gain = batch.expand("actuator_gainprm")
        self._bias = batch.expand("actuator_biasprm")
        self._frange = batch.expand("actuator_forcerange")
        self._fl = batch.expand("dof_frictionloss")
        self._damp = batch.expand("dof_damping")
        self._arm = batch.expand("dof_armature")
        self._act_force = batch.bind("actuator_force")
        self._qvel = batch.bind("qvel")
        self._qfrc_constraint = batch.bind("qfrc_constraint")
        self._qfrc_bias = batch.bind("qfrc_bias")
        self.updates_per_step = max(1, int(cfg.get("updates_per_step", 2)))

        p = self.p
        # per duck, per servo
        self.kt = np.full((n, nu), p.kt)
        self.R = np.full((n, nu), p.R)
        self.gain_per_volt = np.zeros((n, nu))  # actuator kp / V
        self.stall_per_volt = np.zeros((n, nu))  # forcerange / V
        self.friction_base = np.full((n, nu), p.friction_base)
        self.load_friction = np.full((n, nu), p.load_friction)
        self.viscous = np.full((n, nu), p.friction_viscous)
        self.armature = np.full((n, nu), p.armature)
        self.friction = np.full((n, nu), p.friction_base)  # frictionloss now
        self.duty = np.zeros((n, nu))
        self.amps = np.zeros((n, nu))  # motor current
        self.motor_torque = np.zeros((n, nu))
        # per duck
        self.battery_volts = np.full(n, 7.4)  # open-circuit
        self.battery_ohms = np.full(n, 0.1)
        self.volts = np.full(n, 7.4)  # what the servos (and the Pi's regulator) see
        self.battery_amps = np.zeros(n)
        self.low_steps = np.zeros(n, np.int64)
        self.min_volts = np.full(n, 7.4)  # lowest since reset

    # ------------------------------------------------------------- per episode
    def randomize(self, ids: np.ndarray, kp_scale, friction_scale, armature_scale, enable: bool) -> None:
        """New servo constants and battery for ducks ids (scales: (k, nu) arrays or 1.0)."""
        c, p, rng, k = self.cfg, self.p, self.rng, len(ids)

        def draw(key, shape):
            lo, hi = c[key]
            return rng.uniform(lo, hi, shape) if enable else np.full(shape, (lo + hi) / 2)

        kt = p.kt * draw("kt_scale", (k, self.nu))
        R = p.R * draw("R_scale", (k, self.nu))
        self.kt[ids], self.R[ids] = kt, R
        self.gain_per_volt[ids] = (
            p.error_gain * p.error_gain_ratio * c.firmware_kp * kp_scale * kt / R
        )
        self.stall_per_volt[ids] = p.max_pwm * kt / R
        self.friction_base[ids] = p.friction_base * friction_scale
        self.load_friction[ids] = p.load_friction * draw("load_friction_scale", (k, self.nu))
        self.viscous[ids] = p.friction_viscous
        self.armature[ids] = p.armature * armature_scale
        self.apply_constants(ids)
        self.battery_volts[ids] = draw("battery_volts", k)
        if p.battery_ohms > 0 and c.get("battery_ohms_from_fit", True):
            # measured on this duck by servofit: stay around it
            lo, hi = 0.7 * p.battery_ohms, 1.4 * p.battery_ohms
            self.battery_ohms[ids] = rng.uniform(lo, hi, k) if enable else p.battery_ohms
        else:
            self.battery_ohms[ids] = draw("battery_ohms", k)

    def set_servo(self, ids: np.ndarray, p: ServoParams, firmware_kp: float) -> None:
        """Give ducks ids exactly the servo p (no randomization): for fitting and tests."""
        self.kt[ids], self.R[ids] = p.kt, p.R
        self.gain_per_volt[ids] = p.error_gain * p.error_gain_ratio * firmware_kp * p.kt / p.R
        self.stall_per_volt[ids] = p.max_pwm * p.kt / p.R
        self.friction_base[ids] = p.friction_base
        self.load_friction[ids] = p.load_friction
        self.viscous[ids] = p.friction_viscous
        self.armature[ids] = p.armature
        self.apply_constants(ids)

    def apply_constants(self, ids: np.ndarray) -> None:
        """Write damping and armature; the caller runs batch.set_const(ids) after."""
        ix = np.ix_(ids, self.dofs)
        self._damp[ix] = self.viscous[ids] + self.kt[ids] ** 2 / self.R[ids]
        self._arm[ix] = self.armature[ids]

    def reset(self, ids: np.ndarray) -> None:
        self.volts[ids] = self.battery_volts[ids] - self.battery_ohms[ids] * self.cfg.idle_amps
        self.min_volts[ids] = self.volts[ids]
        self.battery_amps[ids] = self.cfg.idle_amps
        self.low_steps[ids] = 0
        self.friction[ids] = self.friction_base[ids]
        self.duty[ids] = 0.0
        self.amps[ids] = 0.0
        self.motor_torque[ids] = 0.0
        self._write(ids)

    def _write(self, ids=slice(None)) -> None:
        v = self.volts[ids][:, None]
        kp = self.gain_per_volt[ids] * v
        self._gain[ids, :, 0] = kp
        self._bias[ids, :, 1] = -kp
        stall = self.stall_per_volt[ids] * v
        self._frange[ids, :, 0] = -stall
        self._frange[ids, :, 1] = stall
        if isinstance(ids, slice):
            self._fl[:, self.dofs] = self.friction
        else:
            self._fl[np.ix_(ids, self.dofs)] = self.friction[ids]

    # --------------------------------------------------------------- per update
    def update(self, dt: float) -> None:
        c = self.cfg
        v = self.volts[:, None]
        speed = self._qvel[:, self.dofs]
        stall_force = self._act_force  # kt/R * duty * V, as MuJoCo clipped it
        self.duty = stall_force / np.maximum(self.kt / self.R * v, 1e-6)
        self.amps = (self.duty * v - self.kt * speed) / self.R
        self.motor_torque = self.kt * self.amps

        # Battery: the H-bridge only draws from the pack during the PWM on-time,
        # so a servo takes duty x motor current (negative when it brakes).
        draw = np.maximum((self.duty * self.amps).sum(1), 0.0) + c.idle_amps
        self.battery_amps = draw
        target = np.maximum(self.battery_volts - self.battery_ohms * draw, c.min_volts)
        a = min(1.0, dt / max(c.volt_lag, 1e-6))
        self.volts = self.volts + a * (target - self.volts)
        self.min_volts = np.minimum(self.min_volts, self.volts)

        # Gear friction grows with the torque through the gears. MuJoCo's
        # constraint force on the joint holds the load (contacts, joint limits)
        # and the friction itself: take our own friction back out while moving.
        through = self._qfrc_constraint[:, self.dofs] - self._qfrc_bias[:, self.dofs]
        load = through + np.tanh(speed / 0.05) * self.friction
        # (capped: a joint driven into its end stop sees huge constraint forces)
        gear = np.minimum(np.abs(load - self.motor_torque), c.max_gear_torque)
        self.friction = self.friction_base + self.load_friction * gear
        self._write()

    def brownout(self, dt: float) -> np.ndarray:
        """(n,) True for ducks whose supply stayed under brownout_volts for brownout_seconds.

        Call once per control step.
        """
        c = self.cfg
        if c.brownout_volts <= 0:
            return np.zeros(self.n, bool)
        low = self.volts < c.brownout_volts
        self.low_steps = np.where(low, self.low_steps + 1, 0)
        return self.low_steps * dt >= c.brownout_seconds


def default_servo_config() -> dict:
    return dict(
        model="playground",  # "real": this file's model. "playground": the upstream fixed servo
        params="",  # a servofit JSON for your own duck; empty = BAM's STS3215 7.4 V fit
        firmware_kp=32.0,  # the runtime's -p
        updates_per_step=2,  # voltage/friction refreshes per 20 ms control step
        # randomized per episode (the middle of each range without randomization)
        battery_volts=[6.8, 8.3],  # resting pack voltage: 2S from nearly flat to full
        battery_ohms=[0.05, 0.30],  # cells + BMS + wiring; weak cells are at the top end
        battery_ohms_from_fit=True,  # a servofit file with a measured value replaces the range
        kt_scale=[0.95, 1.05],
        R_scale=[0.9, 1.1],
        load_friction_scale=[0.7, 1.3],
        idle_amps=0.5,  # Pi, IMU and the servos' own electronics
        volt_lag=0.02,  # s, smoothing of the supply voltage
        min_volts=3.0,
        max_gear_torque=8.0,  # Nm, cap on the load used for gear friction
        # supply under brownout_volts for brownout_seconds = the Pi reboots: episode over
        brownout_volts=5.0,
        brownout_seconds=0.06,
        # reward: -amps_cost per amp of battery current above amps_free
        amps_cost=0.0,
        amps_free=3.0,
    )
