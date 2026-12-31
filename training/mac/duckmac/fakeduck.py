"""A pretend duck on a pretend servo bus, for testing the recorder and the fit without the robot.

FakeBus answers the same calls as runtime/calibrate/feetech.py's FeetechBus
(read, write_u8, write_u16, torque, all_torque_off) from a MuJoCo sim of the
duck held by its body, legs hanging. Its servos use duckmac's servo model with
constants of your choice (the "true" servo the fit should find), refreshed
every 2 ms, and its battery sags. Time is the sim's: every bus call costs
1.2 ms and sleep() runs the sim on, so a recording takes seconds to make.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np
from mujoco.batch import Batch

from . import sim
from .config import Config
from .servo import ServoModel, ServoParams, default_servo_config

STEPS_PER_RAD = 4096 / (2 * math.pi)
MAX_SPEED = 5.24  # rad/s: the firmware moves its inner target no faster


def _signmag(v: float, bit: int = 15) -> int:
    v = int(round(v))
    return (abs(v) & ((1 << bit) - 1)) | ((1 << bit) if v < 0 else 0)


class FakeBus:
    def __init__(self, servo_ids: dict[str, int], true_servo: ServoParams, battery_volts: float = 7.9,
                 battery_ohms: float = 0.25, firmware_kp: float = 32.0, playground=None, seed: int = 0,
                 call_seconds: float = 0.0012) -> None:
        self.model = sim.build_hanging_spec(sim.find_playground(playground)).compile()
        self.model.opt.timestep = 0.002
        m = self.model
        self.names = [m.actuator(i).name for i in range(m.nu)]
        self.sid_to_i = {servo_ids[n]: i for i, n in enumerate(self.names)}
        jid = [m.joint(n).id for n in self.names]
        self.qadr = np.array([m.jnt_qposadr[j] for j in jid])
        self.dofs = np.array([m.jnt_dofadr[j] for j in jid])
        all_names = {m.joint(j).name for j in range(m.njnt)}
        self.backlash = np.array([m.joint(n + "_backlash").qposadr[0] if n + "_backlash" in all_names else -1
                                  for n in self.names])
        self.batch = Batch(m, 1)
        cfg = Config.make(default_servo_config())
        cfg.battery_volts = [battery_volts, battery_volts]
        cfg.battery_ohms = [battery_ohms, battery_ohms]
        cfg.battery_ohms_from_fit = False
        self.rng = np.random.default_rng(seed)
        self.servo = ServoModel(self.batch, m, self.dofs, cfg, self.rng)
        ids = np.arange(1)
        self.servo.randomize(ids, 1.0, 1.0, 1.0, enable=False)
        self.servo.set_servo(ids, true_servo, firmware_kp)
        self.batch.set_const(ids)
        self.servo.reset(ids)
        self.batch.forward(ids)
        self.qpos = self.batch.bind("qpos")
        self.qvel = self.batch.bind("qvel")
        self.ctrl = self.batch.bind("ctrl")
        self.goal = np.zeros(m.nu)  # rad, as written
        self.inner = np.zeros(m.nu)  # the firmware's rate-limited target
        self.on = np.zeros(m.nu, bool)
        self.time = 0.0
        self._owed = 0.0
        self.call_seconds = call_seconds

    # ------------------------------------------------------------ time
    def now(self) -> float:
        return self.time

    def sleep(self, seconds: float) -> None:
        self.time += seconds
        self._owed += seconds
        dt = self.model.opt.timestep
        while self._owed >= dt:
            self._owed -= dt
            q = self.angles()
            self.inner = np.clip(self.goal, self.inner - MAX_SPEED * dt, self.inner + MAX_SPEED * dt)
            self.inner = np.where(self.on, self.inner, q)
            self.ctrl[0] = np.where(self.on, self.inner, self.qpos[0, self.qadr])
            self.batch.step(nstep=1)
            self.servo.update(dt)

    def angles(self) -> np.ndarray:
        q = self.qpos[0, self.qadr].copy()
        has = self.backlash >= 0
        q[has] += self.qpos[0, self.backlash[has]]
        return q

    # ------------------------------------------------------------- bus
    def read(self, sid: int, addr: int, n: int, retries: int = 0) -> bytes:
        self.sleep(self.call_seconds)
        i = self.sid_to_i[sid]
        mem = bytearray(128)
        mem[21] = 32
        s = self.servo
        pos = (self.angles()[i] + math.pi) * STEPS_PER_RAD + self.rng.normal(0, 0.4)
        mem[56:58] = _signmag(pos).to_bytes(2, "little")
        mem[58:60] = _signmag(self.qvel[0, self.dofs[i]] * STEPS_PER_RAD).to_bytes(2, "little")
        duty = s.duty[0, i] if self.on[i] else 0.0
        mem[60:62] = _signmag(duty * 1000, 10).to_bytes(2, "little")
        mem[62] = int(round(s.volts[0] * 10))
        mem[63] = 30
        amps = s.amps[0, i] if self.on[i] else 0.0
        mem[69:71] = _signmag(amps / 0.0065).to_bytes(2, "little")
        return bytes(mem[addr:addr + n])

    def write_u8(self, sid: int, addr: int, v: int) -> None:
        self.sleep(self.call_seconds)
        if addr == 40:
            self.torque(sid, bool(v))

    def write_u16(self, sid: int, addr: int, v: int) -> None:
        self.sleep(self.call_seconds)
        if addr == 42:
            self.goal[self.sid_to_i[sid]] = v / STEPS_PER_RAD - math.pi

    def torque(self, sid: int, on: bool) -> None:
        i = self.sid_to_i[sid]
        if on and not self.on[i]:
            self.inner[i] = self.angles()[i]
        self.on[i] = on

    def all_torque_off(self) -> None:
        self.on[:] = False
