"""Small Feetech STS3215 bus driver (pyserial only), for the calibration page.

It talks to the same USB bus-servo board as the runtime (/dev/ttyACM0, 1 Mbaud).
Angles use the same convention as rustypot, so they line up with duck_config.json:
radians = (raw - 2048) * 2*pi / 4096, i.e. raw 2048 is 0 rad.
"""

import math
import threading
import time

# STS3215 control table (little endian, 2-byte values low byte first)
MIN_ANGLE_LIMIT = 9    # EEPROM, 2 bytes, raw 0..4095
MAX_ANGLE_LIMIT = 11   # EEPROM, 2 bytes
TORQUE_ENABLE = 40     # RAM, 1 byte
ACCELERATION = 41      # RAM, 1 byte (0 = no ramp)
GOAL_POSITION = 42     # RAM, 2 bytes
GOAL_TIME = 44         # RAM, 2 bytes
GOAL_SPEED = 46        # RAM, 2 bytes, steps/s (0 = full speed)
TORQUE_LIMIT = 48      # RAM, 2 bytes, 0..1000 (per mille of max torque)
LOCK = 55              # RAM, 1 byte: 0 lets EEPROM be written, 1 locks it
PRESENT_POSITION = 56  # 2 bytes; then speed 58, load 60, voltage 62, temperature 63

STEPS = 4096


def raw_to_rad(raw):
    return (raw - 2048) * 2 * math.pi / STEPS


def rad_to_raw(rad):
    return int(round(rad * STEPS / (2 * math.pi) + 2048))


def _signmag(v, bit=15):
    mag = v & ((1 << bit) - 1)
    return -mag if v & (1 << bit) else mag


class BusError(Exception):
    pass


class FeetechBus:
    def __init__(self, port="/dev/ttyACM0", baudrate=1_000_000, timeout=0.02):
        import serial  # pyserial

        self.ser = serial.Serial(port, baudrate=baudrate, timeout=timeout)
        self.lock = threading.Lock()

    # --- packets -------------------------------------------------------
    def _txrx(self, sid, instr, params=b"", expect=0):
        length = len(params) + 2
        body = bytes([sid, length, instr]) + bytes(params)
        pkt = b"\xff\xff" + body + bytes([(~sum(body)) & 0xFF])
        with self.lock:
            self.ser.reset_input_buffer()
            self.ser.write(pkt)
            if sid == 0xFE:
                return b""
            want = 6 + expect
            buf = b""
            deadline = time.monotonic() + 0.03
            while time.monotonic() < deadline:
                buf += self.ser.read(max(1, want + len(pkt) - len(buf)))
                if buf.startswith(pkt):  # some adapters echo what we sent
                    buf = buf[len(pkt):]
                i = buf.find(b"\xff\xff")
                if i >= 0 and len(buf) - i >= want:
                    break
            head = buf
        # skip any noise before the 0xFF 0xFF header
        i = head.find(b"\xff\xff")
        if i < 0 or len(head) - i < want:
            raise BusError(f"no reply from servo {sid}")
        head = head[i:]
        rid, rlen, err = head[2], head[3], head[4]
        data = head[5:5 + expect]
        chk = head[5 + expect]
        if rid != sid or rlen != expect + 2:
            raise BusError(f"bad reply from servo {sid}")
        if ((~(rid + rlen + err + sum(data))) & 0xFF) != chk:
            raise BusError(f"checksum error from servo {sid}")
        return data

    def read(self, sid, addr, n, retries=2):
        for attempt in range(retries + 1):
            try:
                return self._txrx(sid, 0x02, bytes([addr, n]), expect=n)
            except BusError:
                if attempt == retries:
                    raise
                time.sleep(0.002)

    def write(self, sid, addr, data, retries=2):
        for attempt in range(retries + 1):
            try:
                self._txrx(sid, 0x03, bytes([addr]) + bytes(data), expect=0)
                return
            except BusError:
                if attempt == retries:
                    raise
                time.sleep(0.002)

    def write_u8(self, sid, addr, v):
        self.write(sid, addr, [v & 0xFF])

    def write_u16(self, sid, addr, v):
        v = int(v)
        self.write(sid, addr, [v & 0xFF, (v >> 8) & 0xFF])

    def read_u16(self, sid, addr):
        d = self.read(sid, addr, 2)
        return d[0] | (d[1] << 8)

    def ping(self, sid):
        try:
            self._txrx(sid, 0x01, b"", expect=0)
            return True
        except BusError:
            return False

    # --- helpers -------------------------------------------------------
    def read_status(self, sid):
        """Raw position, speed, load, voltage (V), temperature (C)."""
        d = self.read(sid, PRESENT_POSITION, 8)
        pos = _signmag(d[0] | d[1] << 8)
        speed = _signmag(d[2] | d[3] << 8)
        load = _signmag(d[4] | d[5] << 8, 10)
        return {"raw": pos, "speed": speed, "load": load / 10.0,
                "volt": d[6] / 10.0, "temp": d[7]}

    def torque(self, sid, on):
        self.write_u8(sid, TORQUE_ENABLE, 1 if on else 0)

    def all_torque_off(self):
        """Emergency stop: one broadcast packet turns torque off on every servo at once."""
        for _ in range(2):
            self._txrx(0xFE, 0x03, bytes([TORQUE_ENABLE, 0]))
            time.sleep(0.002)

    def read_angle_limits(self, sid):
        return self.read_u16(sid, MIN_ANGLE_LIMIT), self.read_u16(sid, MAX_ANGLE_LIMIT)

    def write_angle_limits(self, sid, lo, hi):
        """Write the servo's own min/max position (EEPROM, survives power off)."""
        lo, hi = int(lo), int(hi)
        if not (0 <= lo < hi <= 4095):
            raise ValueError(f"bad limits {lo}..{hi}")
        self.write_u8(sid, LOCK, 0)
        try:
            self.write_u16(sid, MIN_ANGLE_LIMIT, lo)
            time.sleep(0.01)
            self.write_u16(sid, MAX_ANGLE_LIMIT, hi)
            time.sleep(0.01)
        finally:
            self.write_u8(sid, LOCK, 1)
        got = self.read_angle_limits(sid)
        if got != (lo, hi):
            raise BusError(f"servo {sid} limits read back as {got}, wanted {(lo, hi)}")


class SimBus:
    """Fake bus for trying the page without the duck (python calibrate.py --sim).

    Joints are limp until torque is on; a limp joint drifts slowly so you can see
    it move. With torque on it moves towards its goal at the set speed.
    """

    def __init__(self, ids):
        self.lock = threading.Lock()
        self.s = {i: {"raw": 2048 + (i * 37 % 120) - 60, "goal": 2048, "torque": 0, "speed": 0,
                      "tlim": 1000, "acc": 0, "lo": 0, "hi": 4095, "t": time.time()} for i in ids}
        self.t0 = time.time()

    def _step(self, sid):
        s = self.s[sid]
        now = time.time()
        dt, s["t"] = now - s["t"], now
        if s["torque"]:
            goal = min(max(s["goal"], s["lo"]), s["hi"])
            v = s["speed"] or 3000
            step = v * dt
            s["raw"] += max(-step, min(step, goal - s["raw"]))
        else:
            s["raw"] += 3 * math.sin((now - self.t0) * 0.5 + sid) * dt

    def read_status(self, sid):
        with self.lock:
            self._step(sid)
            return {"raw": int(round(self.s[sid]["raw"])), "speed": 0, "load": 0.0,
                    "volt": 7.6, "temp": 30}

    def ping(self, sid):
        return sid in self.s

    def torque(self, sid, on):
        self.s[sid]["torque"] = 1 if on else 0

    def all_torque_off(self):
        for s in self.s.values():
            s["torque"] = 0

    def write_u8(self, sid, addr, v):
        key = {TORQUE_ENABLE: "torque", ACCELERATION: "acc", LOCK: None}.get(addr)
        if key:
            self.s[sid][key] = v

    def write_u16(self, sid, addr, v):
        key = {GOAL_POSITION: "goal", GOAL_SPEED: "speed", TORQUE_LIMIT: "tlim",
               MIN_ANGLE_LIMIT: "lo", MAX_ANGLE_LIMIT: "hi"}.get(addr)
        if key:
            self.s[sid][key] = v

    def read_u16(self, sid, addr):
        key = {GOAL_POSITION: "goal", GOAL_SPEED: "speed", TORQUE_LIMIT: "tlim",
               MIN_ANGLE_LIMIT: "lo", MAX_ANGLE_LIMIT: "hi"}[addr]
        return int(self.s[sid][key])

    def read(self, sid, addr, n):
        if addr == ACCELERATION:
            return bytes([self.s[sid]["acc"]])
        if addr == TORQUE_ENABLE:
            return bytes([self.s[sid]["torque"]])
        raise NotImplementedError

    def read_angle_limits(self, sid):
        return self.s[sid]["lo"], self.s[sid]["hi"]

    def write_angle_limits(self, sid, lo, hi):
        if not (0 <= lo < hi <= 4095):
            raise ValueError(f"bad limits {lo}..{hi}")
        self.s[sid]["lo"], self.s[sid]["hi"] = int(lo), int(hi)
