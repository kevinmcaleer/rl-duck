"""Drop-in replacement for Open_Duck_Mini_Runtime's mini_bdx_runtime/raw_imu.py.

Supports both the original BNO055 and the BNO085 (BNO08x). The public
interface is unchanged:

    imu = Imu(sampling_freq, user_pitch_bias=0, calibrate=False, upside_down=True)
    data = imu.get_data()   # {"gyro": [x, y, z] rad/s, "accelero": [x, y, z] m/s^2}

Both chips report in the duck body frame the policy was trained in
(x forward, y left, z up; accelero includes gravity, so it reads about
(0, 0, +9.81) when the duck stands still and upright).

Which chip is used:
  DUCK_IMU=auto (default) probes the I2C bus: 0x4A/0x4B -> BNO085, 0x28/0x29 -> BNO055
  DUCK_IMU=bno085 or DUCK_IMU=bno055 forces one.

Axis remap:
  The BNO055 does its remap on-chip via axis_remap. The BNO085 has no
  equivalent in adafruit_bno08x, so the exact same rotation is applied in
  software (assuming the chip is mounted in the same orientation).
  If your BNO085 board sits rotated compared to the BNO055 it replaces,
  override the 3x3 matrix (row-major, body = M @ chip) with e.g.
      DUCK_IMU_REMAP="0,-1,0, 1,0,0, 0,0,1"
  scripts/check_imu.py tells you whether the frame is right.

Where the chip is read:
  DUCK_IMU_MODE=process (default) reads the chip in a separate Python
  process and shares the newest sample through shared memory. The
  adafruit_bno08x driver is pure Python and busy; read from a thread it
  competes with the control loop for the GIL and can add tens of ms to
  every policy step. In its own process it runs on another core and
  get_data() costs a few microseconds.
  DUCK_IMU_MODE=thread keeps the old background thread in the same process.
  Calibration (calibrate=True) always runs in-process.

BNO085 on a Raspberry Pi needs the I2C bus at 400 kHz:
  add  dtparam=i2c_arm_baudrate=400000  to /boot/firmware/config.txt and reboot.
"""

import os
import pickle
import signal
import subprocess
import sys
import time
from queue import Queue
from threading import Thread

import board
import busio
import numpy as np

BNO055_ADDRESSES = (0x28, 0x29)
BNO085_ADDRESSES = (0x4A, 0x4B)

# Same rotations the BNO055 axis_remap below applies on-chip, as matrices
# (body = M @ chip). Remap (Y, X, Z, -, +, +): bx = -cy, by = cx, bz = cz
REMAP_UPRIGHT = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float)
# Remap (Y, X, Z, -, -, -): bx = -cy, by = -cx, bz = -cz
REMAP_UPSIDE_DOWN = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]], dtype=float)


def _scan_i2c(i2c):
    while not i2c.try_lock():
        time.sleep(0.01)
    try:
        return i2c.scan()
    finally:
        i2c.unlock()


def _detect_imu_type(i2c):
    forced = os.environ.get("DUCK_IMU", "auto").strip().lower()
    if forced in ("bno055", "bno085", "bno08x"):
        return "bno055" if forced == "bno055" else "bno085"
    found = _scan_i2c(i2c)
    for addr in BNO085_ADDRESSES:
        if addr in found:
            return "bno085"
    for addr in BNO055_ADDRESSES:
        if addr in found:
            return "bno055"
    raise RuntimeError(
        "[IMU] No BNO055 (0x28/0x29) or BNO085 (0x4A/0x4B) found on I2C. "
        f"Devices seen: {[hex(a) for a in found]}"
    )


def _remap_from_env(default):
    raw = os.environ.get("DUCK_IMU_REMAP")
    if not raw:
        return default
    values = [float(v) for v in raw.replace(";", ",").split(",") if v.strip()]
    if len(values) != 9:
        raise ValueError("DUCK_IMU_REMAP needs 9 comma separated numbers (row-major 3x3)")
    m = np.array(values).reshape(3, 3)
    if not np.allclose(m @ m.T, np.eye(3)) or not np.isclose(np.linalg.det(m), 1.0):
        raise ValueError("DUCK_IMU_REMAP must be a proper rotation (orthonormal, det=+1)")
    return m


def _open_device(sampling_freq, upside_down, calibrate):
    # Bus speed on a Pi comes from dtparam=i2c_arm_baudrate, not from here.
    i2c = busio.I2C(board.SCL, board.SDA)
    imu_type = _detect_imu_type(i2c)
    if imu_type == "bno085":
        report_hz = float(os.environ.get("DUCK_IMU_HZ", sampling_freq))
        dev = _BNO085(i2c, upside_down, calibrate, report_hz)
    else:
        dev = _BNO055(i2c, upside_down, calibrate)
    return imu_type, dev


class _BNO055:
    """The upstream BNO055 code path, unchanged in behaviour."""

    def __init__(self, i2c, upside_down, calibrate):
        import adafruit_bno055

        self.lib = adafruit_bno055
        self.imu = adafruit_bno055.BNO055_I2C(i2c)
        self.imu.mode = adafruit_bno055.NDOF_MODE

        if upside_down:
            self.imu.axis_remap = (
                adafruit_bno055.AXIS_REMAP_Y,
                adafruit_bno055.AXIS_REMAP_X,
                adafruit_bno055.AXIS_REMAP_Z,
                adafruit_bno055.AXIS_REMAP_NEGATIVE,
                adafruit_bno055.AXIS_REMAP_NEGATIVE,
                adafruit_bno055.AXIS_REMAP_NEGATIVE,
            )
        else:
            self.imu.axis_remap = (
                adafruit_bno055.AXIS_REMAP_Y,
                adafruit_bno055.AXIS_REMAP_X,
                adafruit_bno055.AXIS_REMAP_Z,
                adafruit_bno055.AXIS_REMAP_NEGATIVE,
                adafruit_bno055.AXIS_REMAP_POSITIVE,
                adafruit_bno055.AXIS_REMAP_POSITIVE,
            )

        if calibrate:
            self._calibrate()

        if os.path.exists("imu_calib_data.pkl"):
            imu_calib_data = pickle.load(open("imu_calib_data.pkl", "rb"))
            self.imu.mode = adafruit_bno055.CONFIG_MODE
            time.sleep(0.1)
            self.imu.offsets_accelerometer = imu_calib_data["offsets_accelerometer"]
            self.imu.offsets_gyroscope = imu_calib_data["offsets_gyroscope"]
            self.imu.offsets_magnetometer = imu_calib_data["offsets_magnetometer"]
            self.imu.mode = adafruit_bno055.NDOF_MODE
            time.sleep(0.1)
        else:
            print("imu_calib_data.pkl not found")
            print("Imu is running uncalibrated")

    def _calibrate(self):
        self.imu.mode = self.lib.NDOF_MODE
        while not self.imu.calibrated:
            print("Calibration status: ", self.imu.calibration_status)
            print("Calibrated : ", self.imu.calibrated)
            time.sleep(0.1)
        print("CALIBRATION DONE")
        imu_calib_data = {
            "offsets_accelerometer": self.imu.offsets_accelerometer,
            "offsets_gyroscope": self.imu.offsets_gyroscope,
            "offsets_magnetometer": self.imu.offsets_magnetometer,
        }
        for k, v in imu_calib_data.items():
            print(k, v)
        pickle.dump(imu_calib_data, open("imu_calib_data.pkl", "wb"))
        print("Saved", "imu_calib_data.pkl")
        exit()

    def read(self):
        return np.array(self.imu.gyro, dtype=float), np.array(self.imu.acceleration, dtype=float)

    def recover(self):
        pass


class _BNO085:
    def __init__(self, i2c, upside_down, calibrate, sampling_freq):
        try:
            from adafruit_bno08x import (
                BNO_REPORT_ACCELEROMETER,
                BNO_REPORT_GYROSCOPE,
                BNO_REPORT_MAGNETOMETER,
            )
            from adafruit_bno08x.i2c import BNO08X_I2C
        except ModuleNotFoundError as e:
            raise ModuleNotFoundError(
                "[IMU] Found a BNO085 but the adafruit_bno08x library is missing. "
                "With the runtime venv active run:  pip install adafruit-circuitpython-bno08x  "
                "(or run runtime/bno085/install.sh, which does that and copies this file into the runtime)."
            ) from e

        self._features = (BNO_REPORT_ACCELEROMETER, BNO_REPORT_GYROSCOPE)
        self._mag_feature = BNO_REPORT_MAGNETOMETER
        self._ctor = BNO08X_I2C
        self._i2c = i2c
        self.address = next(
            (a for a in BNO085_ADDRESSES if a in _scan_i2c(i2c)), BNO085_ADDRESSES[0]
        )
        # Ask for reports at the rate the worker polls (in microseconds).
        self.report_interval_us = int(1e6 / max(1, sampling_freq))
        self.remap = _remap_from_env(REMAP_UPSIDE_DOWN if upside_down else REMAP_UPRIGHT)

        self._connect()
        print(f"[IMU] BNO085 at {hex(self.address)}, {sampling_freq} Hz reports")

        if calibrate:
            self._calibrate()

    def _connect(self):
        self.imu = self._ctor(self._i2c, address=self.address)
        for feature in self._features:
            self.imu.enable_feature(feature, self.report_interval_us)

    def _calibrate(self):
        # The BNO085 calibrates itself continuously and keeps the result
        # (DCD) in its own flash, so there is no pickle file for this chip.
        self.imu.enable_feature(self._mag_feature)
        self.imu.begin_calibration()
        print("Move the duck slowly through every orientation (figure-of-eight),")
        print("then set it still. Waiting for accuracy 'High' for 5 s ...")
        labels = ["Unreliable", "Low", "Medium", "High"]
        good_since = None
        while True:
            status = self.imu.calibration_status
            print("Calibration accuracy:", labels[status] if 0 <= status < 4 else status)
            if status >= 3:
                good_since = good_since or time.monotonic()
                if time.monotonic() - good_since > 5:
                    break
            else:
                good_since = None
            time.sleep(0.2)
        self.imu.save_calibration_data()
        print("CALIBRATION DONE, saved to the BNO085's flash")
        exit()

    def read(self):
        imu = self.imu
        try:
            # One pass over the pending packets for both reports. The public
            # .acceleration and .gyro properties each do a full pass (more
            # I2C transactions and parsing for nothing).
            imu._process_available_packets()
            accel = imu._readings[self._features[0]]
            gyro = imu._readings[self._features[1]]
        except (AttributeError, KeyError):
            accel = imu.acceleration
            gyro = imu.gyro
        accel = np.array(accel, dtype=float)
        gyro = np.array(gyro, dtype=float)
        return self.remap @ gyro, self.remap @ accel

    def recover(self):
        # The BNO08x over I2C on a Pi can wedge (clock stretching, dropped
        # packets). Reset and re-enable the reports.
        print("[IMU] Re-initialising BNO085 ...")
        try:
            self.imu.soft_reset()
        except Exception as e:
            print("[IMU] soft reset failed:", e)
        time.sleep(0.5)
        self._connect()


# Shared memory layout (float64 slots) between the IMU process and the caller.
_SEQ, _STATUS = 0, 1
_GYRO = slice(2, 5)
_ACC = slice(5, 8)
_T_SAMPLE = 8  # time.monotonic() of the newest sample (system wide clock)
_READ_MS, _READ_MS_AVG, _READ_MS_MAX = 9, 10, 11
_ERRORS, _SAMPLES, _RECOVERS = 12, 13, 14
_SLOTS = 16
_STATUS_STARTING, _STATUS_BNO085, _STATUS_BNO055, _STATUS_FAILED = 0, 1, 2, -1


class _Stats:
    """Read timings of the worker, kept in a small float array."""

    def __init__(self, buf):
        self.buf = buf

    def sample(self, gyro, acc, read_s):
        b = self.buf
        ms = read_s * 1000.0
        b[_SEQ] += 1  # odd: writing
        b[_GYRO] = gyro
        b[_ACC] = acc
        b[_T_SAMPLE] = time.monotonic()
        b[_READ_MS] = ms
        b[_READ_MS_AVG] = ms if b[_SAMPLES] == 0 else 0.98 * b[_READ_MS_AVG] + 0.02 * ms
        b[_READ_MS_MAX] = max(b[_READ_MS_MAX], ms)
        b[_SAMPLES] += 1
        b[_SEQ] += 1  # even: consistent


def _read_loop(dev, period, stats, alive=lambda: True, on_recover=None):
    """Poll the chip every `period` s and publish each good sample."""
    failures = 0
    while alive():
        s = time.monotonic()
        try:
            gyro, accelero = dev.read()
            if gyro.shape != (3,) or accelero.shape != (3,):
                raise ValueError("incomplete reading")
            if not (np.all(np.isfinite(gyro)) and np.all(np.isfinite(accelero))):
                raise ValueError("non-finite reading")
            failures = 0
        except Exception as e:
            print("[IMU]:", e, flush=True)
            stats.buf[_ERRORS] += 1
            failures += 1
            if failures >= 20:
                try:
                    dev.recover()
                    stats.buf[_RECOVERS] += 1
                    if on_recover:
                        on_recover()
                except Exception as e2:
                    print("[IMU] recover failed:", e2, flush=True)
                failures = 0
            time.sleep(0.005)
            continue
        took = time.monotonic() - s
        stats.sample(gyro, accelero, took)
        time.sleep(max(0.0, period - took))


def _worker_main(shm_name, sampling_freq, upside_down, parent_pid):
    """Entry point of the IMU process (python raw_imu.py --worker ...)."""
    from multiprocessing import shared_memory

    # Ctrl-C goes to the whole process group; the parent shuts us down.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:  # die with the parent even if it is killed hard
        import ctypes

        ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
    except Exception:
        pass

    try:
        shm = shared_memory.SharedMemory(name=shm_name, track=False)
    except TypeError:  # Python < 3.13
        shm = shared_memory.SharedMemory(name=shm_name)
    buf = np.ndarray((_SLOTS,), dtype=np.float64, buffer=shm.buf)

    try:
        imu_type, dev = _open_device(sampling_freq, upside_down, calibrate=False)
    except BaseException as e:
        print("[IMU] could not start:", repr(e), flush=True)
        buf[_STATUS] = _STATUS_FAILED
        return 1
    buf[_STATUS] = _STATUS_BNO085 if imu_type == "bno085" else _STATUS_BNO055

    # Poll at twice the control rate so the sample handed over is never
    # more than about half a control period old.
    period = 1.0 / (2 * max(1, sampling_freq))
    try:
        _read_loop(dev, period, _Stats(buf), alive=lambda: os.getppid() == parent_pid)
    finally:
        del buf
        shm.close()
    return 0


PITCH_TRIM_STEP_DEG = 0.5


def _hook_gamepad_pitch_trim(imu):
    """D-pad right/left on the Xbox pad nudges the pitch bias +/- 0.5 deg live.

    Only when the walk script has imported the runtime's XBoxController (it
    does so before creating the Imu). The runtime already uses D-pad up/down,
    A, B, X, Y, LB and the triggers; left/right are free. The hat is sampled
    in the controller's own worker thread, next to its other pygame calls.
    DUCK_PITCH_TRIM=0 turns this off.
    """
    if os.environ.get("DUCK_PITCH_TRIM", "1") == "0":
        return
    mod = sys.modules.get("mini_bdx_runtime.xbox_controller")
    cls = getattr(mod, "XBoxController", None)
    if cls is None or getattr(cls, "_pitch_trim_hooked", False):
        if cls is not None:
            cls._pitch_trim_imu = imu
        return
    cls._pitch_trim_hooked = True
    cls._pitch_trim_imu = imu
    orig_get_commands = cls.get_commands
    orig_get_last = cls.get_last_command

    def get_commands(self, *a, **k):
        out = orig_get_commands(self, *a, **k)
        try:
            self._trim_hat_x = self.p1.get_hat(0)[0]
        except Exception:
            self._trim_hat_x = 0
        return out

    def get_last_command(self, *a, **k):
        out = orig_get_last(self, *a, **k)
        x = getattr(self, "_trim_hat_x", 0)
        if x != getattr(self, "_trim_prev_x", 0) and x != 0:
            target = cls._pitch_trim_imu
            target.set_pitch_bias(target.pitch_bias_deg + x * PITCH_TRIM_STEP_DEG)
            print(f"[IMU] pitch bias {target.pitch_bias_deg:+.1f} deg "
                  f"(run with --pitch_bias {target.pitch_bias_deg:g} to keep it)", flush=True)
        self._trim_prev_x = x
        return out

    cls.get_commands = get_commands
    cls.get_last_command = get_last_command
    print("[IMU] D-pad right/left trims pitch bias by "
          f"+/-{PITCH_TRIM_STEP_DEG} deg (right = lean forward)")


class Imu:
    def __init__(
        self,
        sampling_freq,
        user_pitch_bias=0,
        calibrate=False,
        upside_down=True,
        mode=None,
    ):
        self.sampling_freq = sampling_freq
        self.calibrate = calibrate
        self.upside_down = upside_down
        self.mode = (mode or os.environ.get("DUCK_IMU_MODE", "process")).strip().lower()
        if calibrate:
            self.mode = "thread"
        if self.mode not in ("process", "thread"):
            raise ValueError("DUCK_IMU_MODE must be 'process' or 'thread'")

        self.x_offset = 0
        # --pitch_bias (degrees) from the walk script. The upstream raw_imu
        # accepts it but ignores it. Here it tilts the reported frame about
        # the body y axis: positive makes the duck believe it is leaning
        # BACK by that much, so the policy leans it forward. Use a positive
        # value if the duck tips backwards, negative if it tips forwards.
        self._bias_rot = None
        self.set_pitch_bias(user_pitch_bias or 0)
        # The axis remap in use for a BNO085 (the BNO055 remaps on chip).
        self.remap = _remap_from_env(REMAP_UPSIDE_DOWN if upside_down else REMAP_UPRIGHT)
        self.last_imu_data = {
            "gyro": np.zeros(3),
            "accelero": np.zeros(3),
        }
        self._last_seq = -1
        self._stale_warned_at = 0.0

        if self.mode == "process":
            self._start_process()
        else:
            self._start_thread()
        # Wait for the first sample so get_data() never hands out zeros.
        deadline = time.monotonic() + 5
        while self._buf[_SAMPLES] == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        print(f"[IMU] {self.imu_type} read in a separate {self.mode}"
              + (f", pitch bias {self.pitch_bias_deg:+.1f} deg" if self._bias_rot is not None else ""))
        _hook_gamepad_pitch_trim(self)

    # ---- thread mode (old behaviour) -------------------------------------
    def _start_thread(self):
        from threading import Thread

        self.imu_type, self.dev = _open_device(
            self.sampling_freq, self.upside_down, self.calibrate
        )
        # Kept for any external code that reached into imu.imu
        self.imu = self.dev.imu
        self._buf = np.zeros(_SLOTS)

        def on_recover():
            self.imu = self.dev.imu

        period = 1.0 / max(1, self.sampling_freq)
        Thread(
            target=_read_loop,
            args=(self.dev, period, _Stats(self._buf)),
            kwargs={"on_recover": on_recover},
            daemon=True,
        ).start()

    # ---- process mode -----------------------------------------------------
    def _start_process(self):
        import atexit
        from multiprocessing import shared_memory

        self.dev = None
        self.imu = None
        self._shm = shared_memory.SharedMemory(create=True, size=_SLOTS * 8)
        self._buf = np.ndarray((_SLOTS,), dtype=np.float64, buffer=self._shm.buf)
        self._buf[:] = 0
        # -P: don't put this file's folder (imu.py, camera.py, ...) on sys.path
        flags = ["-P"] if sys.version_info >= (3, 11) else []
        cmd = [
            sys.executable,
            *flags,
            os.path.abspath(__file__),
            "--worker",
            self._shm.name,
            str(self.sampling_freq),
            "1" if self.upside_down else "0",
            str(os.getpid()),
        ]
        self._proc = subprocess.Popen(cmd)
        atexit.register(self.close)

        deadline = time.monotonic() + 30
        while self._buf[_STATUS] == _STATUS_STARTING:
            if self._proc.poll() is not None or time.monotonic() > deadline:
                break
            time.sleep(0.05)
        status = self._buf[_STATUS]
        if status == _STATUS_BNO085:
            self.imu_type = "bno085"
        elif status == _STATUS_BNO055:
            self.imu_type = "bno055"
        else:
            self.close()
            raise RuntimeError(
                "[IMU] the IMU process failed to start (see the [IMU] lines above). "
                "DUCK_IMU_MODE=thread runs it in-process instead."
            )

    def close(self):
        proc = getattr(self, "_proc", None)
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except Exception:
                proc.kill()
        shm = getattr(self, "_shm", None)
        if shm is not None:
            self._shm = None
            self._buf = self._buf.copy()  # keep the last sample and stats
            try:
                shm.close()
                shm.unlink()
            except Exception:
                pass

    # ---- public API -------------------------------------------------------
    def tare_x(self):
        print("Taring x ...")
        x_values = []
        num_values = 100
        while True:
            x_values.append(self.get_data()["accelero"][0] + self.x_offset)
            x_values = x_values[-num_values:]
            if len(x_values) == num_values:
                std = np.std(x_values)
                if std < 0.05:
                    self.x_offset = np.mean(x_values)
                    print("Tare x done")
                    return
                print(std)
            time.sleep(0.01)

    def get_data(self):
        """Newest sample, never blocks. Same dict as the upstream raw_imu."""
        b = self._buf
        for _ in range(3):  # seqlock read: retry if the worker was mid-write
            seq = b[_SEQ]
            gyro = b[_GYRO].copy()
            acc = b[_ACC].copy()
            if seq == b[_SEQ] and int(seq) % 2 == 0:
                break
        else:
            return self.last_imu_data
        if seq == self._last_seq or b[_SAMPLES] == 0:
            self._check_stale()
            return self.last_imu_data
        self._last_seq = seq
        acc[0] -= self.x_offset
        if self._bias_rot is not None:
            gyro = self._bias_rot @ gyro
            acc = self._bias_rot @ acc
        self.last_imu_data = {"gyro": gyro, "accelero": acc}
        return self.last_imu_data

    def set_pitch_bias(self, deg):
        """Change the pitch bias (degrees) live; see __init__ for the sign."""
        self.pitch_bias_deg = float(deg)
        b = np.deg2rad(self.pitch_bias_deg)
        self._bias_rot = None if b == 0 else np.array(
            [[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]]
        )
        self._last_seq = -1  # apply to the next get_data()

    def _check_stale(self):
        age = self.sample_age()
        now = time.monotonic()
        if age > 0.25 and now - self._stale_warned_at > 2:
            self._stale_warned_at = now
            dead = self.mode == "process" and self._proc.poll() is not None
            print(
                f"[IMU] no new sample for {age:.2f} s"
                + (" (IMU process has exited)" if dead else ""),
                flush=True,
            )

    def sample_age(self):
        """Seconds since the newest sample was read from the chip."""
        t = self._buf[_T_SAMPLE]
        return float("inf") if t == 0 else time.monotonic() - t

    def stats(self):
        """Read timings of the IMU worker, for profiling."""
        b = self._buf
        return {
            "mode": self.mode,
            "samples": int(b[_SAMPLES]),
            "read_ms_last": float(b[_READ_MS]),
            "read_ms_avg": float(b[_READ_MS_AVG]),
            "read_ms_max": float(b[_READ_MS_MAX]),
            "errors": int(b[_ERRORS]),
            "recovers": int(b[_RECOVERS]),
            "sample_age_ms": float(self.sample_age() * 1000),
        }


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        _, _, name, freq, upside, ppid = sys.argv
        sys.exit(_worker_main(name, int(float(freq)), upside == "1", int(ppid)))

    imu = Imu(50, upside_down=False)
    print("IMU type:", imu.imu_type)
    i = 0
    while True:
        data = imu.get_data()
        print("gyro", np.around(data["gyro"], 3))
        print("accelero", np.around(data["accelero"], 3))
        i += 1
        if i % 25 == 0:
            print(imu.stats())
        print("---")
        time.sleep(1 / 25)
