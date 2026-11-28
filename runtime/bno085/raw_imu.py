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

BNO085 on a Raspberry Pi needs the I2C bus at 400 kHz:
  add  dtparam=i2c_arm_baudrate=400000  to /boot/firmware/config.txt and reboot.
"""

import os
import pickle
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
        accel = np.array(self.imu.acceleration, dtype=float)
        gyro = np.array(self.imu.gyro, dtype=float)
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


# TODO filter spikes
class Imu:
    def __init__(
        self, sampling_freq, user_pitch_bias=0, calibrate=False, upside_down=True
    ):
        self.sampling_freq = sampling_freq
        self.calibrate = calibrate

        # Bus speed on a Pi comes from dtparam=i2c_arm_baudrate, not from here.
        i2c = busio.I2C(board.SCL, board.SDA)
        self.imu_type = _detect_imu_type(i2c)
        if self.imu_type == "bno085":
            self.dev = _BNO085(i2c, upside_down, calibrate, sampling_freq)
        else:
            self.dev = _BNO055(i2c, upside_down, calibrate)
        # Kept for any external code that reached into imu.imu
        self.imu = self.dev.imu

        self.x_offset = 0

        # self.tare_x()

        self.last_imu_data = {
            "gyro": [0, 0, 0],
            "accelero": [0, 0, 0],
        }
        self.imu_queue = Queue(maxsize=1)
        Thread(target=self.imu_worker, daemon=True).start()

    def tare_x(self):
        print("Taring x ...")
        x_values = []
        num_values = 100
        ok = False
        while not ok:
            x_values.append(self.dev.read()[1][0])
            x_values = x_values[-num_values:]
            if len(x_values) == num_values:
                mean = np.mean(x_values)
                std = np.std(x_values)
                if std < 0.05:
                    ok = True
                    self.x_offset = mean
                    print("Tare x done")
                else:
                    print(std)
            time.sleep(0.01)

    def imu_worker(self):
        failures = 0
        while True:
            s = time.time()
            try:
                gyro, accelero = self.dev.read()
                if gyro.shape != (3,) or accelero.shape != (3,):
                    raise ValueError("incomplete reading")
                if not (np.all(np.isfinite(gyro)) and np.all(np.isfinite(accelero))):
                    raise ValueError("non-finite reading")
                failures = 0
            except Exception as e:
                print("[IMU]:", e)
                failures += 1
                if failures >= 20:
                    try:
                        self.dev.recover()
                        self.imu = self.dev.imu
                    except Exception as e2:
                        print("[IMU] recover failed:", e2)
                    failures = 0
                time.sleep(0.005)
                continue

            accelero[0] -= self.x_offset

            data = {
                "gyro": gyro,
                "accelero": accelero,
            }

            # Keep only the freshest sample (Queue(maxsize=1))
            if self.imu_queue.full():
                try:
                    self.imu_queue.get_nowait()
                except Exception:
                    pass
            self.imu_queue.put(data)
            took = time.time() - s
            time.sleep(max(0, 1 / self.sampling_freq - took))

    def get_data(self):
        try:
            self.last_imu_data = self.imu_queue.get(False)  # non blocking
        except Exception:
            pass

        return self.last_imu_data


if __name__ == "__main__":
    imu = Imu(50, upside_down=False)
    print("IMU type:", imu.imu_type)
    while True:
        data = imu.get_data()
        print("gyro", np.around(data["gyro"], 3))
        print("accelero", np.around(data["accelero"], 3))
        print("---")
        time.sleep(1 / 25)
