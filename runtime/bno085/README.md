# BNO085 support for Open_Duck_Mini_Runtime

A drop-in replacement for `mini_bdx_runtime/mini_bdx_runtime/raw_imu.py` in
[apirrone/Open_Duck_Mini_Runtime](https://github.com/apirrone/Open_Duck_Mini_Runtime)
(branch `v2`) that works with an Adafruit BNO085 as well as the original BNO055.

Nothing else in the runtime changes. `v2_rl_walk_mujoco.py` and
`calibrate_imu.py` keep calling `Imu(...)` and `get_data()` exactly as before.

## What the runtime needs from the IMU

Only `raw_imu.Imu` is used by the walking script. Each control step it calls
`get_data()` and puts `gyro` then `accelero` at the front of the policy
observation. (`imu.py`, the quaternion version, is only used by the old
`imu_server.py` debug tool.)

| key | units | frame | at rest, upright |
|---|---|---|---|
| `gyro` | rad/s | duck body: x forward, y left, z up | (0, 0, 0) |
| `accelero` | m/s², includes gravity | same | (0, 0, +9.81) |

This matches the `gyro` and `accelerometer` sensors on the `imu` site in
Open_Duck_Playground, which the policy was trained on.

## How the BNO085 is made to match

* **Same data.** The BNO085's calibrated gyroscope report (rad/s) and
  accelerometer report (m/s², with gravity) are the same quantities the BNO055
  gives in NDOF mode.
* **Same axis remap.** The BNO055 code remaps axes on the chip. The BNO085
  library has no remap, so the same rotation is applied in software:
  * upright: `x = -chip_y, y = chip_x, z = chip_z`
  * `imu_upside_down: true`: `x = -chip_y, y = -chip_x, z = -chip_z`

  This is tested to give the same result as the BNO055 remap registers.
* **Mounting.** That assumes your BNO085 chip sits the same way round as the
  BNO055 did. The two breakouts are different shapes, so check it with
  `check_imu.py`. If it is rotated, the script prints a `DUCK_IMU_REMAP`
  line that fixes it, with no code edits.
* **Rate.** Reports are requested at the control rate (50 Hz). The worker
  always hands over the newest sample.
* **Robustness.** The BNO08x over I2C on a Pi sometimes drops packets. Errors
  are logged and after 20 in a row the chip is reset and its reports turned
  back on.
* **Calibration.** `calibrate_imu.py` still works. On the BNO085 it runs the
  chip's own calibration and saves it to the chip's flash, so there is no
  `imu_calib_data.pkl`.

Chip selection is automatic: 0x4A/0x4B means BNO085, 0x28/0x29 means BNO055.
Set `DUCK_IMU=bno085` or `DUCK_IMU=bno055` to force one.

## Install on the Pi

```bash
# 1. 400 kHz I2C (the BNO085 is unreliable at the default 100 kHz)
echo 'dtparam=i2c_arm_baudrate=400000' | sudo tee -a /boot/firmware/config.txt
sudo reboot

# 2. Get this repo and install
workon open-duck_mini-runtime
git clone https://github.com/kevinmcaleer/rl-duck.git ~/rl-duck   # or git pull
~/rl-duck/runtime/bno085/install.sh ~/Open_Duck_Mini_Runtime
```

`install.sh` installs `adafruit-circuitpython-bno08x` (listed in `requirements.txt`), backs up the original
file as `raw_imu_bno055_orig.py`, copies in the new `raw_imu.py` and
`scripts/check_imu.py`, and checks the I2C speed setting.

## Test

Run these from the runtime folder after `install.sh`, not from `~/rl-duck`. If you only want to try the file in place, install the library first with `pip install -r ~/rl-duck/runtime/bno085/requirements.txt`.

```bash
cd ~/Open_Duck_Mini_Runtime
python mini_bdx_runtime/mini_bdx_runtime/raw_imu.py   # quick stream, Ctrl-C to stop
python scripts/check_imu.py                           # guided frame check
```

`check_imu.py` asks for three poses (upright, on its back, on its right side)
and a turn to the left, and checks gravity and rotation show up on the right
axes. Upright and still you should see `accelero` about `[0, 0, 9.8]` and
`gyro` near zero.

## Undo

```bash
cd ~/Open_Duck_Mini_Runtime/mini_bdx_runtime/mini_bdx_runtime
cp raw_imu_bno055_orig.py raw_imu.py
```
