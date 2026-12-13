#!/usr/bin/env bash
# Install BNO085 support into Open_Duck_Mini_Runtime on the duck's Pi.
# Usage (runtime venv active):  ./install.sh [path/to/Open_Duck_Mini_Runtime]
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
RUNTIME="${1:-$HOME/Open_Duck_Mini_Runtime}"
PKG="$RUNTIME/mini_bdx_runtime/mini_bdx_runtime"

[ -f "$PKG/raw_imu.py" ] || { echo "Can't find $PKG/raw_imu.py, pass the runtime path"; exit 1; }
[ -n "${VIRTUAL_ENV:-}" ] || { echo "Activate the runtime venv first (workon open-duck_mini-runtime)"; exit 1; }

echo "== Installing adafruit-circuitpython-bno08x into $VIRTUAL_ENV"
pip install --upgrade -r "$HERE/requirements.txt"

if [ ! -f "$PKG/raw_imu_bno055_orig.py" ]; then
  cp "$PKG/raw_imu.py" "$PKG/raw_imu_bno055_orig.py"
  echo "== Backed up original to raw_imu_bno055_orig.py"
fi
cp "$HERE/raw_imu.py" "$PKG/raw_imu.py"
cp "$HERE/check_imu.py" "$RUNTIME/scripts/check_imu.py"
cp "$HERE/time_walk.py" "$RUNTIME/scripts/time_walk.py"
echo "== Installed raw_imu.py, scripts/check_imu.py and scripts/time_walk.py"

LOADED="$(cd /tmp && python -c 'import mini_bdx_runtime.raw_imu as m; print(m.__file__)')"
case "$LOADED" in
  "$PKG"/*) echo "== Python loads $LOADED (good)";;
  *) echo "!! Python loads $LOADED, not the file just copied. Run: pip install -e $RUNTIME";;
esac

CFG=/boot/firmware/config.txt; [ -f "$CFG" ] || CFG=/boot/config.txt
if grep -Eq '^\s*dtparam=i2c_arm_baudrate=400000' "$CFG"; then
  echo "== I2C is set to 400 kHz in $CFG"
else
  echo "!! The BNO085 needs 400 kHz I2C on the Pi. Run this, then reboot:"
  echo "   echo 'dtparam=i2c_arm_baudrate=400000' | sudo tee -a $CFG"
fi

echo
echo "Test with:  cd $RUNTIME && python scripts/check_imu.py"
