#!/usr/bin/env bash
# Install the antenna (ear servo) jitter fix into Open_Duck_Mini_Runtime on the Pi.
# Usage:  ./install.sh [path/to/Open_Duck_Mini_Runtime]
#
# 1. Copies the new antennas.py over the runtime's (backing up the original).
# 2. Enables the Pi's hardware PWM on GPIO12 and GPIO13 in config.txt (needs
#    sudo and a reboot the first time).
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
RUNTIME="${1:-$HOME/Open_Duck_Mini_Runtime}"
PKG="$RUNTIME/mini_bdx_runtime/mini_bdx_runtime"

[ -f "$PKG/antennas.py" ] || { echo "Can't find $PKG/antennas.py, pass the runtime path"; exit 1; }

if [ ! -f "$PKG/antennas_orig.py" ]; then
  cp "$PKG/antennas.py" "$PKG/antennas_orig.py"
  echo "== Backed up original to antennas_orig.py"
fi
cp "$HERE/antennas.py" "$PKG/antennas.py"
echo "== Installed antennas.py"

CONFIG=/boot/firmware/config.txt
[ -f "$CONFIG" ] || CONFIG=/boot/config.txt
OVERLAY="dtoverlay=pwm-2chan,pin=12,func=4,pin2=13,func2=4"

REBOOT=0
if grep -q "^dtoverlay=pwm-2chan" "$CONFIG"; then
  echo "== Hardware PWM overlay already in $CONFIG"
else
  echo "== Adding '$OVERLAY' to $CONFIG (sudo)"
  printf '\n# Ear servos on hardware PWM (rl-duck runtime/antennas)\n%s\n' "$OVERLAY" | sudo tee -a "$CONFIG" >/dev/null
  REBOOT=1
fi

# The on-board analog audio driver also uses the PWM block.
if grep -q "^dtparam=audio=on" "$CONFIG"; then
  echo "!! $CONFIG has dtparam=audio=on. The duck's speaker is I2S, so set it to"
  echo "   dtparam=audio=off, or the audio driver can fight the ears for the PWM."
fi

if ! id -nG | grep -qw gpio; then
  echo "!! $(whoami) is not in the gpio group, so it can't write /sys/class/pwm."
  echo "   Run: sudo usermod -aG gpio $(whoami)   then log out and in."
fi

echo
if [ "$REBOOT" = 1 ]; then
  echo "Reboot now (sudo reboot), then test with:"
else
  echo "Test with:"
fi
echo "  python3 $PKG/antennas.py     # should say 'hardware PWM (sysfs)'"
echo "Undo with:  cp $PKG/antennas_orig.py $PKG/antennas.py  (and remove the dtoverlay line)"
