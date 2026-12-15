#!/usr/bin/env bash
# Install the gamepad fix into Open_Duck_Mini_Runtime on the duck's Pi.
# Usage:  ./install.sh [path/to/Open_Duck_Mini_Runtime]
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
RUNTIME="${1:-$HOME/Open_Duck_Mini_Runtime}"
PKG="$RUNTIME/mini_bdx_runtime/mini_bdx_runtime"

[ -f "$PKG/xbox_controller.py" ] || { echo "Can't find $PKG/xbox_controller.py, pass the runtime path"; exit 1; }

if [ ! -f "$PKG/xbox_controller_orig.py" ]; then
  cp "$PKG/xbox_controller.py" "$PKG/xbox_controller_orig.py"
  echo "== Backed up original to xbox_controller_orig.py"
fi
cp "$HERE/xbox_controller.py" "$PKG/xbox_controller.py"
echo "== Installed xbox_controller.py"
echo "Undo with:  cp $PKG/xbox_controller_orig.py $PKG/xbox_controller.py"
