#!/usr/bin/env bash
# Make the bigger-step reference motions on a RunPod pod (CPU work, ~10 min).
#
#   bash training/bigstep/make_refs.sh
#
# Clones apirrone/Open_Duck_reference_motion_generator into /workspace, puts
# in this folder's gait preset (medium.json) and sweep ranges
# (auto_gait.json), generates the sweep and fits the polynomials. Writes
# /workspace/bigstep/polynomial_coefficients.pkl.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
W=/workspace
export PATH="$HOME/.local/bin:$PATH" UV_CACHE_DIR=$W/.uv-cache
command -v git-lfs >/dev/null || apt-get install -y git-lfs
GEN=$W/Open_Duck_reference_motion_generator
[ -d "$GEN" ] || git clone https://github.com/apirrone/Open_Duck_reference_motion_generator "$GEN"
cd "$GEN"
git lfs install --local && git lfs pull
ROBOT=open_duck_reference_motion_generator/robots/open_duck_mini_v2
cp "$HERE/medium.json" "$ROBOT/placo_presets/medium.json"
cp "$HERE/auto_gait.json" "$ROBOT/auto_gait.json"
rm -rf $W/bigstep/recordings && mkdir -p $W/bigstep
uv run scripts/auto_waddle.py -j12 --duck open_duck_mini_v2 --sweep --output_dir $W/bigstep/recordings
uv run scripts/fit_poly.py --ref_motion $W/bigstep/recordings
mv polynomial_coefficients.pkl $W/bigstep/polynomial_coefficients.pkl
echo "Wrote $W/bigstep/polynomial_coefficients.pkl"
