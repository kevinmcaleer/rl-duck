#!/usr/bin/env bash
# Start the skills app with every policy found in ~/policies.
#
#   ~/rl-duck/runtime/skills/duck_skills.sh            # or just: duck-skills (see README)
#   ~/rl-duck/runtime/skills/duck_skills.sh --keyboard # extra arguments go to skills.py
#
# For each skill it loads the newest <skill>_*.onnx in the policies folder
# (newest file by date, so a freshly copied run wins). Skills with no file are
# left out. To pin one, set it, e.g.  WALK=~/policies/walk_m6b.onnx duck-skills
# or  SAFEFALL=none duck-skills  to leave one out.
#
# Settings (environment variables, all optional):
#   POLICIES      folder with the .onnx files         (default ~/policies)
#   DUCK_VENV     the runtime's virtualenv            (default open-duck_mini-runtime)
#   DUCK_RUNTIME  Open_Duck_Mini_Runtime checkout     (default ~/Open_Duck_Mini_Runtime)
#   DUCK_KP       servo P gain, skills.py -p          (default 32)
#   DUCK_CUTOFF   action filter cutoff Hz             (default 40; none = no filter)
#   DUCK_IMU_REMAP  IMU axes (default: this duck's, "0,1,0, 1,0,0, 0,0,-1")
set -euo pipefail

HERE="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
POLICIES="${POLICIES:-$HOME/policies}"
DUCK_RUNTIME="${DUCK_RUNTIME:-$HOME/Open_Duck_Mini_Runtime}"
DUCK_VENV="${DUCK_VENV:-open-duck_mini-runtime}"
export DUCK_IMU_REMAP="${DUCK_IMU_REMAP:-0,1,0, 1,0,0, 0,0,-1}"
export DUCK_RUNTIME

# The runtime's virtualenv (virtualenvwrapper keeps them in $WORKON_HOME).
if [ -z "${VIRTUAL_ENV:-}" ]; then
  for act in "${WORKON_HOME:-$HOME/.virtualenvs}/$DUCK_VENV/bin/activate" "$HOME/$DUCK_VENV/bin/activate"; do
    if [ -f "$act" ]; then
      # shellcheck disable=SC1090
      source "$act"
      break
    fi
  done
  [ -n "${VIRTUAL_ENV:-}" ] || echo "Warning: virtualenv $DUCK_VENV not found, using $(command -v python3)"
fi

# newest <name>_*.onnx in $POLICIES, or the file the env var names ("none" = skip)
pick() {
  local name="$1" var
  var="$(echo "$name" | tr '[:lower:]' '[:upper:]')"
  local forced="${!var:-}"
  if [ -n "$forced" ]; then
    [ "$forced" = "none" ] || echo "$forced"
    return
  fi
  # walk_*: leave out the big-step walks (walk_m12*), they need --walk_ref
  { ls -t "$POLICIES/${name}"_*.onnx 2>/dev/null || true; } | { if [ "$name" = walk ]; then grep -v '/walk_m12' || true; else cat; fi; } | head -n 1
}

args=()
loaded=()
for skill in walk posture sit getup rollover safefall express lookat oneleg jump; do
  f="$(pick "$skill")"
  if [ -n "$f" ]; then
    args+=("--$skill" "$f")
    loaded+=("$skill=$(basename "$f")")
  fi
done

if [[ " ${args[*]:-} " != *" --walk "* ]]; then
  echo "No walk policy (walk_*.onnx) in $POLICIES: the skills app needs one." >&2
  exit 1
fi

echo "Policies from $POLICIES:"
printf '  %s\n' "${loaded[@]}"
echo "IMU remap: $DUCK_IMU_REMAP"

cd "$DUCK_RUNTIME/scripts"
cutoff=(--cutoff_frequency "${DUCK_CUTOFF:-40}")
[ "${DUCK_CUTOFF:-40}" = "none" ] && cutoff=()
exec python "$HERE/skills.py" "${args[@]}" -p "${DUCK_KP:-32}" "${cutoff[@]}" "$@"
