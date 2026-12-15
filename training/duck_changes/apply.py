"""Apply Kev's duck-specific training changes to an Open_Duck_Playground clone.

Run from anywhere:  python training/duck_changes/apply.py /workspace/Open_Duck_Playground

Changes (milestone M1 of the training plan):
1. Head commands move the head in training, the way the Pi runtime does
   (v2_rl_walk_mujoco.py adds commands[3:] to the head targets). Upstream only
   puts them in the observation, so the policy never felt the weight shift.
   The offset is rate-limited to the servo speed, so a new random command
   doesn't teleport the head.
2. Trunk mass matches the weighed robot: total 2.1846 kg vs 2.1071 kg in the
   MJCF, so +0.0775 kg on the trunk (battery and electronics live there).
3. Wider randomization where a home build may differ from the CAD:
   torso COM x +/-8 cm (was +/-5), kp x0.8-1.2 (was x0.9-1.1).

Every edit checks the upstream text it replaces, and the script is safe to run
twice: already-applied edits are skipped.
"""

import sys
from pathlib import Path

REAL_MASS_KG = 2.1846
MJCF_MASS_KG = 2.1071
TRUNK_MASS = 0.698526
NEW_TRUNK_MASS = round(TRUNK_MASS + (REAL_MASS_KG - MJCF_MASS_KG), 6)

MARK = "# [rl-duck M1]"


def edit(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    if new in text:
        print(f"  already applied: {path.name}: {new.splitlines()[0][:60]}")
        return
    if text.count(old) != 1:
        sys.exit(f"Upstream changed: expected exactly one match in {path}:\n{old}")
    path.write_text(text.replace(old, new))
    print(f"  edited: {path.name}: {new.splitlines()[0][:60]}")


def main(root: Path) -> None:
    duck = root / "playground" / "open_duck_mini_v2"
    joystick = duck / "joystick.py"

    print("1. Head commands applied in training")
    edit(
        joystick,
        '            "motor_targets": self._default_actuator,\n',
        '            "motor_targets": self._default_actuator,\n'
        f'            "policy_targets": self._default_actuator,  {MARK}\n'
        f'            "head_offset": jp.zeros(4),  {MARK}\n',
    )
    edit(
        joystick,
        '            prev_motor_targets = state.info["motor_targets"]\n',
        f'            prev_motor_targets = state.info["policy_targets"]  {MARK}\n',
    )
    edit(
        joystick,
        '        # motor_targets.at[5:9].set(state.info["command"][3:])  # head joints\n',
        f"        {MARK} head commands are added to the head targets, as on the Pi.\n"
        '        state.info["policy_targets"] = motor_targets\n'
        "        max_step = self._config.max_motor_velocity * self.dt\n"
        '        head_offset = state.info["head_offset"] + jp.clip(\n'
        '            state.info["command"][3:] - state.info["head_offset"], -max_step, max_step\n'
        "        )\n"
        '        state.info["head_offset"] = head_offset\n'
        "        motor_targets = motor_targets.at[5:9].add(head_offset)\n",
    )

    print("2. Trunk mass matches the weighed duck")
    for xml in ("open_duck_mini_v2.xml", "open_duck_mini_v2_backlash.xml"):
        edit(
            duck / "xmls" / xml,
            f'mass="{TRUNK_MASS}"',
            f'mass="{NEW_TRUNK_MASS}"',
        )

    print("3. Wider randomization")
    randomize = root / "playground" / "common" / "randomize.py"
    edit(
        randomize,
        "        dpos = jax.random.uniform(key, (3,), minval=-0.05, maxval=0.05)\n",
        "        dpos = jax.random.uniform(key, (3,), minval=-0.05, maxval=0.05)\n"
        f"        dpos = dpos.at[0].multiply(1.6)  {MARK} COM x +/-8 cm\n",
    )
    edit(
        randomize,
        "            key, shape=(model.nu,), minval=0.9, maxval=1.1\n        )  # was 0.8, 1.2\n",
        "            key, shape=(model.nu,), minval=0.8, maxval=1.2\n"
        f"        )  {MARK} kp x0.8-1.2\n",
    )
    print("Done.")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve())
