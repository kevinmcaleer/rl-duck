"""Tougher walk training for balance (milestone M6). Apply after apply.py (M1).

    python training/duck_changes/balance.py /workspace/Open_Duck_Playground

Changes to the walk (joystick) env:
1. Shoves come more often: every 3-6 s (was 5-10), still up to 1.0 m/s.
   (A first try at up to 1.5 m/s with 2 rad/s kicks was too hard: the policy
   fell in over 90% of 20 s runs and learned nothing useful.)
2. Each shove also kicks the trunk's pitch and roll rate (up to 1 rad/s pitch,
   0.5 rad/s roll), so the policy practises catching itself when it starts to
   tip forwards or backwards, not only sideways.
3. The foot switches the policy sees are wrong 5% of the time (each foot,
   each step), so one bad switch reading doesn't throw it off balance.

The rewards still use the true contacts. Every edit checks the upstream text
it replaces, and the script is safe to run twice.
"""

import runpy
import sys
from pathlib import Path

MARK = "# [rl-duck M6]"
edit = runpy.run_path(str(Path(__file__).with_name("apply.py")))["edit"]


def main(root: Path) -> None:
    joystick = root / "playground" / "open_duck_mini_v2" / "joystick.py"

    print("1. More frequent shoves")
    edit(
        joystick,
        "            interval_range=[5.0, 10.0],\n            magnitude_range=[0.1, 1.0],\n",
        f"            interval_range=[3.0, 6.0],  {MARK}\n"
        "            magnitude_range=[0.1, 1.0],\n"
        "            kick_roll_pitch=[0.5, 1.0],  # rad/s\n",
    )

    print("2. Pitch and roll kicks with each shove")
    edit(
        joystick,
        "        )  # floating base x,y\n        data = state.data.replace(qvel=qvel)\n",
        "        )  # floating base x,y\n"
        f"        hit = (  {MARK}\n"
        '            jp.mod(state.info["push_step"] + 1, state.info["push_interval_steps"]) == 0\n'
        "        ) * self._config.push_config.enable\n"
        "        kick = jax.random.uniform(\n"
        "            jax.random.fold_in(push1_rng, 7), (2,), minval=-1.0, maxval=1.0\n"
        "        ) * jp.array(self._config.push_config.kick_roll_pitch)\n"
        "        qvel = qvel.at[\n"
        "            self._floating_base_qvel_addr + 3 : self._floating_base_qvel_addr + 5\n"
        "        ].add(kick * hit)\n"
        "        data = state.data.replace(qvel=qvel)\n",
    )

    print("3. Unreliable foot switches in the observation")
    edit(
        joystick,
        "        obs = self._get_obs(data, state.info, contact)\n",
        f"        state.info[\"rng\"], flip_rng = jax.random.split(state.info[\"rng\"])  {MARK}\n"
        "        flip = jax.random.bernoulli(flip_rng, 0.05, (2,))\n"
        "        obs = self._get_obs(data, state.info, jp.where(flip, ~contact, contact))\n",
    )


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve())
