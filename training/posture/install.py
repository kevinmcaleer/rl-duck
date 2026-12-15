"""Install the posture env into an Open_Duck_Playground clone.

    python training/posture/install.py /workspace/Open_Duck_Playground

Copies posture.py next to standing.py and registers it in the runner as
--env posture. Safe to run twice.
"""

import shutil
import sys
from pathlib import Path


def main(root: Path) -> None:
    duck = root / "playground" / "open_duck_mini_v2"
    shutil.copy(Path(__file__).with_name("posture.py"), duck / "posture.py")
    print("  copied posture.py")
    runner = duck / "runner.py"
    text = runner.read_text()
    if '"posture"' in text:
        print("  runner already knows posture")
        return
    old_import = "from playground.open_duck_mini_v2 import joystick, standing\n"
    old_env = '            "standing": (standing, standing.Standing),\n'
    if text.count(old_import) != 1 or text.count(old_env) != 1:
        sys.exit(f"Upstream changed: can't register posture in {runner}")
    text = text.replace(
        old_import, "from playground.open_duck_mini_v2 import joystick, posture, standing\n"
    )
    text = text.replace(
        old_env, old_env + '            "posture": (posture, posture.Posture),\n'
    )
    runner.write_text(text)
    print("  registered --env posture in runner.py")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve())
