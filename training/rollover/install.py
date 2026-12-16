"""Install the roll-over env into an Open_Duck_Playground clone.

    uv run python training/rollover/install.py /workspace/Open_Duck_Playground

Installs the get-up env first (roll-over builds on it), then registers
--env rollover. Safe to run twice.
"""

import runpy
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main(root: Path) -> None:
    runpy.run_path(str(HERE.parent / "getup" / "install.py"))["main"](root)
    duck = root / "playground" / "open_duck_mini_v2"
    shutil.copy(HERE / "rollover.py", duck / "rollover.py")
    print("  copied rollover.py")
    sit_install = runpy.run_path(str(HERE.parent / "sit" / "install.py"))
    sit_install["register"](duck / "runner.py", "rollover", "Rollover")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve())
