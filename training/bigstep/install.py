"""Install the bigger-step walk into an Open_Duck_Playground clone.

    uv run python training/bigstep/install.py /workspace/Open_Duck_Playground [refs.pkl]

Copies the reference file made by make_refs.sh (default
/workspace/bigstep/polynomial_coefficients.pkl) and registers --env bigstep.
"""

import runpy
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main(root: Path, refs: Path) -> None:
    duck = root / "playground" / "open_duck_mini_v2"
    shutil.copy(refs, duck / "data" / "polynomial_coefficients_bigstep.pkl")
    shutil.copy(HERE / "bigstep.py", duck / "bigstep.py")
    print("  copied bigstep.py and the reference file")
    sit_install = runpy.run_path(str(HERE.parent / "sit" / "install.py"))
    sit_install["register"](duck / "runner.py", "bigstep", "BigStep")


if __name__ == "__main__":
    main(
        Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve(),
        Path(sys.argv[2] if len(sys.argv) > 2 else "/workspace/bigstep/polynomial_coefficients.pkl"),
    )
