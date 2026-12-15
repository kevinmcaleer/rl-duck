"""Run v2_rl_walk_mujoco.py unchanged and time every part of its control loop.

Usage, from the runtime's scripts folder with the venv active:

    python time_walk.py --onnx_model_path ~/BEST_WALK_ONNX_2.onnx [any other walk args]

It wraps the runtime's own functions (IMU, servo reads and writes, ONNX,
foot switches, gamepad), runs the walk script exactly as usual, and every
5 s prints how long each part takes per step: mean, 95th percentile and
max in ms, against the 20 ms budget at 50 Hz. Ctrl-C stops it as normal
and prints a final table.

Compare DUCK_IMU_MODE=thread and DUCK_IMU_MODE=process (the default) to
see what reading the IMU in a separate process buys.
"""

import atexit
import os
import runpy
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WALK = "v2_rl_walk_mujoco.py"
if os.path.exists(os.path.join(HERE, WALK)):
    SCRIPTS = HERE
else:
    runtime = os.environ.get("DUCK_RUNTIME", os.path.expanduser("~/Open_Duck_Mini_Runtime"))
    SCRIPTS = os.path.join(runtime, "scripts")
WALK_PATH = os.path.join(SCRIPTS, WALK)
if not os.path.exists(WALK_PATH):
    sys.exit(f"Can't find {WALK_PATH}. Set DUCK_RUNTIME to the Open_Duck_Mini_Runtime folder.")

ORDER = ["gamepad", "imu", "servo_pos", "servo_vel", "feet", "onnx", "servo_write", "other", "step", "period"]
times = {k: [] for k in ORDER}
state = {"running": False, "step_start": None, "last_start": None, "parts": 0.0, "imu": None, "last_print": time.monotonic()}


def _add(name, dt):
    if state["running"]:
        times[name].append(dt * 1000)
        state["parts"] += dt


def wrap(cls, method, name, starts_step=False, ends_step=False, keep_self=False):
    orig = getattr(cls, method)

    def timed(self, *args, **kwargs):
        if keep_self:
            state["imu"] = self
        t = time.perf_counter()
        if starts_step:
            if state["running"] and state["last_start"] is not None:
                times["period"].append((t - state["last_start"]) * 1000)
            state["last_start"] = t
            state["step_start"] = t
            state["parts"] = 0.0
        try:
            return orig(self, *args, **kwargs)
        finally:
            now = time.perf_counter()
            _add(name, now - t)
            if ends_step and state["running"] and state["step_start"] is not None:
                step = now - state["step_start"]
                times["step"].append(step * 1000)
                times["other"].append(max(0.0, step - state["parts"]) * 1000)
                state["step_start"] = None
                _maybe_print()

    setattr(cls, method, timed)


def table(title):
    lines = [f"\n=== {title}  (ms per step, budget 20.0 at 50 Hz) ==="]
    lines.append(f"{'part':<12}{'mean':>8}{'p95':>8}{'max':>8}{'calls':>8}")
    for k in ORDER:
        v = times[k]
        if not v:
            continue
        a = np.asarray(v)
        lines.append(f"{k:<12}{a.mean():8.1f}{np.percentile(a, 95):8.1f}{a.max():8.1f}{len(a):8d}")
    if times["step"]:
        over = np.mean(np.asarray(times["step"]) > 20.0) * 100
        lines.append(f"steps over budget: {over:.0f}%")
    imu = state["imu"]
    if imu is not None and hasattr(imu, "stats"):
        s = imu.stats()
        lines.append(
            f"IMU worker ({s['mode']}): chip read {s['read_ms_avg']:.1f} ms avg, {s['read_ms_max']:.1f} max, "
            f"sample age {s['sample_age_ms']:.0f} ms, {s['errors']} errors, {s['recovers']} resets"
        )
    lines.append("step = work in one loop (excluding the gamepad), period = start to start, other = step minus the parts")
    print("\n".join(lines), flush=True)


def _maybe_print():
    now = time.monotonic()
    if now - state["last_print"] >= 5:
        state["last_print"] = now
        table("last 5 s")
        for v in times.values():
            v.clear()


def main():
    from mini_bdx_runtime.feet_contacts import FeetContacts
    from mini_bdx_runtime.onnx_infer import OnnxInfer
    from mini_bdx_runtime.raw_imu import Imu
    from mini_bdx_runtime.rustypot_position_hwi import HWI

    wrap(Imu, "get_data", "imu", starts_step=True, keep_self=True)
    wrap(HWI, "get_present_positions", "servo_pos")
    wrap(HWI, "get_present_velocities", "servo_vel")
    wrap(FeetContacts, "get", "feet")
    wrap(OnnxInfer, "infer", "onnx")
    wrap(HWI, "set_position_all", "servo_write", ends_step=True)
    try:
        from mini_bdx_runtime.xbox_controller import XBoxController

        wrap(XBoxController, "get_last_command", "gamepad")
    except Exception:
        pass

    # Only count the walking loop, not turn_on() moving to the start pose.
    orig_infer = OnnxInfer.infer

    def infer(self, *a, **k):
        state["running"] = True
        return orig_infer(self, *a, **k)

    OnnxInfer.infer = infer

    atexit.register(lambda: times["step"] and table("final"))
    mode = os.environ.get("DUCK_IMU_MODE", "process")
    print(f"[time_walk] timing {WALK_PATH} with DUCK_IMU_MODE={mode}", flush=True)
    # The walk script has to run from scripts/ (it loads ./polynomial_coefficients.pkl),
    # so turn file arguments given relative to where you ran this into absolute paths.
    args = [os.path.abspath(a) if os.path.exists(a) else a for a in sys.argv[1:]]
    os.chdir(SCRIPTS)
    sys.path.insert(0, SCRIPTS)
    sys.argv = [WALK_PATH] + args
    runpy.run_path(WALK_PATH, run_name="__main__")


if __name__ == "__main__":
    main()
