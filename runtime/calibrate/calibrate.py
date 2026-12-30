"""3D motor calibration page for the Open Duck Mini v2.

Serves a web page with a 3D duck that follows the real servos, so you can line
the model up with the real robot, set each joint's zero offset, measure each
joint's real end stops and write safe limits into the servos themselves.

On the Pi (stop any walk/skills script first, so nothing else uses the bus):

    workon open-duck_mini-runtime
    python ~/rl-duck/runtime/calibrate/calibrate.py

then open http://<pi-name>.local:8000 on your computer. Without the duck:

    python calibrate.py --sim

All servos start limp (torque off). A joint only gets torque when you press
Hold on it, and then only that joint, slowly and at low torque.
"""

import argparse
import json
import math
import os
import shutil
import signal
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import feetech as ft  # noqa: E402

HOME = os.path.expanduser("~")

# Same order and IDs as the runtime (rustypot_position_hwi.py).
JOINTS = [
    ("left_hip_yaw", 20), ("left_hip_roll", 21), ("left_hip_pitch", 22),
    ("left_knee", 23), ("left_ankle", 24),
    ("neck_pitch", 30), ("head_pitch", 31), ("head_yaw", 32), ("head_roll", 33),
    ("right_hip_yaw", 10), ("right_hip_roll", 11), ("right_hip_pitch", 12),
    ("right_knee", 13), ("right_ankle", 14),
]
IDS = dict(JOINTS)

# Gentle move settings, used only while a joint is held.
HOLD_SPEED = 300        # steps/s, about 0.46 rad/s (26 deg/s): the servo's own top speed while held
HOLD_ACC = 10
TORQUE_LEVELS = (20, 35, 50, 70)  # % of full torque the page can pick; 35 by default
STALL_FRACTION = 0.85   # load at this share of the torque level, for STALL_TIME, lets the joint go
STALL_TIME = 0.6
DEFAULT_MARGIN = 0.0  # extra cushion inside the min/max you set; 0 = exactly where you set them
POSE_SPEEDS = (5, 10, 20, 30)     # deg/s for moving to a pose; 10 by default
WATCHDOG = 1.5          # s without the page polling while torque is on -> emergency stop

HEAD = ("neck_pitch", "head_pitch", "head_yaw", "head_roll")


def _model():
    with open(os.path.join(HERE, "web", "duck_model.json")) as f:
        return json.load(f)


def load_model_ranges():
    return {b["joint"]["name"]: b["joint"]["range"] for b in _model()["bodies"] if b["joint"]}


def _model_home():
    return dict(_model()["home"])


class Calibrator:
    def __init__(self, bus, config_path, limits_path):
        self.bus = bus
        self.config_path = config_path
        self.limits_path = limits_path
        self.model_range = load_model_ranges()
        self.lock = threading.RLock()
        self.status = {n: None for n, _ in JOINTS}
        self.errors = {n: "" for n, _ in JOINTS}
        self.held = {}          # name -> saved RAM registers to restore on release
        self.goal = {}          # name -> goal rad (joint space) while held
        self.stall_since = {}
        self.hw_limits = {}
        self.events = []
        self.dirty = False
        self.torque_pct = 35
        self.pose_speed = math.radians(10)
        self.targets = {}       # name -> pose target (rad) the motion loop ramps the goal towards
        self.moving_to = None
        self.last_poll = time.time()
        self.poses_path = os.path.join(os.path.dirname(limits_path), "duck_poses.json")
        self.user_poses = self._read_json(self.poses_path) or {}

        self.config = self._read_json(config_path) or {}
        self.saved_offsets = {n: float(self.config.get("joints_offsets", {}).get(n, 0.0)) for n, _ in JOINTS}
        self.offsets = dict(self.saved_offsets)

        saved = self._read_json(limits_path) or {}
        self.margin = float(saved.get("margin_rad", DEFAULT_MARGIN))
        self.stops = {n: dict(saved.get("joints", {}).get(n, {}).get("stops", {})) for n, _ in JOINTS}
        self.limits = {}
        for n, _ in JOINTS:
            self._recompute_limit(n)
        if "joints" in saved:
            for n, _ in JOINTS:
                j = saved["joints"].get(n, {})
                if "min" in j and "max" in j:
                    self.limits[n] = [j["min"], j["max"]]

    # --- files ----------------------------------------------------------
    @staticmethod
    def _read_json(path):
        try:
            with open(path) as f:
                return json.load(f)
        except FileNotFoundError:
            return None

    def log(self, msg):
        print(msg, flush=True)
        self.events.append({"t": time.time(), "msg": msg})
        self.events = self.events[-50:]

    def _recompute_limit(self, n):
        lo, hi = self.model_range[n]
        st = self.stops[n]
        if "min" in st:
            lo = max(lo, st["min"] + self.margin)
        if "max" in st:
            hi = min(hi, st["max"] - self.margin)
        if lo >= hi:  # stops closer together than two margins: keep the middle
            mid = (lo + hi) / 2
            lo, hi = mid - 0.01, mid + 0.01
        self.limits[n] = [lo, hi]

    # --- bus polling ------------------------------------------------------
    def poll_forever(self):
        while True:
            t0 = time.time()
            for n, sid in JOINTS:
                try:
                    s = self.bus.read_status(sid)
                    s["rad"] = ft.raw_to_rad(s["raw"])
                    with self.lock:
                        self.status[n] = s
                        self.errors[n] = ""
                except Exception as e:  # noqa: BLE001
                    with self.lock:
                        self.status[n] = None
                        self.errors[n] = str(e)
            self._check_stalls()
            if self.held and time.time() - self.last_poll > WATCHDOG:
                self.estop("the page stopped talking to the Pi")
            time.sleep(max(0.0, 0.05 - (time.time() - t0)))

    def motion_forever(self):
        """Ramp held joints towards their pose targets together, at pose_speed."""
        dt = 0.02
        while True:
            time.sleep(dt)
            with self.lock:
                if not self.targets:
                    continue
                rem = {n: t - self.goal[n] for n, t in self.targets.items() if n in self.held}
                if not rem:
                    self.targets.clear()
                    continue
                biggest = max(abs(v) for v in rem.values())
                f = 1.0 if biggest < 1e-4 else min(1.0, self.pose_speed * dt / biggest)
                for n, r in rem.items():
                    try:
                        self.move(n, self.goal[n] + r * f, keep_target=True)
                    except Exception as e:  # noqa: BLE001
                        self.log(f"{n}: {e}")
                if f >= 1.0:
                    self.targets.clear()
                    self.log(f"reached pose {self.moving_to}")
                    self.moving_to = None

    def _check_stalls(self):
        with self.lock:
            for n in list(self.held):
                s = self.status[n]
                if s and abs(s["load"]) >= STALL_FRACTION * self.torque_pct:
                    self.stall_since.setdefault(n, time.time())
                    if time.time() - self.stall_since[n] > STALL_TIME:
                        self.release(n)
                        self.log(f"{n}: load stayed at {abs(s['load']):.0f}% so it was let go "
                                 "(something is pushing against it)")
                else:
                    self.stall_since.pop(n, None)

    def read_hw_limits(self):
        out = {}
        for n, sid in JOINTS:
            try:
                out[n] = list(self.bus.read_angle_limits(sid))
            except Exception:  # noqa: BLE001
                out[n] = None
        with self.lock:
            self.hw_limits = out

    # --- actions ----------------------------------------------------------
    def joint_pos(self, n):
        s = self.status[n]
        return None if s is None else s["rad"] - self.offsets[n]

    def hold(self, n, quiet=False):
        sid = IDS[n]
        with self.lock:
            if n in self.held:
                return
            s = self.status[n]
            if s is None:
                raise RuntimeError(f"{n} (ID {sid}) is not answering")
            q = self.joint_pos(n)
            lo, hi = self.limits[n]
            if not (lo - 0.02 <= q <= hi + 0.02):
                # Holding still is safe; any move from here is pulled back inside MIN/MAX, slowly.
                self.log(f"{n}: note, it is at {math.degrees(q):.0f} deg, outside MIN/MAX "
                         f"{math.degrees(lo):.0f}..{math.degrees(hi):.0f}. It holds here; a move or pose "
                         "takes it back inside.")
            saved = {
                "acc": self.bus.read(sid, ft.ACCELERATION, 1)[0],
                "speed": self.bus.read_u16(sid, ft.GOAL_SPEED),
                "tlim": self.bus.read_u16(sid, ft.TORQUE_LIMIT),
            }
            self.bus.write_u16(sid, ft.TORQUE_LIMIT, self.torque_pct * 10)
            self.bus.write_u8(sid, ft.ACCELERATION, HOLD_ACC)
            self.bus.write_u16(sid, ft.GOAL_SPEED, HOLD_SPEED)
            self.bus.write_u16(sid, ft.GOAL_POSITION, s["raw"])
            self.bus.torque(sid, True)
            self.held[n] = saved
            self.goal[n] = q
            if not quiet:
                self.log(f"{n}: torque on, holding at {math.degrees(q):.1f} deg ({self.torque_pct}% torque)")

    def move(self, n, target, keep_target=False):
        with self.lock:
            if n not in self.held:
                raise RuntimeError(f"turn torque on for {n} first")
            if not keep_target:  # a manual move cancels a pose move for that joint
                self.targets.pop(n, None)
            lo, hi = self.limits[n]
            q = min(max(float(target), lo), hi)
            raw = ft.rad_to_raw(q + self.offsets[n])
            raw = min(max(raw, 0), 4095)
            self.bus.write_u16(IDS[n], ft.GOAL_POSITION, raw)
            self.goal[n] = q
            return q

    def release(self, n):
        sid = IDS[n]
        with self.lock:
            saved = self.held.pop(n, None)
            self.goal.pop(n, None)
            self.targets.pop(n, None)
            self.stall_since.pop(n, None)
            try:
                self.bus.torque(sid, False)
            finally:
                if saved:
                    self.bus.write_u16(sid, ft.TORQUE_LIMIT, saved["tlim"])
                    self.bus.write_u8(sid, ft.ACCELERATION, saved["acc"])
                    self.bus.write_u16(sid, ft.GOAL_SPEED, saved["speed"])

    def release_all(self):
        for n, sid in JOINTS:
            try:
                if n in self.held:
                    self.release(n)
                else:
                    self.bus.torque(sid, False)
            except Exception as e:  # noqa: BLE001
                print(f"could not turn off {n} (ID {sid}): {e}")

    def estop(self, why="emergency stop"):
        """Torque off on every servo first (one broadcast packet), tidy up after."""
        try:
            self.bus.all_torque_off()
        except Exception as e:  # noqa: BLE001
            print(f"broadcast torque off failed: {e}")
        with self.lock:
            self.targets.clear()
            self.moving_to = None
            held = list(self.held)
        self.release_all()
        self.log(f"EMERGENCY STOP ({why}): all torque off" + (f", was holding {len(held)} joints" if held else ""))

    def hold_all(self, names=None):
        skipped = []
        for n, _ in JOINTS:
            if names and n not in names:
                continue
            try:
                self.hold(n, quiet=True)
            except Exception as e:  # noqa: BLE001
                skipped.append(str(e))
        self.log(f"torque on for {len(self.held)} joints, holding where they are ({self.torque_pct}% torque)")
        if skipped:
            self.log("torque NOT turned on for: " + "; ".join(skipped))
        return skipped

    def set_torque_level(self, pct):
        pct = int(pct)
        if pct not in TORQUE_LEVELS:
            raise ValueError(f"torque level must be one of {TORQUE_LEVELS}")
        with self.lock:
            self.torque_pct = pct
            for n in self.held:
                self.bus.write_u16(IDS[n], ft.TORQUE_LIMIT, pct * 10)
        self.log(f"torque level {pct}%")

    def set_pose_speed(self, deg):
        if int(deg) not in POSE_SPEEDS:
            raise ValueError(f"speed must be one of {POSE_SPEEDS}")
        self.pose_speed = math.radians(int(deg))

    def poses(self):
        home = {n: v for n, v in _model_home().items()}
        built = {
            "Standing (walk start pose)": home,
            "Zero (every joint at 0)": {n: 0.0 for n, _ in JOINTS},
            "Head centred (head joints at 0)": {n: 0.0 for n in HEAD},
            # In the model, + neck/head pitch tips the head back, + head yaw turns it to the duck's left.
            "Head look up": {"neck_pitch": 0.3, "head_pitch": 0.3, "head_yaw": 0.0, "head_roll": 0.0},
            "Head look down": {"neck_pitch": -0.15, "head_pitch": -0.4, "head_yaw": 0.0, "head_roll": 0.0},
            "Head turn left": {"head_yaw": 0.6},
            "Head turn right": {"head_yaw": -0.6},
        }
        return built, self.user_poses

    def go_pose(self, name):
        built, user = self.poses()
        pose = built.get(name) or user.get(name)
        if pose is None:
            raise RuntimeError(f"no pose called {name}")
        with self.lock:
            not_held = [n for n in pose if n not in self.held]
            if not_held:
                raise RuntimeError("turn torque on first for: " + ", ".join(not_held))
            clamped = []
            for n, v in pose.items():
                lo, hi = self.limits[n]
                t = min(max(v, lo), hi)
                if abs(t - v) > 1e-3:
                    clamped.append(n)
                self.targets[n] = t
            self.moving_to = name
        self.log(f"moving to {name} at {math.degrees(self.pose_speed):.0f} deg/s"
                 + (f" (kept inside safe range: {', '.join(clamped)})" if clamped else ""))

    def goto_zero(self, n):
        """Turn torque on for one joint (if needed) and ramp it slowly to 0 deg."""
        if n not in self.held:
            self.hold(n)
        with self.lock:
            lo, hi = self.limits[n]
            self.targets[n] = min(max(0.0, lo), hi)
            self.moving_to = f"{n} to 0"
        self.log(f"{n}: moving to 0 deg at {math.degrees(self.pose_speed):.0f} deg/s")

    def stop_motion(self):
        with self.lock:
            self.targets.clear()
            self.moving_to = None

    def save_pose(self, name):
        name = str(name).strip()[:40]
        if not name:
            raise ValueError("give the pose a name")
        with self.lock:
            q = {n: round(self.joint_pos(n), 4) for n, _ in JOINTS if self.status[n] is not None}
        if len(q) < len(JOINTS):
            raise RuntimeError("some servos are not answering")
        self.user_poses[name] = q
        with open(self.poses_path, "w") as f:
            json.dump(self.user_poses, f, indent=4)
        self.log(f"saved pose {name} to {self.poses_path}")

    def delete_pose(self, name):
        self.user_poses.pop(name, None)
        with open(self.poses_path, "w") as f:
            json.dump(self.user_poses, f, indent=4)

    def set_zero_here(self, n):
        with self.lock:
            s = self.status[n]
            if s is None:
                raise RuntimeError(f"{n} is not answering")
            if n in self.held:
                raise RuntimeError("release the joint first, then pose it by hand")
            self.offsets[n] = round(s["rad"], 4)
            self.dirty = True
            self.log(f"{n}: zero set here, offset {self.offsets[n]:+.3f} rad (not saved yet)")

    def nudge(self, n, delta):
        with self.lock:
            if n in self.held:
                raise RuntimeError("release the joint before changing its offset")
            self.offsets[n] = round(self.offsets[n] + float(delta), 4)
            self.dirty = True

    def mark_stop(self, n, which):
        with self.lock:
            q = self.joint_pos(n)
            if q is None:
                raise RuntimeError(f"{n} is not answering")
            if n in self.held:
                raise RuntimeError("release the joint and push it to its end stop by hand")
            other = self.stops[n].get("max" if which == "min" else "min")
            if other is not None and ((which == "min" and q >= other) or (which == "max" and q <= other)):
                raise RuntimeError(f"that is past the other limit ({math.degrees(other):.0f} deg)")
            self.stops[n][which] = round(q, 4)
            self._recompute_limit(n)
            self.dirty = True
            lo, hi = self.limits[n]
            self.log(f"{n}: {which.upper()} set at {math.degrees(q):.1f} deg; allowed range now "
                     f"{math.degrees(lo):.1f}..{math.degrees(hi):.1f} deg (not saved yet)")

    def set_limit(self, n, which, deg):
        """Set MIN or MAX to a typed value in degrees."""
        q = math.radians(float(deg))
        with self.lock:
            other = self.stops[n].get("max" if which == "min" else "min")
            if other is None:
                other = self.limits[n][1 if which == "min" else 0]
            if (which == "min" and q >= other) or (which == "max" and q <= other):
                raise RuntimeError(f"{which.upper()} must be {'below' if which == 'min' else 'above'} "
                                   f"{math.degrees(other):.1f} deg")
            self.stops[n][which] = round(q, 4)
            self._recompute_limit(n)
            self.dirty = True
            lo, hi = self.limits[n]
            note = ""
            if (which == "min" and lo > q + 1e-4) or (which == "max" and hi < q - 1e-4):
                note = " (kept inside the model's range)"
            self.log(f"{n}: {which.upper()} typed as {float(deg):.1f} deg; allowed range now "
                     f"{math.degrees(lo):.1f}..{math.degrees(hi):.1f} deg{note} (not saved yet)")

    def clear_stops(self, n):
        with self.lock:
            self.stops[n] = {}
            self._recompute_limit(n)
            self.dirty = True

    def set_margin(self, deg):
        with self.lock:
            self.margin = math.radians(max(0.0, min(20.0, float(deg))))
            for n, _ in JOINTS:
                self._recompute_limit(n)
            self.dirty = True

    def save(self):
        with self.lock:
            stamp = time.strftime("%Y%m%d-%H%M%S")
            if os.path.exists(self.config_path):
                shutil.copy2(self.config_path, f"{self.config_path}.bak-{stamp}")
            cfg = self._read_json(self.config_path) or {}
            cfg.setdefault("joints_offsets", {})
            for n, _ in JOINTS:
                cfg["joints_offsets"][n] = self.offsets[n]
            with open(self.config_path, "w") as f:
                json.dump(cfg, f, indent=4)
            if os.path.exists(self.limits_path):
                shutil.copy2(self.limits_path, f"{self.limits_path}.bak-{stamp}")
            lim = {"margin_rad": self.margin, "joints": {
                n: {"min": self.limits[n][0], "max": self.limits[n][1], "stops": self.stops[n]}
                for n, _ in JOINTS}}
            with open(self.limits_path, "w") as f:
                json.dump(lim, f, indent=4)
            self.saved_offsets = dict(self.offsets)
            self.dirty = False
            self.log(f"saved offsets to {self.config_path} and limits to {self.limits_path}")

    def hw_raw_limits(self, n):
        lo, hi = self.limits[n]
        off = self.saved_offsets[n]
        return (min(max(ft.rad_to_raw(lo + off), 0), 4095), min(max(ft.rad_to_raw(hi + off), 0), 4095))

    def write_hw_limits(self, clear=False, only=None):
        with self.lock:
            if self.dirty and not clear:
                raise RuntimeError("save first, so the servo limits match the saved offsets")
            if self.held and not only:
                raise RuntimeError("turn torque off on all joints first")
            if only and only in self.held:
                raise RuntimeError(f"turn torque off on {only} first")
            done = []
            for n, sid in JOINTS:
                if only and n != only:
                    continue
                lo, hi = (0, 4095) if clear else self.hw_raw_limits(n)
                self.bus.write_angle_limits(sid, lo, hi)
                done.append(f"{n} {lo}..{hi}")
            self.log(("cleared" if clear else "wrote") + " servo limits: " + ", ".join(done))
        self.read_hw_limits()

    def snapshot(self):
        with self.lock:
            joints = []
            for n, sid in JOINTS:
                s = self.status[n]
                q = None if s is None else s["rad"] - self.offsets[n]
                lo, hi = self.limits[n]
                hw = self.hw_limits.get(n)
                joints.append({
                    "name": n, "id": sid, "q": q, "status": s, "error": self.errors[n],
                    "offset": self.offsets[n], "saved_offset": self.saved_offsets[n],
                    "limits": [lo, hi], "model_range": self.model_range[n], "stops": self.stops[n],
                    "held": n in self.held, "goal": self.goal.get(n),
                    "hw_limits": None if hw is None else [ft.raw_to_rad(hw[0]) - self.saved_offsets[n],
                                                          ft.raw_to_rad(hw[1]) - self.saved_offsets[n]],
                    "hw_raw": hw, "hw_planned": list(self.hw_raw_limits(n)),
                })
            built, user = self.poses()
            return {"joints": joints, "dirty": self.dirty, "torque_pct": self.torque_pct,
                    "torque_levels": TORQUE_LEVELS, "pose_speed": round(math.degrees(self.pose_speed)),
                    "pose_speeds": POSE_SPEEDS, "moving_to": self.moving_to,
                    "poses": list(built), "user_poses": list(user), "margin_deg": math.degrees(self.margin),
                    "events": self.events[-8:], "config_path": self.config_path,
                    "limits_path": self.limits_path}


def make_handler(cal):
    web = os.path.join(HERE, "web")

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=web, **k)

        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith("/api/state"):
                cal.last_poll = time.time()
                return self._json(cal.snapshot())
            return super().do_GET()

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(n) or b"{}")
            j = req.get("joint")
            if j is not None and j not in IDS:
                return self._json({"error": f"unknown joint {j}"}, 400)
            try:
                act = self.path.rsplit("/", 1)[-1]
                res = None
                if act == "hold":
                    cal.hold(j)
                elif act == "move":
                    res = cal.move(j, req["target"])
                elif act == "release":
                    cal.release(j)
                elif act == "release_all":
                    cal.release_all()
                elif act == "estop":
                    cal.estop(req.get("why", "button"))
                elif act == "hold_all":
                    res = cal.hold_all(req.get("joints"))
                elif act == "torque_level":
                    cal.set_torque_level(req["pct"])
                elif act == "pose_speed":
                    cal.set_pose_speed(req["deg"])
                elif act == "pose":
                    cal.go_pose(req["name"])
                elif act == "goto_zero":
                    cal.goto_zero(j)
                elif act == "stop_motion":
                    cal.stop_motion()
                elif act == "save_pose":
                    cal.save_pose(req["name"])
                elif act == "delete_pose":
                    cal.delete_pose(req["name"])
                elif act == "zero":
                    cal.set_zero_here(j)
                elif act == "nudge":
                    cal.nudge(j, req["delta"])
                elif act == "stop":
                    cal.mark_stop(j, req["which"])
                elif act == "set_limit":
                    if req.get("which") not in ("min", "max"):
                        raise ValueError("which must be min or max")
                    cal.set_limit(j, req["which"], req["deg"])
                elif act == "clear_stops":
                    cal.clear_stops(j)
                elif act == "margin":
                    cal.set_margin(req["deg"])
                elif act == "save":
                    cal.save()
                elif act == "write_hw_limits":
                    cal.write_hw_limits(clear=bool(req.get("clear")))
                elif act == "lock_joint":  # save, then write just this joint's limits into its servo
                    cal.save()
                    cal.write_hw_limits(only=j)
                elif act == "revert":
                    with cal.lock:
                        cal.offsets[j] = cal.saved_offsets[j]
                        cal.dirty = any(cal.offsets[n] != cal.saved_offsets[n] for n in IDS)
                    cal.log(f"{j}: zero put back to the saved offset {cal.offsets[j]:+.3f} rad")
                else:
                    return self._json({"error": f"unknown action {act}"}, 404)
                return self._json({"ok": True, "result": res})
            except Exception as e:  # noqa: BLE001
                cal.log(f"refused: {e}")
                return self._json({"error": str(e)}, 400)

    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", default="/dev/ttyACM0", help="servo bus serial port")
    p.add_argument("--http", type=int, default=8000, help="web page port")
    p.add_argument("--config", default=f"{HOME}/duck_config.json", help="duck_config.json with joints_offsets")
    p.add_argument("--limits", default=f"{HOME}/duck_joint_limits.json", help="where safe limits are saved")
    p.add_argument("--sim", action="store_true", help="fake servos, to try the page without the duck")
    a = p.parse_args()

    bus = ft.SimBus([sid for _, sid in JOINTS]) if a.sim else ft.FeetechBus(a.port)
    cal = Calibrator(bus, a.config, a.limits)

    print("All servos are being turned OFF (limp). Support the duck: lay it down or hang it up.")
    cal.release_all()
    missing = [f"{n} (ID {sid})" for n, sid in JOINTS if not bus.ping(sid)]
    if missing:
        print("Not answering: " + ", ".join(missing))
    cal.read_hw_limits()

    threading.Thread(target=cal.poll_forever, daemon=True).start()
    threading.Thread(target=cal.motion_forever, daemon=True).start()
    srv = ThreadingHTTPServer(("0.0.0.0", a.http), make_handler(cal))

    def stop(*_):
        print("\nTurning all servos off and restoring their speed and torque settings.")
        cal.estop("Ctrl+C on the Pi")
        os._exit(0)

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    host = os.uname().nodename
    print(f"Open http://{host}.local:{a.http}  (Ctrl+C here turns every servo off and quits)")
    srv.serve_forever()


if __name__ == "__main__":
    main()
