"""Live web page for the skill switcher: which skill is running, and a 3D duck.

skills.py starts this with --web (port 8001 by default) and calls publish()
once per control step. The page polls /api/state a few times a second and
poses the same 3D model the calibration page uses (runtime/calibrate/web) from
the joint angles the control loop already read from the servos, tilted by the
IMU.

Driving from the page is off until "Drive from this page" is ticked. Then
W/S walk forward/back, A/D turn, Q/E step sideways while held, and the page
sends the keys 10 times a second. If nothing arrives for DRIVE_TIMEOUT
(released keys, closed tab, lost Wi-Fi) the walk command goes back to 0.

EMERGENCY STOP (red button, or Esc, always on): torque off on every servo,
the duck goes limp and skills.py stays paused until it is restarted.

/ipad is a touch remote for an iPad mini: hold-to-move buttons, stand / crouch,
eyes, ears, head aiming, and the camera (feed, photo, video, face follow; see
camera_link.py). It can drive straight away, with the same timeout and stop.

Cost to the control loop: publish() copies a few small arrays and stores them;
the JSON is built in the web server's own thread, only when the page asks.

Try the page without the duck (cycles through made-up skills):

    python runtime/skills/live_view.py --demo
    open http://localhost:8001
"""

import argparse
import collections
import json
import math
import os
import random
import re
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(HERE, "web")
MODEL_WEB = os.path.join(HERE, "..", "calibrate", "web")  # duck_model.json and three.js
SHARED = ("/duck_model.json", "/vendor/")
DRIVE_TIMEOUT = 0.4  # s without a /api/drive message before the page's walk command is dropped
# Same ranges as the Xbox pad and the terminal keys: forward, sideways, turn.
DRIVE_RANGE = ((-0.15, 0.15), (-0.2, 0.2), (-1.0, 1.0))
REQUESTS = ("pause", "switch", "getup", "stand", "crouch", "sit", "eyes", "eyes_up", "eyes_down",
            "eyes_blink", "sim_front", "sim_back", "sim_up",
            "walk", "nod", "shake", "ears", "ears_wiggle",
            "photo", "record_on", "record_off", "follow_on", "follow_off", "follow_check")
TILT_STEPS = 250  # control steps of roll/pitch kept for the average (5 s at 50 Hz)
PICTURE = re.compile(r"duck_\w+\.(jpg|png|mp4)")
PICTURE_TYPES = {"jpg": "image/jpeg", "png": "image/png", "mp4": "video/mp4"}
ESTOP_BACKUP = 0.3  # s: if the control loop hasn't cut torque by then, the web thread does

# What each skill does, for the page.
SKILL_INFO = {
    "walk": "Walking: left stick or W/S walks, right stick or A/D turns",
    "posture": "Standing: d-pad sets the height, sticks move the head",
    "sit": "Sitting down",
    "getup": "Getting up",
    "rollover": "Rolling over off its back",
    "safefall": "Falling safely: head kept off the floor",
    "express": "Playing a gesture",
    "lookat": "Looking at a target",
    "oneleg": "Standing on one leg",
    "jump": "Jumping",
}


class _Tee:
    """Passes writes through to the real stdout and keeps finished lines."""

    def __init__(self, real, sink):
        self.real, self.sink, self.buf = real, sink, ""

    def write(self, s):
        self.real.write(s)
        self.buf += s
        while True:
            cut = min((i for i in (self.buf.find("\n"), self.buf.find("\r")) if i >= 0), default=-1)
            if cut < 0:
                break
            line, ends_cr = self.buf[:cut].strip(), self.buf[cut] == "\r"
            self.buf = self.buf[cut + 1:]
            if line and not ends_cr:  # \r lines are live counters, not events
                self.sink(line)
        if len(self.buf) > 2000:
            self.buf = ""
        return len(s)

    def flush(self):
        self.real.flush()

    def __getattr__(self, name):
        return getattr(self.real, name)


class LiveView:
    def __init__(self, joint_names, skills, port=8001):
        self.joint_names = list(joint_names)
        self.skills = list(skills)
        self.port = port
        self.events = collections.deque(maxlen=40)
        self.seq = 0
        self.latest = None  # tuple written by publish(), read by the web thread
        self.steps = collections.deque(maxlen=100)  # control step times, for the loop rate
        self.tilt = collections.deque(maxlen=TILT_STEPS)  # (roll, pitch) deg per step, last few s
        self.overruns = 0
        self.started = time.time()
        self.drive_cmd = None  # (forward, sideways, turn) in -1..1, from the page
        self.drive_at = 0.0
        self.driving = False  # the page's command is in use
        self.requests = collections.deque(maxlen=5)
        self.head_cmd = None  # (yaw, pitch, roll) in -1..1 from the iPad page, until taken
        self.camera = None  # skills.py's CameraLink
        self.ears = None  # skills.py's EarMoves
        self.head = None  # skills.py's HeadControl
        self.disabled = []  # loaded skills turned off on the page
        self.sim = False  # skills.py --sim: no real duck
        self.eyes = None  # {"on", "level", "dimmable", "blink", "blinks"} once the eyes have been used
        self.eye_lights = None  # skills.py's EyeLights: read live, so blinks show as they happen
        self.estop_requested = False
        self.estop_done = False
        self.on_estop = None  # called from the web thread if the loop doesn't act in time

    def request_estop(self):
        """The page's emergency stop: the control loop cuts torque on its next step."""
        if self.estop_requested:
            return
        self.estop_requested = True

        def backup():
            time.sleep(ESTOP_BACKUP)
            if not self.estop_done and self.on_estop is not None:
                self.on_estop()
        threading.Thread(target=backup, daemon=True).start()

    # ------------------------------------------------------------ page controls
    def set_drive(self, v):
        v = [max(-1.0, min(1.0, float(x))) for x in v[:3]]
        self.drive_cmd, self.drive_at = v, time.time()

    def drive(self):
        """The page's walk command (forward, sideways, turn) scaled like the pad, or None.

        None when no page is driving. Changes between the two are printed.
        """
        fresh = self.drive_cmd is not None and time.time() - self.drive_at < DRIVE_TIMEOUT
        if fresh != self.driving:
            self.driving = fresh
            print("Web page is driving" if fresh else "Web page stopped driving: walk command back to 0")
        if not fresh:
            return None
        return [x * abs(r[1] if x >= 0 else r[0]) for x, r in zip(self.drive_cmd, DRIVE_RANGE)]

    def set_head(self, v):
        yaw, pitch, roll = (max(-1.0, min(1.0, float(x))) for x in v)
        self.head_cmd = (yaw, pitch, roll)

    def take_head(self):
        """The page's newest head aim, once, or None."""
        v, self.head_cmd = self.head_cmd, None
        return v

    # ------------------------------------------------------------ photos and videos
    def pictures(self, count=12):
        """The newest photos and videos the camera saved."""
        if self.camera is None:
            return []
        try:
            names = [n for n in os.listdir(self.camera.dir) if PICTURE.fullmatch(n)]
        except OSError:
            return []
        out = []
        for n in sorted(names, reverse=True)[:count]:
            stem = n.rsplit(".", 1)[0]
            thumb = next((f"{stem}.{e}" for e in ("jpg", "png")
                          if os.path.exists(os.path.join(self.camera.dir, ".thumbs", f"{stem}.{e}"))), None)
            out.append({"name": n, "thumb": thumb, "video": n.endswith(".mp4")})
        return out

    def picture_path(self, url):
        """The file for /pictures/<name> or /pictures/thumbs/<name>, or None."""
        parts = url.split("?")[0].split("/")[2:]
        if self.camera is None or not PICTURE.fullmatch(parts[-1]) or parts[:-1] not in ([], ["thumbs"]):
            return None
        path = os.path.join(self.camera.dir, *([".thumbs"] if len(parts) == 2 else []), parts[-1])
        return path if os.path.isfile(path) else None

    def take_request(self):
        """"pause", "switch" (walk <-> posture) or "getup" from the page, or None."""
        return self.requests.popleft() if self.requests else None

    # ------------------------------------------------------------ control loop side
    def event(self, text):
        self.seq += 1
        self.events.append((self.seq, time.time(), text))
        if "budget exceeded" in text:
            self.overruns += 1

    def capture_stdout(self):
        """Every printed line also shows in the page's event list."""
        sys.stdout = _Tee(sys.stdout, self.event)

    def publish(self, skill, paused, since, q=None, target=None, accel=None, gyro=None,
                feet=None, commands=None, extra=None):
        """Store the latest state. Cheap: copies, no JSON, no locks."""
        now = time.time()
        if not paused and q is not None:
            self.steps.append(now)
        cp = (lambda a: None if a is None else [float(x) for x in a])
        body = (cp(q), cp(target), cp(accel), cp(gyro), cp(feet), cp(commands))
        if accel is not None:
            ax, ay, az = float(accel[0]), float(accel[1]), float(accel[2])
            self.tilt.append((math.degrees(math.atan2(ay, az)),
                              math.degrees(math.atan2(-ax, math.hypot(ay, az)))))
        if q is None and self.latest is not None:  # paused: keep showing the last pose
            body = self.latest[4:10]
        self.latest = (now, skill, bool(paused), since, *body, dict(extra or {}))

    # ------------------------------------------------------------ web side
    def snapshot(self):
        st = self.latest
        out = {"joint_names": self.joint_names, "skills": self.skills, "info": SKILL_INFO,
               "uptime": time.time() - self.started, "overruns": self.overruns,
               "driving": self.driving, "estop": self.estop_requested, "estop_done": self.estop_done,
               "eyes": self.eye_lights.state() if self.eye_lights is not None else self.eyes, "disabled": list(self.disabled), "sim": self.sim,
               "camera": self.camera.state() if self.camera is not None else None,
               "ears": self.ears.state() if self.ears is not None else None,
               "head": self.head.state() if self.head is not None else None,
               "head_check": self.head is not None and self.head.check is not None,
               "events": [{"seq": s, "t": t, "text": x} for s, t, x in list(self.events)]}
        tilt = list(self.tilt)
        if len(tilt) > 10:
            r, p = [t[0] for t in tilt], [t[1] for t in tilt]
            out["tilt_stats"] = {"seconds": len(tilt) / 50, "roll": [sum(r) / len(r), min(r), max(r)],
                                 "pitch": [sum(p) / len(p), min(p), max(p)],
                                 "trace": tilt[::5]}  # 10 per second for the little graph
        steps = list(self.steps)
        out["loop_hz"] = (len(steps) - 1) / (steps[-1] - steps[0]) if len(steps) > 10 and steps[-1] > steps[0] else None
        if st is None:
            return out
        now, skill, paused, since, q, target, accel, gyro, feet, commands, extra = st
        out.update(age=time.time() - now, skill=skill, paused=paused, in_skill=time.time() - since,
                   q=q, target=target, accel=accel, gyro=gyro, feet=feet, commands=commands, extra=extra)
        if accel and math.hypot(*accel) > 1e-3:
            n = math.sqrt(sum(a * a for a in accel))
            out["upright"] = accel[2] / n
        return out

    def start(self):
        view = self

        class Handler(SimpleHTTPRequestHandler):
            def __init__(self, *a, **k):
                super().__init__(*a, directory=WEB, **k)

            def translate_path(self, path):
                # The 3D model and three.js come from the calibration page's folder.
                if path.startswith(SHARED):
                    self.directory = MODEL_WEB
                return super().translate_path(path)

            def log_message(self, *a):
                pass

            def send_json(self, data):
                body = json.dumps(data).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def send_picture(self, path):
                """A photo or video. Safari only plays video from a server that sends ranges."""
                size = os.path.getsize(path)
                start, end = 0, size - 1
                m = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range") or "")
                if m and (m[1] or m[2]):
                    if m[1]:
                        start, end = int(m[1]), min(int(m[2] or end), end)
                    else:
                        start = max(0, size - int(m[2]))
                    if start > end:
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{size}")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                else:
                    m = None
                self.send_response(206 if m else 200)
                self.send_header("Content-Type", PICTURE_TYPES[path.rsplit(".", 1)[1]])
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(end - start + 1))
                if m:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.end_headers()
                try:
                    with open(path, "rb") as f:
                        f.seek(start)
                        left = end - start + 1
                        while left > 0:
                            block = f.read(min(65536, left))
                            if not block:
                                break
                            self.wfile.write(block)
                            left -= len(block)
                except OSError:  # the player closed the connection: it does that a lot
                    self.close_connection = True

            def do_GET(self):
                if self.path.startswith("/api/state"):
                    return self.send_json(view.snapshot())
                if self.path.startswith("/api/pictures"):
                    return self.send_json(view.pictures())
                if self.path.startswith("/pictures/"):
                    path = view.picture_path(self.path)
                    return self.send_picture(path) if path else self.send_error(404)
                if self.path.rstrip("/") == "/ipad":
                    self.path = "/ipad.html"
                return super().do_GET()

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                try:
                    req = json.loads(self.rfile.read(n) or b"{}")
                    if self.path.startswith("/api/drive"):
                        view.set_drive(req["v"])
                    elif self.path.startswith("/api/head"):
                        view.set_head(req["v"])
                    elif self.path.startswith("/api/camera") and view.camera is not None:
                        view.camera.start()  # here, not in the control loop: starting it takes a moment
                    elif self.path.startswith("/api/estop"):
                        view.request_estop()
                    elif self.path.startswith("/api/skill") and req.get("skill") in view.skills:
                        view.requests.append(("enable" if req.get("on") else "disable", req["skill"]))
                    elif self.path.startswith("/api/request") and req.get("what") in REQUESTS:
                        view.requests.append(req["what"])
                    else:
                        raise ValueError("unknown request")
                    code, body = 200, b'{"ok": true}'
                except Exception as e:  # noqa: BLE001
                    code, body = 400, json.dumps({"error": str(e)}).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = ThreadingHTTPServer(("0.0.0.0", self.port), Handler)
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True, name="live-view").start()
        print(f"Live page: http://{os.uname().nodename}.local:{self.port}  (or this Pi's IP). iPad remote: add /ipad")
        return srv


# ---------------------------------------------------------------- demo
def _demo(port):
    """Made-up states so the page can be tried without the duck."""
    names = ["left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
             "neck_pitch", "head_pitch", "head_yaw", "head_roll",
             "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle"]
    home = [0.002, 0.053, -0.63, 1.368, -0.784, 0, 0, 0, 0, -0.003, -0.065, 0.635, 1.379, -0.796]
    plan = [("walk", 8), ("posture", 5), ("express", 5), ("lookat", 5), ("sit", 4), ("getup", 4), ("walk", 6),
            ("safefall", 2), ("getup", 4)]
    lv = LiveView(names, ["walk", "posture", "getup", "safefall", "express", "lookat"], port)
    lv.capture_stdout()

    def demo_estop():
        lv.estop_done = True
        print("EMERGENCY STOP: torque off on all servos. Restart skills.py to go again.")
    lv.on_estop = demo_estop
    lv.start()
    t0 = time.time()
    total = sum(d for _, d in plan)
    last_skill = None
    since = t0
    while True:
        t = (time.time() - t0) % total
        for skill, d in plan:
            if t < d:
                break
            t -= d
        if skill != last_skill:
            print(f"Skill: {skill}")
            last_skill, since = skill, time.time()
        w = 2 * math.pi
        q = list(home)
        tilt = [0.0, 0.0, 9.81]
        cmds = [0.0] * 7
        feet = [1.0, 1.0]
        while True:
            r = lv.take_request()
            if r is None:
                break
            print(f"(demo) page asked: {r}")
            if isinstance(r, tuple):
                if r[1] != "walk":
                    lv.disabled = [k for k in lv.disabled if k != r[1]] + ([r[1]] if r[0] == "disable" else [])
                continue
            if r.startswith("eyes"):
                e = lv.eyes or {"on": False, "level": 35, "dimmable": True, "blink": False, "blinks": 0}
                if r == "eyes":
                    e["on"] = not e["on"]
                elif r == "eyes_blink":
                    e["blink"] = not e["blink"]
                    e["on"] = e["on"] or e["blink"]
                elif not e["on"]:
                    e["on"] = True
                else:
                    e["level"] = max(5, min(100, e["level"] + (15 if r == "eyes_up" else -15)))
                lv.eyes = e
        if lv.eyes and lv.eyes["blink"] and random.random() < 0.025:  # about every 2 s
            lv.eyes["blinks"] += 1
        web = lv.drive()
        if lv.estop_requested:
            if not lv.estop_done:
                demo_estop()
            lv.publish(skill, True, since)
            time.sleep(0.1)
            continue
        if skill == "walk":
            s = math.sin(w * 1.6 * t)
            q[2] += 0.35 * s; q[3] += 0.4 * max(0, s); q[4] -= 0.2 * s
            q[11] += 0.35 * s; q[12] += 0.4 * max(0, -s); q[13] += 0.2 * s
            feet = [1.0 if s < 0.3 else 0.0, 1.0 if s > -0.3 else 0.0]
            cmds[:3] = web if web is not None else [0.15, 0.0, 0.3 * math.sin(w * 0.1 * t)]
        elif skill == "posture":
            h = math.sin(w * 0.2 * t)
            cmds[0] = h
            for i, k in ((2, -1), (3, 1), (4, -1), (11, 1), (12, 1), (13, -1)):
                q[i] += 0.25 * h * k
        elif skill == "express":
            q[5] = 0.15 * math.sin(w * 1.2 * t); q[6] = 0.45 * math.sin(w * 1.2 * t)
        elif skill == "lookat":
            q[7] = 1.0 * math.sin(w * 0.25 * t); q[6] = 0.3 * math.sin(w * 0.5 * t)
            cmds[1:3] = [q[7] / 1.5, q[6] / 0.78]
        elif skill == "sit":
            k = min(1.0, t / 2)
            q[3] += 0.6 * k; q[12] += 0.6 * k; q[2] -= 0.5 * k; q[11] += 0.5 * k
        elif skill == "getup":
            a = max(0.0, 1.2 * (1 - t / 3))
            tilt = [9.81 * math.sin(a), 0.0, 9.81 * math.cos(a)]
        elif skill == "safefall":
            a = min(1.4, t)
            tilt = [-9.81 * math.sin(a), 0.0, 9.81 * math.cos(a)]
            q[5] = 0.6 * a / 1.4
        target = [x + 0.02 * math.sin(w * 3 * t) for x in q]
        extra = {"gesture": "nod"} if skill == "express" else {}
        lv.publish(skill, False, since, q, target, tilt, [0.0, 0.0, 0.0], feet, cmds, extra)
        time.sleep(0.02)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--demo", action="store_true", help="made-up states, no duck needed")
    p.add_argument("--port", type=int, default=8001)
    a = p.parse_args()
    if not a.demo:
        p.error("run skills.py --web to see the real duck, or pass --demo")
    _demo(a.port)
