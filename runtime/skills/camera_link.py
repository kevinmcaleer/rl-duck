"""skills.py's side of the camera: starts runtime/camera/camera_server.py when a
page first asks for the camera, passes commands on and keeps its latest status.

Nothing here blocks the control loop: commands are one short write to a pipe,
and a thread reads the answers.
"""
import json
import os
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SERVER = os.path.join(HERE, "..", "camera", "camera_server.py")
FACE_FRESH = 1.0  # s a found face counts as still there


class CameraLink:
    def __init__(self, sim=False, port=8002, rotate=90):
        self.sim, self.port, self.rotate = sim, port, rotate
        self.dir = os.path.join(tempfile.gettempdir(), "duck_sim_pictures") if sim else os.path.expanduser("~/pictures")
        self.proc = None
        self.lock = threading.Lock()
        self.info = {}
        self.error = None
        self.follow = False
        self.face = None  # (cx, cy) in 0..1 of the upright picture
        self.face_n = 0  # goes up with every search
        self.face_box = None
        self.face_at = 0.0
        self.taken = 0.0  # when the picture searched last was taken
        self.view = None  # (across, down) rad the upright picture shows, if the lens is known
        self.look = None  # (id, guesses of (right, down)): the newest answer to "look"
        self.recording = None
        self.saved = 0  # goes up with every new file, so pages reload the list
        self.last_error_line = ""

    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def start(self):
        with self.lock:
            if self.running():
                return
            self.info, self.error, self.recording, self.follow, self.last_error_line = {}, None, None, False, ""
            # picamera2 and OpenCV come from apt, so not the runtime's virtualenv.
            python = os.environ.get("DUCK_CAMERA_PYTHON") or (sys.executable if self.sim else "/usr/bin/python3")
            cmd = [python, SERVER, "--port", str(self.port), "--rotate", str(self.rotate), "--dir", self.dir]
            try:
                # Its own session: Ctrl-C reaches skills.py only, which then closes this properly.
                self.proc = subprocess.Popen(cmd + (["--sim"] if self.sim else []), stdin=subprocess.PIPE,
                                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                             bufsize=1, start_new_session=True)
            except OSError as e:
                self.fail(f"couldn't start the camera: {e}")
                return
            threading.Thread(target=self._errors, args=(self.proc,), daemon=True).start()
            threading.Thread(target=self._read, args=(self.proc,), daemon=True).start()

    def fail(self, text):
        self.error = text
        print(f"Camera: {text}")

    def _errors(self, proc):
        for line in proc.stderr:
            if line.strip():
                self.last_error_line = line.strip()

    def _read(self, proc):
        for line in proc.stdout:
            try:
                m = json.loads(line)
            except ValueError:
                continue
            if "ready" in m:
                self.info = m
            if m.get("view"):
                self.view = m["view"]
            if m.get("open"):
                self.error = None
            if "face" in m:
                b = m["face"]
                self.face_box = b
                self.face = (b[0] + b[2] / 2, b[1] + b[3] / 2) if b else None
                self.taken = m.get("at", time.time())
                self.face_n += 1
                if b:
                    self.face_at = time.time()
            if "look" in m:
                self.look = (m["look"], m["moved"])
            if "follow" in m:
                self.follow = m["follow"]
            if "recording" in m:
                self.recording = m["recording"]
            if "finder" in m:
                print(f"Camera: finding faces with {m['finder']}")
            if m.get("saved"):
                self.saved += 1
                print(f"Camera: saved {os.path.join(self.dir, m['saved'])}")
            elif "saved" in m:
                print("Camera: (sim) no video file: there's no encoder here")
            if m.get("error"):
                self.fail(m["error"])
        time.sleep(0.1)  # let the last error line arrive
        self.follow, self.recording, self.face, self.face_box, self.info = False, None, None, None, {}
        if proc.wait() != 0:
            self.fail(f"stopped: {self.last_error_line or 'no reason given'}")

    def send(self, cmd, **kw):
        """Pass a command on, starting the camera process if needed (in a thread: that's slow)."""
        if cmd != "head":
            self.error = None
        if self.running():
            self._write(cmd, kw)
        else:
            threading.Thread(target=lambda: (self.start(), self._write(cmd, kw)), daemon=True).start()

    def _write(self, cmd, kw):
        try:
            self.proc.stdin.write(json.dumps({"cmd": cmd, **kw}) + "\n")
        except (OSError, ValueError, AttributeError):
            pass

    def state(self):
        up = self.running() and bool(self.info)
        return {"ready": up, "port": self.port, "rotate": self.rotate, "size": self.info.get("size"),
                "follow": self.follow, "recording": time.time() - self.recording if self.recording else None,
                "face": self.face_box if self.follow and time.time() - self.face_at < FACE_FRESH else None,
                "error": self.error, "saved": self.saved}

    def close(self):
        """End of input tells it to finish a recording and exit."""
        if not self.running():
            return
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=20)
        except (OSError, subprocess.TimeoutExpired):
            self.proc.kill()
