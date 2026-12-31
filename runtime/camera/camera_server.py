#!/usr/bin/env python3
"""The duck's camera for the iPad page: live feed, photos, video and face finding.

skills.py starts this as a separate, low-priority process the first time a page
wants the camera, so a slow frame can't hold up the 50 Hz control loop. It runs
with the system Python (/usr/bin/python3), because picamera2 comes from apt:

    sudo apt install -y python3-picamera2 python3-opencv opencv-data ffmpeg

(python3-opencv and opencv-data are only for face follow, ffmpeg only for video.)

How it talks:
  stdin   one JSON command per line: {"cmd": "photo"}, {"cmd": "record", "on": true},
          {"cmd": "follow", "on": true}, {"cmd": "look", "id": 0} (how far has the
          picture moved since the last look?). End of input (skills.py gone) = finish and exit.
  stdout  one JSON status per line: {"face": ...}, {"saved": ...}, {"error": ...}, ...
  HTTP    http://<pi>:8002/stream.mjpg, the live feed for an <img>

The camera is only open while someone watches, records, follows or takes a
photo, and closes IDLE_CLOSE seconds later. Feed and video use the Pi's
hardware encoders. Photos are frames of the running camera (1280x960), so the
feed doesn't stop for them; duck_snap.py still takes full-size ones.

The camera sits on its side in the head: --rotate says how far to turn the
picture clockwise (default 90, as duck_snap.py).

Try it on the Pi:  python3 camera_server.py --watch   then open the feed's address.
"""
import argparse
import datetime
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BufferedIOBase
from pathlib import Path

HERE = Path(__file__).resolve().parent
YUNET = HERE / "face_detection_yunet_2023mar.onnx"
MAIN = (1280, 960)  # photos and video
SMALL = (640, 480)  # feed and face finding
FPS = 20
FEED_EVERY = 2  # feed gets every 2nd frame: 10 a second
FOCAL_MM = {"ov5647": 3.60, "imx219": 3.04, "imx708_wide": 2.75, "imx708": 4.74}  # Camera Module 1, 2, 3 Wide, 3
STUCK = 5.0  # s without a picture from an open camera before giving up on it
FACE_EVERY = 0.2  # s between face searches
IDLE_CLOSE = 5.0  # s with nobody using the camera before it closes
MAX_RECORD = 600  # s: a forgotten recording stops itself
MIN_FREE_MB = 500  # don't record onto a nearly full card
APT = "sudo apt install -y python3-picamera2 python3-opencv opencv-data ffmpeg"

_out_lock = threading.Lock()


def tell(**msg):
    """One status line to skills.py."""
    with _out_lock:
        try:
            sys.stdout.write(json.dumps(msg) + "\n")
            sys.stdout.flush()
        except (BrokenPipeError, ValueError):
            pass


class Feed(BufferedIOBase):
    """Holds the newest feed frame; viewers wait on it."""

    def __init__(self):
        self.frame, self.n = None, 0
        self.cond = threading.Condition()

    def writable(self):
        return True

    def write(self, buf):
        with self.cond:
            self.frame = bytes(buf)
            self.n += 1
            self.cond.notify_all()
        return len(buf)

    def wait(self, seen, timeout=2.0):
        with self.cond:
            self.cond.wait_for(lambda: self.n != seen, timeout)
            return self.n, self.frame


# ---------------------------------------------------------------- face finding
class FaceFinder:
    """YuNet (needs OpenCV 4.8+), or OpenCV's older Haar cascade."""

    def __init__(self):
        import cv2

        self.cv2 = cv2
        cv2.setNumThreads(1)  # leave the other cores to the control loop
        self.net = self.haar = None
        version = tuple(int(x) for x in cv2.__version__.split(".")[:2])
        if version >= (4, 8) and hasattr(cv2, "FaceDetectorYN"):
            try:
                self.net = cv2.FaceDetectorYN.create(str(YUNET), "", (240, 320), 0.7)
                self.kind = "yunet"
                return
            except cv2.error:
                self.net = None
        places = [getattr(getattr(cv2, "data", None), "haarcascades", ""),
                  "/usr/share/opencv4/haarcascades", "/usr/share/opencv/haarcascades"]
        for p in places:
            f = os.path.join(p, "haarcascade_frontalface_default.xml")
            if p and os.path.exists(f):
                self.haar = cv2.CascadeClassifier(f)
                self.kind = "haar"
                return
        raise RuntimeError("no face model: sudo apt install -y opencv-data")

    def find(self, bgr):
        """Faces in an upright BGR picture as [x, y, w, h] in 0..1 of its size."""
        cv2 = self.cv2
        k = 320 / max(bgr.shape[:2])
        small = cv2.resize(bgr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        h, w = small.shape[:2]
        if self.net is not None:
            self.net.setInputSize((w, h))
            found = self.net.detect(small)[1]
            boxes = [] if found is None else [f[:4] for f in found]
        else:
            gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
            boxes = self.haar.detectMultiScale(gray, 1.15, 5, minSize=(24, 24))
        return [[float(x) / w, float(y) / h, float(bw) / w, float(bh) / h] for x, y, bw, bh in boxes]


def picture_shift(a, b, guesses=3):
    """How far the contents moved from grey picture a to b: (right, down) as parts of its size.

    Somebody walking about moves differently from the room, so this gives a few guesses, best first.
    """
    import numpy as np

    h, w = a.shape
    window = np.outer(np.hanning(h), np.hanning(w))
    fa, fb = (np.fft.rfft2((p - p.mean()) * window) for p in (a, b))
    cross = fb * np.conj(fa)
    # Fine detail is mostly noise and moving edges: keep the coarse part.
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None, :]
    peaks = np.fft.irfft2(cross / (np.abs(cross) + 1e-9) * np.exp(-(fx ** 2 + fy ** 2) / (2 * 0.12 ** 2)), (h, w))
    out = []
    for _ in range(guesses):
        y, x = np.unravel_index(np.argmax(peaks), peaks.shape)
        out.append([float(x - w if x > w // 2 else x) / w, float(y - h if y > h // 2 else y) / h])
        r = h // 32
        peaks[np.ix_(np.arange(y - r, y + r + 1) % h, np.arange(x - r, x + r + 1) % w)] = -np.inf
    return out


def pick_face(boxes, last):
    """Stay with the face followed so far; otherwise take the biggest."""
    if not boxes:
        return None
    if last is not None:
        def far(b):
            return math.hypot(b[0] + b[2] / 2 - last[0] - last[2] / 2, b[1] + b[3] / 2 - last[1] - last[3] / 2)
        near = min(boxes, key=far)
        if far(near) < 0.25:
            return near
    return max(boxes, key=lambda b: b[2] * b[3])


# ---------------------------------------------------------------- the Pi's camera
class PiCam:
    ext, mime = "jpg", "image/jpeg"

    def __init__(self, feed, rotate):
        try:
            from picamera2 import Picamera2
            from picamera2.encoders import H264Encoder, MJPEGEncoder
            from picamera2.outputs import FileOutput
        except ImportError as e:
            raise RuntimeError(f"{e}. Install: {APT}") from e
        self.H264Encoder, self.FileOutput = H264Encoder, FileOutput
        self.rotate = rotate
        if not Picamera2.global_camera_info():
            raise RuntimeError("no camera found (check: rpicam-hello --list-cameras)")
        self.cam = Picamera2()
        self.rec = None
        try:
            us = int(1e6 / FPS)
            self.cam.configure(self.cam.create_video_configuration(
                main={"size": MAIN, "format": "RGB888"}, lores={"size": SMALL, "format": "YUV420"},
                buffer_count=4, controls={"FrameDurationLimits": (us, us)}))
            if "AfMode" in self.cam.camera_controls:  # Camera Module 3: keep focusing
                self.cam.set_controls({"AfMode": 2})
            self.cam.start()
            enc = MJPEGEncoder(bitrate=6_000_000)
            enc.frame_skip_count = FEED_EVERY
            self.cam.start_encoder(enc, FileOutput(feed), name="lores")
        except Exception:
            self.close()
            raise

    def picture(self):
        """An upright PIL picture from the running camera."""
        from PIL import Image

        img = self.cam.capture_image("main").convert("RGB")
        turn = {90: Image.Transpose.ROTATE_270, 180: Image.Transpose.ROTATE_180, 270: Image.Transpose.ROTATE_90}
        return img.transpose(turn[self.rotate]) if self.rotate else img

    def save_photo(self, path, thumb):
        img = self.picture()
        img.save(path, quality=92)
        self._thumb(img, thumb)

    @staticmethod
    def _thumb(img, thumb):
        img.thumbnail((200, 200))
        img.save(thumb, quality=80)

    def view(self):
        """How much the upright picture shows, (across, down) in rad; None for a lens it doesn't know."""
        try:
            props = self.cam.camera_properties
            focal = next(f for name, f in FOCAL_MM.items() if props["Model"].startswith(name))
            crop, cell = self.cam.capture_metadata()["ScalerCrop"], props["UnitCellSize"]  # pixels, nm
            v = [2 * math.atan(crop[2 + i] * cell[i] * 1e-6 / (2 * focal)) for i in (0, 1)]
            if not all(0.3 < x < 2.2 for x in v):
                return None
            return v[::-1] if self.rotate % 180 else v
        except (KeyError, StopIteration, TypeError, IndexError):
            return None

    def lores(self):
        """The small picture, noting when it was really taken (it's a little old by now)."""
        req = self.cam.capture_request()
        try:
            stamp = req.get_metadata().get("SensorTimestamp")  # ns since boot
            age = time.clock_gettime(time.CLOCK_BOOTTIME) - stamp / 1e9 if stamp else 0.05
            self.taken = time.time() - (age if 0 <= age < 2 else 0.05)
            return req.make_array("lores")
        finally:
            req.release()

    def faces(self, finder):
        cv2 = finder.cv2
        yuv = self.lores()
        bgr = cv2.cvtColor(yuv, cv2.COLOR_YUV420p2BGR)[: SMALL[1], : SMALL[0]]
        turn = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
        if self.rotate:
            bgr = cv2.rotate(bgr, turn[self.rotate])
        return finder.find(bgr)

    def grey(self):
        """A small upright grey picture, for picture_shift."""
        import numpy as np

        y = self.lores()[: SMALL[1], : SMALL[0]].astype(float)
        y = y.reshape(SMALL[1] // 4, 4, SMALL[0] // 4, 4).mean((1, 3))
        return np.rot90(y, -self.rotate // 90)

    def make_finder(self):
        return FaceFinder()

    def start_video(self, path, thumb):
        if not shutil.which("ffmpeg"):
            raise RuntimeError("video needs ffmpeg: sudo apt install -y ffmpeg")
        self._thumb(self.picture(), thumb)
        raw = path.with_name("." + path.stem + ".h264")
        enc = self.H264Encoder(bitrate=5_000_000, iperiod=FPS, framerate=FPS)
        self.cam.start_encoder(enc, self.FileOutput(str(raw)), name="main")
        self.rec = (enc, raw, path)

    def stop_video(self):
        enc, raw, path = self.rec
        self.rec = None
        self.cam.stop_encoder(enc)
        return lambda: wrap_video(raw, path, self.rotate, FPS)

    def close(self):
        for f in (self.cam.stop_encoder, self.cam.stop, self.cam.close):
            try:
                f()
            except Exception:  # noqa: BLE001
                pass


def wrap_video(raw, path, rotate, fps):
    """Raw H.264 -> .mp4 without re-encoding; the turn is a note players follow."""
    base = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps)]
    tail = ["-c", "copy", "-movflags", "+faststart"]
    # ffmpeg 6+ has -display_rotation (anticlockwise); 5.1 (Bookworm) uses the rotate tag.
    tries = [base + ["-display_rotation", str(-rotate), "-i", str(raw)] + tail + [str(path)],
             base + ["-i", str(raw)] + tail + ["-metadata:s:v:0", f"rotate={rotate}", str(path)]]
    err = ""
    for cmd in tries:
        r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True)
        if r.returncode == 0 and path.exists() and path.stat().st_size:
            raw.unlink()
            return path
        err = r.stderr.strip()[-200:]
    path.unlink(missing_ok=True)
    raise RuntimeError(f"couldn't make the .mp4, kept {raw}: {err}")


# ---------------------------------------------------------------- pretend camera (skills.py --sim)
def png(rgb):
    h, w, _ = rgb.shape
    rows = b"".join(b"\0" + rgb[y].tobytes() for y in range(h))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows, 1)) + chunk(b"IEND", b""))


class SimCam:
    """A made-up room with somebody walking about; the view turns with the head."""

    ext, mime = "png", "image/png"
    W, H = 240, 320  # upright
    head = [0.0, 0.0]  # yaw (+ left), pitch (+ up), from skills.py
    FOV = (math.radians(48), math.radians(62))

    def __init__(self, feed, rotate):
        import numpy as np

        self.np, self.feed, self.rotate, self.rec = np, feed, rotate, None
        self.running = True
        self.yy, self.xx = np.mgrid[0:self.H, 0:self.W]
        self.wall = np.random.default_rng(0).random((64, 64)) < 0.4
        threading.Thread(target=self._run, daemon=True).start()

    def person(self):
        t = time.time()
        yaw = 0.42 * math.sin(t * 0.35) + 0.06 * math.sin(t * 1.1)
        return self.at(yaw, 0.12 + 0.08 * math.sin(t * 0.5))

    def at(self, yaw, pitch):
        """Where in the picture (pixels) something in that direction is."""
        return (self.W * (0.5 - (yaw - self.head[0]) / self.FOV[0]),
                self.H * (0.5 - (pitch - self.head[1]) / self.FOV[1]))

    def upright(self):
        np, xx, yy = self.np, self.xx, self.yy
        img = np.empty((self.H, self.W, 3), np.uint8)
        img[:] = (70, 78, 94)
        x0, y0 = self.at(0, 0)  # patterned wallpaper: DirectionCheck needs detail to see it move
        img[self.wall[(yy - int(y0)) // 14 % 64, (xx - int(x0)) // 14 % 64]] = (82, 92, 112)
        img[yy > self.at(0, -0.3)[1]] = (38, 42, 50)

        def rect(yaw, pitch, w, h, col):
            x, y = (int(v) for v in self.at(yaw, pitch))
            img[max(0, y):max(0, y + h), max(0, x):max(0, x + w)] = col
        rect(0.62, 0.5, 90, 70, (143, 182, 217))
        rect(-0.2, 0.25, 110, 8, (110, 84, 62))
        rect(-0.28, 0.33, 16, 25, (201, 118, 58))
        x, y = self.person()
        img[((xx - x) / 52) ** 2 + ((yy - y - 105) / 70) ** 2 < 1] = (47, 93, 138)
        img[((xx - x) / 25) ** 2 + ((yy - y + 6) / 34) ** 2 < 1] = (58, 42, 32)
        img[((xx - x) / 23) ** 2 + ((yy - y) / 29) ** 2 < 1] = (217, 167, 127)
        for s in (-9, 9):
            img[((xx - x - s) / 3) ** 2 + ((yy - y + 3) / 3) ** 2 < 1] = (30, 30, 30)
        return img

    def _run(self):
        while self.running:
            self.feed.write(png(self.np.ascontiguousarray(self.np.rot90(self.upright(), self.rotate // 90))))
            time.sleep(0.1)

    def save_photo(self, path, thumb):
        data = png(self.upright())
        path.write_bytes(data)
        thumb.write_bytes(data)

    def view(self):
        return self.FOV

    def grey(self):
        return self.upright()[::2, ::2].mean(2)

    def make_finder(self):
        return None

    def faces(self, finder):
        x, y = self.person()
        box = [(x - 25) / self.W, (y - 35) / self.H, 50 / self.W, 70 / self.H]
        return [box] if 0 < x < self.W and 0 < y < self.H else []

    def start_video(self, path, thumb):
        self.rec = path

    def stop_video(self):
        self.rec = None
        return lambda: None  # nothing to save: no video encoder on a plain computer

    def close(self):
        self.running = False


# ---------------------------------------------------------------- the server
class Server:
    def __init__(self, a):
        self.a = a
        self.dir = Path(a.dir).expanduser()
        (self.dir / ".thumbs").mkdir(parents=True, exist_ok=True)
        self.kind = SimCam if a.sim else PiCam
        self.feed = Feed()
        self.lock = threading.RLock()  # opening, closing, photo, video
        self.cam = None
        self.viewers = 0
        self.follow = False
        self.finder = None
        self.feed_seen = (0, time.time())  # (feed count, when it last changed)
        self.looked = None  # the last look's picture
        self.rec_since = None
        self.used = time.time()
        self.stopping = False

    def open(self):
        with self.lock:
            self.used = time.time()
            if self.cam is None:
                self.feed_seen = (self.feed.n, time.time())
                self.cam = self.kind(self.feed, self.a.rotate)
                tell(open=True, view=self.cam.view())
            return self.cam

    def close(self):
        with self.lock:
            if self.cam is not None:
                self.cam.close()
                self.cam = None
                self.feed.frame = None
                tell(open=False)

    def new_file(self, ext):
        name = "duck_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        thumb_ext = "png" if self.a.sim else "jpg"
        return self.dir / f"{name}.{ext}", self.dir / ".thumbs" / f"{name}.{thumb_ext}"

    def photo(self):
        with self.lock:
            cam = self.open()
            path, thumb = self.new_file(cam.ext)
            cam.save_photo(path, thumb)
        tell(saved=path.name)

    def record(self, on):
        with self.lock:
            if on == (self.rec_since is not None):
                return
            if on:
                free = shutil.disk_usage(self.dir).free / 1e6
                if free < MIN_FREE_MB:
                    raise RuntimeError(f"only {free:.0f} MB free on the card, not recording")
                path, thumb = self.new_file("mp4")
                self.open().start_video(path, thumb)
                self.rec_since = time.time()
                tell(recording=self.rec_since)
            else:
                self.rec_since = None
                self.used = time.time()
                tell(recording=None)
                finish = self.cam.stop_video()
        if not on:  # the feed goes on while ffmpeg packs the file
            path = finish()
            tell(saved=path.name if path else None)

    def command(self, msg):
        cmd = msg.get("cmd")
        if cmd == "photo":
            self.photo()
        elif cmd == "record":
            self.record(bool(msg.get("on")))
        elif cmd == "follow":
            self.follow = bool(msg.get("on"))
            tell(follow=self.follow)
        elif cmd == "look":
            new = self.open().grey()
            old, self.looked = self.looked, new
            tell(look=msg["id"], moved=picture_shift(old, new) if msg["id"] and old is not None else [[0.0, 0.0]])
        elif cmd == "head":
            SimCam.head = msg["v"]

    def try_command(self, msg):
        try:
            self.command(msg)
        except Exception as e:  # noqa: BLE001
            tell(error=f"{msg.get('cmd')}: {e}")

    def face_loop(self):
        last, missed = None, 0
        while not self.stopping:
            if not self.follow:
                last = None
                time.sleep(0.1)
                continue
            t = time.time()
            try:
                cam = self.open()
                if self.finder is None and not self.a.sim:
                    self.finder = cam.make_finder()
                    tell(finder=self.finder.kind)
                at = time.time()
                face = pick_face(cam.faces(self.finder), last)
                at = getattr(cam, "taken", at)
            except ImportError as e:
                self.follow = False
                tell(follow=False, error=f"face follow: {e}. Install: {APT}")
                continue
            except Exception as e:  # noqa: BLE001
                self.follow = False
                tell(follow=False, error=f"face follow: {e}")
                continue
            missed = 0 if face else missed + 1
            last = face or (last if missed < 5 else None)
            tell(face=face, at=at, ms=round((time.time() - t) * 1000))
            time.sleep(max(0.02, FACE_EVERY - (time.time() - t)))

    def housekeeping(self):
        while not self.stopping:
            time.sleep(0.5)
            if self.feed_seen[0] != self.feed.n or self.cam is None:
                self.feed_seen = (self.feed.n, time.time())
            elif time.time() - self.feed_seen[1] > STUCK:
                # libcamera doesn't recover from this and closing would hang, so start afresh.
                tell(error="the camera stopped sending pictures. Power off and check both ends of its ribbon cable")
                os._exit(0)
            if self.rec_since and time.time() - self.rec_since > MAX_RECORD:
                self.try_command({"cmd": "record", "on": False})
            if self.viewers or self.follow or self.rec_since:
                self.used = time.time()
            elif self.cam is not None and time.time() - self.used > IDLE_CLOSE:
                self.close()

    def http(self):
        me = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if not self.path.startswith("/stream.mjpg"):
                    return self.send_error(404)
                try:
                    me.open()
                except Exception as e:  # noqa: BLE001
                    tell(error=f"camera: {e}")
                    return self.send_error(503)
                self.connection.settimeout(5)  # an iPad that left without saying so
                with me.lock:
                    me.viewers += 1
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    seen = -1
                    while not me.stopping:
                        n, frame = me.feed.wait(seen)
                        if n == seen or frame is None:
                            if me.cam is None:
                                break
                            continue
                        seen = n
                        self.wfile.write(b"--frame\r\nContent-Type: " + me.kind.mime.encode()
                                         + b"\r\nContent-Length: " + str(len(frame)).encode() + b"\r\n\r\n"
                                         + frame + b"\r\n")
                except OSError:
                    pass
                finally:
                    with me.lock:
                        me.viewers -= 1

        srv = ThreadingHTTPServer(("0.0.0.0", self.a.port), Handler)
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True).start()

    def run(self):
        self.http()
        for f in (self.face_loop, self.housekeeping):
            threading.Thread(target=f, daemon=True).start()
        size = (SimCam.H, SimCam.W) if self.a.sim else SMALL
        tell(ready=True, port=self.a.port, rotate=self.a.rotate, size=size)
        if self.a.watch:
            print(f"Feed: http://{os.uname().nodename}.local:{self.a.port}/stream.mjpg  (Ctrl-C stops)")
            try:
                threading.Event().wait()
            except KeyboardInterrupt:
                pass
        else:
            for line in sys.stdin:
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                if msg.get("cmd") in ("follow", "head"):
                    self.try_command(msg)
                else:  # photo and video take a moment
                    threading.Thread(target=self.try_command, args=(msg,), daemon=True).start()
        if self.rec_since:
            self.try_command({"cmd": "record", "on": False})
        self.stopping = True
        self.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8002)
    p.add_argument("--dir", default="~/pictures")
    p.add_argument("--rotate", type=int, default=90, choices=(0, 90, 180, 270), help="degrees clockwise")
    p.add_argument("--sim", action="store_true", help="made-up pictures, no camera (needs numpy)")
    p.add_argument("--watch", action="store_true", help="run by hand: don't wait for commands")
    a = p.parse_args()
    try:
        os.nice(10)  # the control loop comes first
    except OSError:
        pass
    Server(a).run()


if __name__ == "__main__":
    main()
