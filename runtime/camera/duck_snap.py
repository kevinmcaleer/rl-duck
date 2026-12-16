#!/usr/bin/env python3
"""Flash the duck's eyes, then take a photo with rpicam-still.

Each photo is saved as duck_YYYYMMDD_HHMMSS_ffffff.jpg in ~/pictures (or --dir),
so every file name is unique.

Eyes are the two LEDs the Open_Duck_Mini_Runtime drives in eyes.py:
left eye GPIO24 (board.D24), right eye GPIO23 (board.D23).

Usage:
    python duck_snap.py                 # one photo
    python duck_snap.py -n 5 -i 10      # five photos, 10 s apart
    python duck_snap.py --no-flash      # photo only
    python duck_snap.py -r 0            # don't rotate (default turns it 90 deg clockwise)
Stop the walk script first: it owns the eye pins while it runs.
"""
import argparse
import datetime
import shutil
import subprocess
import sys
import time
from pathlib import Path

LEFT_EYE_GPIO = 24
RIGHT_EYE_GPIO = 23


class Eyes:
    """Eye LEDs via Blinka (as the runtime does), falling back to gpiozero."""

    def __init__(self):
        self._pins = []
        self._kind = None
        try:
            import board
            import digitalio

            for name in (f"D{LEFT_EYE_GPIO}", f"D{RIGHT_EYE_GPIO}"):
                p = digitalio.DigitalInOut(getattr(board, name))
                p.direction = digitalio.Direction.OUTPUT
                self._pins.append(p)
            self._kind = "blinka"
        except Exception as blinka_err:
            try:
                from gpiozero import LED

                self._pins = [LED(LEFT_EYE_GPIO), LED(RIGHT_EYE_GPIO)]
                self._kind = "gpiozero"
            except Exception as zero_err:
                print(f"!! Can't drive the eyes (blinka: {blinka_err}; gpiozero: {zero_err})."
                      " Taking the photo without the flash.", file=sys.stderr)

    @property
    def ok(self):
        return bool(self._pins)

    def set(self, on):
        for p in self._pins:
            if self._kind == "blinka":
                p.value = on
            else:
                p.on() if on else p.off()

    def flash(self, times=3, period=0.15):
        for _ in range(times):
            self.set(True)
            time.sleep(period)
            self.set(False)
            time.sleep(period)

    def close(self):
        self.set(False)
        for p in self._pins:
            (p.deinit if self._kind == "blinka" else p.close)()


def find_camera_cmd():
    for cmd in ("rpicam-still", "libcamera-still"):
        if shutil.which(cmd):
            return cmd
    sys.exit("!! rpicam-still not found. Install it with: sudo apt install -y rpicam-apps")


def take_photo(cmd, out_dir, width, height, warmup_ms, extra):
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = out_dir / f"duck_{stamp}.jpg"
    args = [cmd, "-n", "-t", str(warmup_ms), "-o", str(path)]
    if width and height:
        args += ["--width", str(width), "--height", str(height)]
    args += extra
    subprocess.run(args, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    return path


def rotate_photo(path, degrees_cw):
    """Rotate the saved JPEG clockwise (rpicam-still itself only does 0 or 180)."""
    degrees_cw %= 360
    if degrees_cw == 0:
        return
    try:
        from PIL import Image
    except ImportError:
        if shutil.which("convert"):
            subprocess.run(["convert", str(path), "-rotate", str(degrees_cw), str(path)], check=True)
            return
        print("!! Can't rotate: install Pillow (pip install pillow) or ImageMagick.", file=sys.stderr)
        return
    with Image.open(path) as img:
        exif = img.info.get("exif")
        rotated = img.rotate(-degrees_cw, expand=True)  # PIL rotates anticlockwise
        kwargs = {"quality": 95}
        if exif:
            kwargs["exif"] = exif
        rotated.save(path, **kwargs)


def main():
    ap = argparse.ArgumentParser(description="Flash the duck's eyes and take a picture.")
    ap.add_argument("-d", "--dir", default=str(Path.home() / "pictures"), help="where to save (default ~/pictures)")
    ap.add_argument("-n", "--count", type=int, default=1, help="number of photos (default 1)")
    ap.add_argument("-i", "--interval", type=float, default=5.0, help="seconds between photos (default 5)")
    ap.add_argument("--flashes", type=int, default=3, help="eye blinks before each photo (default 3)")
    ap.add_argument("--no-flash", action="store_true", help="don't use the eyes")
    ap.add_argument("--eyes-on", action="store_true", help="keep the eyes lit while the photo is taken")
    ap.add_argument("--width", type=int, default=0, help="image width (default: sensor full size)")
    ap.add_argument("--height", type=int, default=0, help="image height")
    ap.add_argument("-r", "--rotate", type=int, default=90,
                    help="rotate the photo clockwise by this many degrees (default 90, 0 = none)")
    ap.add_argument("--warmup", type=int, default=1000, help="ms for auto exposure to settle (default 1000)")
    ap.add_argument("extra", nargs="*", help="extra rpicam-still args after --, e.g. -- --hflip --vflip")
    a = ap.parse_args()

    out_dir = Path(a.dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = find_camera_cmd()
    eyes = None if a.no_flash else Eyes()

    try:
        for i in range(a.count):
            if eyes and eyes.ok:
                eyes.flash(a.flashes)
                if a.eyes_on:
                    eyes.set(True)
            try:
                path = take_photo(cmd, out_dir, a.width, a.height, a.warmup, a.extra)
            except subprocess.CalledProcessError as e:
                sys.exit(f"!! {cmd} failed:\n{e.stderr.strip()}")
            finally:
                if eyes and eyes.ok:
                    eyes.set(False)
            rotate_photo(path, a.rotate)
            if eyes and eyes.ok:
                eyes.flash(1, 0.1)  # quick wink to say "done"
            print(f"Saved {path}")
            if i < a.count - 1:
                time.sleep(a.interval)
    except KeyboardInterrupt:
        pass
    finally:
        if eyes and eyes.ok:
            eyes.close()


if __name__ == "__main__":
    main()
