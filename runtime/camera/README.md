# Duck camera: flash the eyes and take a photo

`camera_server.py` is the camera for the iPad remote (live feed, photos, video,
face follow); `skills.py` starts it. See "iPad remote" in `../skills/README.md`.
Only one program can use the camera, so close the iPad page before running
`duck_snap.py`. `face_detection_yunet_2023mar.onnx` is the YuNet face detector
from [opencv_zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
(MIT licence), used with OpenCV 4.8 or newer; older versions use OpenCV's own
Haar cascade.

`duck_snap.py` blinks the duck's eye LEDs (GPIO24 left, GPIO23 right, the same
pins `mini_bdx_runtime/eyes.py` uses), then takes a photo with `rpicam-still`
rotates it 90° clockwise (uses Pillow; `pip install pillow` if missing) and saves it as `~/pictures/duck_YYYYMMDD_HHMMSS_ffffff.jpg`.

`setup_samba.sh` shares `~/pictures` over SMB so you can browse it from your computer.

## On the Pi

```bash
cd ~/rl-duck && git pull
workon open-duck_mini-runtime        # the runtime venv has Blinka for the eye pins

python runtime/camera/duck_snap.py               # one photo
python runtime/camera/duck_snap.py -n 5 -i 10    # five photos, 10 s apart
python runtime/camera/duck_snap.py --eyes-on     # keep the eyes lit during the shot
python runtime/camera/duck_snap.py -r 0          # no rotation (default: 90° clockwise)
python runtime/camera/duck_snap.py -- --hflip --vflip   # extra rpicam-still options after --

./runtime/camera/setup_samba.sh      # run as yourself, not with sudo; asks for a share password
```

Then connect to `smb://<hostname>.local/pictures` (Mac: Finder > Go > Connect to
Server) or `\\<hostname>\pictures` (Windows), signing in as your Pi user with the
password you set.

Stop the walk script before taking photos: it holds the eye pins while it runs.
If the camera isn't found, check `rpicam-hello --list-cameras`.
