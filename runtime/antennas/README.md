# Ear (antenna) servo jitter fix for Open_Duck_Mini_Runtime

The two ear servos are ordinary hobby servos on GPIO12 and GPIO13. Upstream
`antennas.py` drives them with Blinka's `pwmio`, which on a Pi without a PWM
overlay is software PWM: a thread toggles the pin, so the pulse width wobbles
whenever the CPU is busy (policy, IMU, servo bus). A servo reads each wobble as
a new position and twitches, even with no trigger pressed. The walk loop also
rewrites the duty cycle 50 times a second whether or not it changed. This is
upstream issue "Fix antennas twitching" (Open_Duck_Mini_Runtime #13).

This drop-in:

1. **Uses hardware PWM.** GPIO12 and GPIO13 are the Pi's PWM0 and PWM1
   channels. With the `pwm-2chan` overlay the PWM peripheral makes the pulses,
   so they are rock steady. If the overlay is missing it falls back to `pwmio`
   and prints that it did.
2. **Writes only on a real change** (more than 1% of the range).
3. **Goes quiet when idle.** After the ears have been still for 0.5 s it stops
   sending pulses, so the servo goes limp and can't hunt around its deadband.
   The light ears stay put, and the next trigger press wakes them. Set
   `DUCK_ANTENNA_HOLD=0` to keep them powered, or another number of seconds.

Same class and methods as upstream, so the walk script and `head_puppet.py`
need no changes.

## Install (on the Pi)

```
cd ~/rl-duck && git pull
./runtime/antennas/install.sh
sudo reboot            # only the first time, for the overlay
python3 ~/Open_Duck_Mini_Runtime/mini_bdx_runtime/mini_bdx_runtime/antennas.py
```

The test should print `Antennas: hardware PWM (sysfs)`, sweep the ears for
5 s, then hold neutral and go silent.

`install.sh` adds this line to `/boot/firmware/config.txt`:

```
dtoverlay=pwm-2chan,pin=12,func=4,pin2=13,func2=4
```

It also warns if `dtparam=audio=on` is set (the analog audio driver uses the
same PWM block; the duck's speaker is I2S so it doesn't need it) or if your
user isn't in the `gpio` group (needed to write `/sys/class/pwm`).

Settings, as environment variables: `DUCK_ANTENNA_BACKEND=auto|hw|pwmio`,
`DUCK_ANTENNA_HOLD=0.5`, `DUCK_ANTENNA_PWMCHIP=pwmchip0`.

## If they still twitch: hardware

- **Common ground.** The servo ground must be tied to the Pi's ground. If the
  ears run off a separate 5 V regulator, its GND has to join a Pi GND pin, or
  the signal has no reference and jumps around.
- **Power.** Feed the ears from the 5 V buck, not a Pi GPIO pin, and put a
  100 to 470 µF capacitor across the servo 5 V and GND near the connector.
  The STS3215 bus pulls big current spikes while walking; sag on a shared rail
  shows up as ear twitches.
- **Signal wire.** Keep it short and away from the servo bus power leads.
  3.3 V logic is fine for most hobby servos; a cheap one that's twitchy on
  3.3 V may need a level shifter.
- **The servo itself.** Some cheap micro servos hunt around their deadband
  even with a perfect signal. Idle release (above) hides this; a digital
  micro servo fixes it.

## Undo

```
cp ~/Open_Duck_Mini_Runtime/mini_bdx_runtime/mini_bdx_runtime/antennas_orig.py \
   ~/Open_Duck_Mini_Runtime/mini_bdx_runtime/mini_bdx_runtime/antennas.py
```

and remove the `dtoverlay=pwm-2chan` line from `config.txt`.
