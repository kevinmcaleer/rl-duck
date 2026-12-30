"""Eye LEDs on/off with brightness, for skills.py (web page and terminal).

The eyes are the two LEDs the runtime's eyes.py drives: left GPIO24, right
GPIO23 (BCM). Those pins have no hardware PWM, so dimming uses lgpio's PWM,
which is timed by lgpio's own C thread: it costs the control loop nothing and
doesn't touch the ear servos' hardware PWM on GPIO12/13. Without lgpio it
tries gpiozero's PWMLED, and as a last resort plain on/off.

Blinking ("the animation") works like the runtime's eyes.py: the eyes go
dark for 0.1 s every 1 to 4 s, timed by a small thread that only sleeps and
flips the pins, so it doesn't slow the control loop either.

If the runtime's blinking eyes are on (expression_features.eyes in
duck_config.json), skills.py stops them before taking the pins.

Try it on the Pi:  python eye_lights.py   (fades up and down, then off)
"""

import os
import random
import threading
import time

LEFT_EYE_GPIO = 24
RIGHT_EYE_GPIO = 23
PWM_HZ = 500  # fast enough not to flicker on camera much
# Brightness steps for + and -, in percent (the eye sees these as roughly even steps).
LEVELS = [5, 10, 20, 35, 50, 70, 100]
DEFAULT_LEVEL = 35
# Same blink timing as the runtime's eyes.py.
BLINK_SECONDS = 0.1
BLINK_EVERY = (1.0, 4.0)


class EyeLights:
    def __init__(self):
        self.on = False
        self.level = DEFAULT_LEVEL
        self.kind = None
        self._h = None
        self._leds = []
        self.blink = False  # the blinking animation
        self.blinks = 0  # counts blinks, so the web page can blink its model in step
        self._closed = False
        self._flash = None  # brightness while flashing for a photo
        self._flashing = False
        self.flashes = 0  # counts flashes, for the page
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        if os.environ.get("DUCK_SIM"):  # skills.py --sim: no GPIO, just remember the state
            self.kind = "sim"
            return
        try:
            import lgpio

            self._lg = lgpio
            self._h = lgpio.gpiochip_open(0)
            for pin in (LEFT_EYE_GPIO, RIGHT_EYE_GPIO):
                lgpio.gpio_claim_output(self._h, pin, 0)
            self.kind = "lgpio"
        except Exception as lg_err:  # noqa: BLE001
            self._h = None
            try:
                from gpiozero import PWMLED

                self._leds = [PWMLED(LEFT_EYE_GPIO, frequency=PWM_HZ), PWMLED(RIGHT_EYE_GPIO, frequency=PWM_HZ)]
                self.kind = "gpiozero"
            except Exception:  # noqa: BLE001
                try:
                    import board
                    import digitalio

                    for pin in (LEFT_EYE_GPIO, RIGHT_EYE_GPIO):
                        p = digitalio.DigitalInOut(getattr(board, f"D{pin}"))
                        p.direction = digitalio.Direction.OUTPUT
                        self._leds.append(p)
                    self.kind = "onoff"
                    print("Eyes: no PWM available (install python3-lgpio), so on/off only")
                except Exception as err:  # noqa: BLE001
                    raise RuntimeError(f"can't drive the eye LEDs: {lg_err}; {err}") from err
        self._apply()

    @property
    def dimmable(self):
        return self.kind in ("lgpio", "gpiozero", "sim")

    def _apply(self):
        with self._lock:
            self._apply_locked()

    def _apply_locked(self):
        duty = self.level if self.on and not self._closed else 0
        if self._flash is not None:
            duty = self._flash
        if self.kind == "lgpio":
            for pin in (LEFT_EYE_GPIO, RIGHT_EYE_GPIO):
                if duty >= 100:
                    self._lg.tx_pwm(self._h, pin, PWM_HZ, 0)  # stop PWM, then hold high
                    self._lg.gpio_write(self._h, pin, 1)
                elif duty <= 0:
                    self._lg.tx_pwm(self._h, pin, PWM_HZ, 0)
                    self._lg.gpio_write(self._h, pin, 0)
                else:
                    self._lg.tx_pwm(self._h, pin, PWM_HZ, duty)
        elif self.kind == "gpiozero":
            for led in self._leds:
                led.value = duty / 100
        elif self.kind == "onoff":
            for p in self._leds:
                p.value = duty > 0
        # "sim": nothing to drive

    def toggle(self):
        self.on = not self.on
        self._apply()

    def toggle_blink(self):
        """Blinking on/off. Turning it on also turns the eyes on."""
        self.blink = not self.blink
        if self.blink:
            if not self.on:
                self.on = True
                self._apply()
            if self._thread is None or not self._thread.is_alive():
                self._stop.clear()
                self._thread = threading.Thread(target=self._blinker, daemon=True)
                self._thread.start()
        else:
            self._stop.set()

    def _blinker(self):
        try:
            while not self._stop.wait(random.uniform(*BLINK_EVERY)):
                if not self.on:
                    continue
                self._closed = True
                self.blinks += 1
                self._apply()
                time.sleep(BLINK_SECONDS)
                self._closed = False
                self._apply()
        except Exception as err:  # noqa: BLE001
            print(f"Eyes: blinking stopped: {err}")
            self.blink = False
        finally:
            self._closed = False

    def flash(self, times=2, period=0.12):
        """Full-brightness blinks for a photo, then back as they were."""
        if self._flashing:
            return
        self._flashing = True

        def run():
            try:
                for i in range(2 * times):
                    self._flash = 0 if i % 2 else 100
                    self.flashes += i % 2 == 0
                    self._apply()
                    time.sleep(period)
            except Exception as err:  # noqa: BLE001
                print(f"Eyes: flash stopped: {err}")
            finally:
                self._flash = None
                self._flashing = False
                try:
                    self._apply()
                except Exception:  # noqa: BLE001
                    pass
        threading.Thread(target=run, daemon=True).start()

    def step(self, d):
        """d = +1 brighter, -1 dimmer. Turns the eyes on if they were off."""
        if not self.on:
            self.on = True
        else:
            i = min(range(len(LEVELS)), key=lambda k: abs(LEVELS[k] - self.level))
            self.level = LEVELS[max(0, min(len(LEVELS) - 1, i + d))]
        self._apply()

    def state(self):
        return {"on": self.on, "level": self.level, "dimmable": self.dimmable,
                "blink": self.blink, "blinks": self.blinks, "flashes": self.flashes}

    def close(self):
        self.on = False
        self.blink = False
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1)
        try:
            self._apply()
            if self.kind == "lgpio":
                for pin in (LEFT_EYE_GPIO, RIGHT_EYE_GPIO):
                    self._lg.gpio_free(self._h, pin)
                self._lg.gpiochip_close(self._h)
            elif self.kind != "sim":
                for p in self._leds:
                    (p.close if self.kind == "gpiozero" else p.deinit)()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    e = EyeLights()
    print("Eyes via", e.kind)
    try:
        e.toggle()
        e.toggle_blink()
        print("blinking for 3 s")
        time.sleep(3)
        e.toggle_blink()
        for d in [1] * 6 + [-1] * 6:
            e.step(d)
            print(f"brightness {e.level}%")
            time.sleep(0.5)
    finally:
        e.close()
