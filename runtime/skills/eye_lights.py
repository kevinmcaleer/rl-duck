"""Eye LEDs on/off with brightness, for skills.py (web page and terminal).

The eyes are the two LEDs the runtime's eyes.py drives: left GPIO24, right
GPIO23 (BCM). Those pins have no hardware PWM, so dimming uses lgpio's PWM,
which is timed by lgpio's own C thread: it costs the control loop nothing and
doesn't touch the ear servos' hardware PWM on GPIO12/13. Without lgpio it
tries gpiozero's PWMLED, and as a last resort plain on/off.

If the runtime's blinking eyes are on (expression_features.eyes in
duck_config.json), skills.py stops them before taking the pins.

Try it on the Pi:  python eye_lights.py   (fades up and down, then off)
"""

import os
import time

LEFT_EYE_GPIO = 24
RIGHT_EYE_GPIO = 23
PWM_HZ = 500  # fast enough not to flicker on camera much
# Brightness steps for + and -, in percent (the eye sees these as roughly even steps).
LEVELS = [5, 10, 20, 35, 50, 70, 100]
DEFAULT_LEVEL = 35


class EyeLights:
    def __init__(self):
        self.on = False
        self.level = DEFAULT_LEVEL
        self.kind = None
        self._h = None
        self._leds = []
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
        duty = self.level if self.on else 0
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

    def step(self, d):
        """d = +1 brighter, -1 dimmer. Turns the eyes on if they were off."""
        if not self.on:
            self.on = True
        else:
            i = min(range(len(LEVELS)), key=lambda k: abs(LEVELS[k] - self.level))
            self.level = LEVELS[max(0, min(len(LEVELS) - 1, i + d))]
        self._apply()

    def state(self):
        return {"on": self.on, "level": self.level, "dimmable": self.dimmable}

    def close(self):
        self.on = False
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
        for d in [1] * 6 + [-1] * 6:
            e.step(d)
            print(f"brightness {e.level}%")
            time.sleep(0.5)
    finally:
        e.close()
