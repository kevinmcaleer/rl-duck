# Gamepad fix for Open_Duck_Mini_Runtime

The runtime's `xbox_controller.py` has its button and axis numbers fixed to
the Bluetooth `xpadneo` driver. A pad that reports itself as
"Xbox 360 Controller" (the kernel's standard `xpad` driver: USB, the Xbox
wireless adapter and many third-party pads) numbers them differently:

| | xpad | xpadneo (upstream) |
|---|---|---|
| A B X Y | 0 1 2 3 | 0 1 3 4 |
| LB RB | 4 5 | 6 7 |
| right stick x / y | axes 3 / 4 | axes 2 / 3 |
| left / right trigger | axes 2 / 5 | axes 5 / 4 |

With `xpad`, Y acted as X (projector), so head mode never switched on, and
turning sat on a trigger.

This drop-in picks the layout from the controller's name, and you can force
it with `DUCK_PAD_LAYOUT=xpad` or `DUCK_PAD_LAYOUT=xpadneo`. It prints the
layout at start and "Head mode" / "Walk mode" when Y is pressed.

It also sends neck pitch: in head mode the right stick up/down moves the
neck (upstream always sent 0). Policies trained with
`training/duck_changes/apply.py` learned to balance with it; older
policies such as BEST_WALK_ONNX_2 did not.

## Install (on the Pi)

```
cd ~/rl-duck && git pull
./runtime/gamepad/install.sh
```

## Controls in the walk script

- Y: toggle walk mode / head mode
- Walk mode: left stick walks, right stick left/right turns
- Head mode: left stick up/down = head pitch, left/right = head yaw;
  right stick left/right = head roll, up/down = neck pitch
- A pause, B sound, X projector, LB faster gait, d-pad up/down gait
  frequency, triggers antennas
