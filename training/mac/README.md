# Training the duck on a Mac (no RunPod)

`duckmac` trains the same duck skills as the RunPod setup, on an Apple silicon
Mac:

- **Physics on the CPU cores.** MuJoCo 4.2's batch stepper
  (`mujoco.batch`) runs 8192 ducks at once across all cores, with the same
  Open_Duck_Playground model, timestep and control rate.
- **Learning on the Mac's GPU.** A PyTorch copy of the Brax PPO settings the
  RunPod runs use (same networks, normalizer, loss, learning rate and batch
  layout) runs on MPS.
- **Same ONNX out.** Policies are saved as `<date>_<step>.onnx`: input `obs`
  (1 × 101), output `continuous_actions` (1 × 14), opset 11. They drop into
  `runtime/skills/skills.py` exactly like the RunPod ones.
- **Carry on from any policy.** `--from` takes a RunPod ONNX (walk_m6b,
  posture_m2, ...), a run name or a `.pt` checkpoint.

JAX doesn't run the Playground on Apple's GPU (jax-metal has had no
development since late 2025), so the duck envs are rewritten in NumPy. They
were checked step by step against the JAX envs: with the same starting state
and actions, observations and every reward term agree to a few percent over
the first steps; small differences then grow because MJX and MuJoCo's C
engine solve contacts slightly differently.

## Setup (once)

```bash
cd rl-duck
bash training/mac/setup.sh
```

This clones `Open_Duck_Playground` next to `rl-duck` (only its model files and
reference gait are read; no JAX is installed), installs
[uv](https://docs.astral.sh/uv/) if needed and makes `training/mac/.venv`.
Set `DUCK_PLAYGROUND=/path` if your Playground clone lives elsewhere.

All commands below run from `training/mac`.

## How fast is my Mac?

```bash
uv run python -m duckmac.bench
```

Prints steps per second for a few physics thread counts and the learner time
on CPU and MPS, then estimates a 300M-step walk run. If fewer threads than
cores wins (Apple chips mix performance and efficiency cores), pass that to
`--threads` when training.

## Train

```bash
uv run python -m duckmac.train --env walk --run walk_mac1                      # 300M steps
uv run python -m duckmac.train --env walk_m6 --run walk_m6c --from ~/duck-policies/walk_m6b.onnx --steps 100M
uv run python -m duckmac.train --env getup --run getup_mac --steps 300M
```

- Output goes to `checkpoints/<run>/` (change with `--out`): an `.onnx` and a
  `.pt` at 15 points through the run, `progress.csv` (return, fall rate,
  speed, every reward term) and `config.json`.
- Run the same command again to carry on after a stop (Ctrl-C, sleep,
  reboot): it continues from the newest `.pt` in the run folder.
- `--from` an `.onnx` loads the policy and its observation normalizer; the
  value net isn't in the ONNX, so it learns alone for 20 iterations first.
- Change env settings with `--set`, e.g.
  `--set push.enable=False reward_scales.alive=10 episode_length=500`, and PPO
  settings with `--ppo`, e.g. `--ppo learning_rate=1e-4`.
- Keep the Mac awake for long runs: `caffeinate -i uv run python -m duckmac.train ...`

### Skills (`--env`)

| env | RunPod name | what it learns | notes |
| --- | --- | --- | --- |
| `walk` | joystick + M1 | walk to a joystick command | walk_m1 |
| `walk_m6` | joystick + M1 + M6 | walk through shoves, pitch/roll kicks, bad foot switches | walk_m6b |
| `rough` | rough | walk on bumps, slopes and small steps | walk_m9; same ground as make_terrain.py |
| `bigstep` | bigstep | bigger steps | needs the bigstep reference: `--set reference=/path/polynomial_coefficients_bigstep.pkl` (make it with `training/bigstep/make_refs.sh`) |
| `posture` | posture | crouch, stand tall, head | posture_m2 |
| `stand` | stand | stand through hard shoves | stand_m7 |
| `sit` | sit | sit, soles forward | action scale 1.0 |
| `getup` | getup | get up from sitting / fallen | action scale 1.0 |
| `rollover` | rollover | roll off its back | action scale 1.0 |
| `getup_gentle` | (new) | get up from any position, its back too, without thrashing | action scale 1.0; see below |
| `safefall` | safefall | fall without hitting the head | action scale 1.0 |
| `express` | express | sway / twist / head gestures | |
| `lookat` | lookat | point the head at a target | head actions x1.5 |
| `oneleg` | oneleg | lift one foot | action scale 0.5 |
| `jump` | jump | hop | action scale 1.0 |

The rl-duck changes the RunPod runs used are built in: the head commands move
the head in training (M1), the trunk weighs what the real duck weighs (M1),
wider kp and COM randomization (M1), and for `walk_m6`/`rough`/`bigstep` the
M6 shoves. Two small differences from the Brax setup, both for robustness:
physics randomization is drawn again for every episode (Brax draws it once
per duck slot), and a duck that falls starts a fresh random episode (Brax
restarts it from a cached first state).

## Check and watch a policy

```bash
uv run python -m duckmac.evaluate --env walk_m6 ~/duck-policies/walk_m6b.onnx checkpoints/walk_m6c/*.onnx
uv run mjpython -m duckmac.play --env walk checkpoints/walk_mac1/<file>.onnx --command 0.1 0 0 0 0 0 0
```

`evaluate` runs each policy on 256 ducks for 20 s with random commands and
shoves and prints the share that fell plus the reward terms. Use it on a
RunPod policy first: if it walks here, the Mac sim and the RunPod sim agree
for that skill. `play` opens the MuJoCo viewer (on macOS it must be started
with `mjpython`).

## Gentle get-up

`getup_gentle` is one policy for every way the duck can land: sitting, face
down, on its back, on a side, crouched. It keeps the old get-up's rewards,
adds one for being off its back (so no hand-over to roll-over), and charges for
what made getup_m4b look contorted and pull a lot of current:

| cost | what it stops |
|---|---|
| `near_limit` | joints jammed within 0.15 rad of their end stops |
| `hip_yaw_roll` | splayed or twisted legs |
| `asymmetry` | legs not mirroring each other, once mostly upright |
| `torques`, `peak_torque` | high current, and any servo above 1.5 Nm (stall is ~3.35) |
| `joint_vel`, `action_rate` | fast, jerky joints |
| `head_move`, `head_contact` | moving the neck and head, or hitting the floor with them |

The costs fade in over the first 25M steps (`--set penalty_ramp_steps=...`),
so it first finds a way up and then learns to do it nicely. Episodes are 12 s.
The knees may bend to 1.75 rad (100 degrees; `--set knee_limit=...`, 0 keeps
the model's 90): Kev's duck reaches about 104 degrees each way, so that keeps
4 degrees off the real end stops.

```bash
caffeinate -i uv run python -m duckmac.train --env getup_gentle --run getup_gentle1 --steps 300M
# or keep what getup_m4b already knows:
caffeinate -i uv run python -m duckmac.train --env getup_gentle --run getup_gentle1b \
    --from ~/duck-policies/getup_m4b.onnx --steps 150M
```

Score it against what the duck runs now:

```bash
uv run python -m duckmac.getup_eval ~/duck-policies/getup_m4b.onnx --rollover ~/duck-policies/rollover_m5.onnx
uv run python -m duckmac.getup_eval checkpoints/getup_gentle1/*.onnx
```

Per start position it prints the share that stood up, the median time, and
how gently: seconds with the head on the floor, peak servo torque, summed
torque (a stand-in for battery current), seconds near an end stop and the
fastest joint speed. Watch one with
`uv run mjpython -m duckmac.play --env getup_gentle checkpoints/getup_gentle1/<file>.onnx`.

On the Pi, save it as `~/policies/getup_gentle_<run>.onnx`. `duck_skills.sh`
picks the newest `getup_*.onnx`, and skills.py sees the `getup_gentle` name:
it skips roll-over and allows 12 s before calling a get-up failed
(`--recovery_timeout`). To go back, `GETUP=~/policies/getup_m4b.onnx duck-skills`.

## Then to the duck

Copy the newest `.onnx` to the Pi as before (see the runtime notes), e.g.

```bash
scp checkpoints/walk_mac1/<newest>.onnx kev@bdx01:~/policies/walk_mac1.onnx
```
