# duckgym: train the duck on a Mac

Open_Duck_Playground trains with JAX on MuJoCo MJX, which needs an NVIDIA GPU
(see `../runpod`). duckgym trains the same walking policy on a Mac's CPU
instead: plain MuJoCo (the C engine) steps many ducks in parallel threads, and a
small PyTorch PPO learns from them. It's slower than a 4090, but it runs
overnight on a Mac mini without a GPU or a cloud bill.

The ONNX it writes has the same contract as upstream's `BEST_WALK_ONNX_2.onnx`:
`obs` [1, 101] float32 in, `continuous_actions` [1, 14] out, opset 11, IR
version 6. Copy it to the Pi and run the stock runtime unchanged.

## Set up (once)

```bash
cd rl-duck
bash training/mac/setup.sh
```

This installs [uv](https://docs.astral.sh/uv/), clones Open_Duck_Playground
next to rl-duck (only its MuJoCo model and reference gaits are used), creates
`training/mac/.venv`, and checks that upstream's pretrained policy walks in the
ported environment.

## Use

Run these from `training/mac`:

```bash
uv run python -m duckgym bench                    # steps/s on this Mac, and hours per 150M steps
caffeinate -dims uv run python -m duckgym train walk_m1 --preset m1
uv run tensorboard --logdir runs                  # http://localhost:6006
```

- **Stopping and resuming:** Ctrl-C saves a checkpoint and stops. Run the same
  `train` command again to resume from the newest checkpoint; the run's
  `config.json` is reused.
- **Checkpoints:** saved every 10 minutes to `runs/<name>/checkpoints/`. Each
  `.pt` has a matching `.onnx`. `best.onnx` is the one with the highest recent
  episode return.
- **Sleep:** `caffeinate -dims` keeps the Mac awake. On a MacBook, stay on mains
  power.
- **Running headless:** on a Mac mini over SSH, run it inside `tmux`.

### Presets

| Preset | What it is |
|---|---|
| `upstream` | Upstream's joystick env and PPO settings, on `flat_terrain_backlash` |
| `m1` | `upstream` plus the M1 duck changes from `training/duck_changes`: head commands move the head as on the Pi, trunk mass from the weighed duck (2.1846 kg total), and COM x ±8 cm and kp ×0.8–1.2 randomization |
| `standing` | No walking commands, no imitation, no pushes. A quick check that learning works (20M steps) |

Override with `--steps 300e6`, `--envs 2048`, `--threads 10` or
`--task flat_terrain`. To change anything else, edit the run's
`runs/<name>/config.json` before starting it.

### Check a policy

```bash
uv run python -m duckgym eval runs/walk_m1/checkpoints/best.onnx baselines/BEST_WALK_ONNX_2.onnx
uv run python -m duckgym eval best.onnx --noise --randomize --pushes   # harder
mjpython -m duckgym view runs/walk_m1/checkpoints/best.onnx            # arrows, Q/E to turn, space to stop
```

`eval` drives every policy with the same fixed commands (stand, forward, back,
left, right, turn left and right) and reports the measured speeds and falls,
so you can compare yours with upstream's on equal terms. `view` needs
`mjpython`, which MuJoCo installs, on macOS.

### Put it on the duck

```bash
scp runs/walk_m1/checkpoints/best.onnx bdx01:~/Open_Duck_Mini_Runtime/scripts/
# on the Pi, as usual:
python v2_rl_walk_mujoco.py --onnx_model_path best.onnx
```

Start with the duck on a stand.

## How it works

| Part | File |
|---|---|
| Environment: a port of upstream's `joystick.py` (same observation, action, rewards, noise, delays, pushes, reference gaits and resets) | `duckgym/env.py` |
| Settings and presets | `duckgym/config.py` |
| PPO: running observation normalization, tanh-Gaussian policy (101→512→256→128→14, swish), critic on the 212-float privileged observation, GAE | `duckgym/ppo.py` |
| ONNX export, built node by node so PyTorch exporter changes can't break it | `duckgym/export.py` |
| `eval` and `view` | `duckgym/evaluate.py`, `duckgym/view.py` |

Each worker thread steps its share of ducks with `mj_step(nstep=10)`, which
releases Python's GIL, so the threads run on separate cores. By default there
is one thread per performance core.

### Checked so far

On a 2-vCPU Linux box rather than a Mac:

- **Port parity:** upstream's `BEST_WALK_ONNX_2.onnx` walks in this
  environment. It tracks forward, turn and stand commands, scoring about 0.53
  reward per step (the ceiling is about 0.6).
- **Export:** the exported ONNX matches the PyTorch policy to about 1e-7, and
  passes the contract checks (input and output names and shapes, opset 11,
  IR 6).
- **Pipeline:** train, resume and export all run end to end, and the reward
  rises. Mac speed and a full walking run still need to be done on the Mac.

## Upstream quirks, kept on purpose

These are replicated so a policy trained here sees exactly what an upstream
policy sees. Some are worth fixing deliberately later, but that should be a
choice, not an accident of the port.

- **Accelerometer bias:** the training env's `+1.3` on accelerometer x is
  discarded (`.at[].set()` without assignment), so training has no bias.
  `accelerometer_x_bias` defaults to 0.0 to match.
- **Action history is one step older than on the Pi:** upstream builds the
  observation before shifting its action history, so the policy sees the actions
  from 2, 3 and 4 steps back. The runtime gives 1, 2 and 3.
  `match_runtime_action_history: true` trains with the runtime's version.
- **Delays:** `randint(0, 3)` excludes 3, so action delays are 0–2 steps.
- **Joint noise:** joint-position noise uses leg indices on the 14-joint array,
  so it lands on the neck, head and right hip yaw, and the rest of the right
  leg gets none.
- **Reward clipping:** the total reward is clipped at zero from below.

### One difference, on purpose

Upstream's `randomize.py` uses hard-coded ids:

- body 1 for the torso, which in this model is the massless `base` body, not
  `trunk_assembly`;
- geom 0 for the floor, which is not the floor.

This has two effects upstream:

- **COM offset does nothing.** It moves the centre of mass of a body that has no
  mass, so the COM randomization never reached the trunk. That includes M1's
  ±8 cm.
- **Torso mass offset lands on `base`.** The ±0.1 kg goes onto `base`, which is
  rigidly attached to the trunk, so it still acts roughly as extra trunk mass.
  Because `base` starts at 0 kg, the offset can make its mass negative.

duckgym looks these ids up by name, so the trunk and the floor really are
randomized.

That makes `m1` harder than upstream. If training struggles, set `com_offset`
back to `[0.05, 0.05, 0.05]` in the run's `config.json`.
