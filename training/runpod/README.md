# Training on a RunPod GPU

Open_Duck_Playground trains with JAX on MuJoCo MJX, which needs an NVIDIA GPU
with CUDA. These two scripts turn a fresh RunPod pod into a training box.

No GPU? `training/mac` trains the same policy on a Mac's CPU (slower, but free).

## 1. Create the pod (in the RunPod web console)

1. **Storage → Network Volume → New**: 50 GB, in a region that has RTX 4090s.
   Checkpoints, the uv cache and the JAX compile cache live here, so they survive
   stopping the pod.
2. **Pods → Deploy**: pick **RTX 4090** (or L40S), attach the volume (mounted at
   `/workspace`), and choose a template with Ubuntu and CUDA 12, such as
   *RunPod PyTorch*. Expose HTTP port **6006** for TensorBoard.
3. Open the pod's **Web Terminal**, or SSH in using the command from **Connect**.

## 2. Set it up (once per volume)

```bash
curl -fsSL https://raw.githubusercontent.com/kevinmcaleer/rl-duck/main/training/runpod/setup.sh | bash
```

This checks the GPU and driver, installs uv and the system libraries, clones
Open_Duck_Playground and rl-duck into `/workspace`, runs `uv sync` (JAX with
CUDA 12, MuJoCo, Brax, TensorFlow for the ONNX export) and checks that JAX sees
the GPU. It is safe to run again on a new pod with the same volume.

## 3. Train

```bash
bash /workspace/rl-duck/training/runpod/train.sh walk_baseline
bash /workspace/rl-duck/training/runpod/train.sh --tensorboard
```

`train.sh <run_name> [env] [task] [num_timesteps]` defaults to the `joystick`
env, the `flat_terrain_backlash` task and 300M steps. It runs inside tmux, so
closing the terminal doesn't stop it (`tmux attach -t walk_baseline` to watch,
Ctrl-b d to leave). Running it again with the same name resumes from the newest
checkpoint.

TensorBoard: **Connect → HTTP 6006**. Watch `eval/episode_reward`.

## 4. Get the policy

Each checkpoint writes `/workspace/checkpoints/<run>/<date>_<step>.onnx`. From
your Mac:

```bash
scp -P <port> root@<pod-ip>:/workspace/checkpoints/walk_baseline/<file>.onnx .
uv run playground/open_duck_mini_v2/mujoco_infer.py -o <file>.onnx   # in your local Playground clone
scp <file>.onnx bdx01:~/Open_Duck_Mini_Runtime/scripts/
```

## 5. Stop paying

**Stop** the pod when a run finishes (GPU billing stops; the network volume
costs a little per GB each month). **Terminate** it when you're done for good.

## Duck-specific changes (milestone M1)

`training/duck_changes/apply.py` edits the Playground clone for this duck:
head commands applied in training (as the Pi does), trunk mass matched to the
weighed robot (2.1846 kg), and wider COM and kp randomization. Apply once per
clone, then train as usual:

```bash
python3 /workspace/rl-duck/training/duck_changes/apply.py /workspace/Open_Duck_Playground
bash /workspace/rl-duck/training/runpod/train.sh walk_m1
```
