"""duckmac: train Open Duck Mini policies on a Mac (Apple silicon), no cloud GPU.

MuJoCo's batch stepper (mujoco.batch, MuJoCo 4.2+) runs thousands of ducks on
the CPU cores; a PyTorch PPO that copies the Brax settings the RunPod runs use
learns on the Mac's GPU (MPS). Policies come out as the same 101-in, 14-out
ONNX files the Pi runtime loads.
"""
