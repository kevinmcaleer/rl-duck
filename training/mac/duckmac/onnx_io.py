"""ONNX in and out, in the format the Pi runtime and the RunPod runs use.

Export: input "obs" (1, 101) float32, output "continuous_actions" (1, 14) =
tanh(mean of the policy on the normalized observation), opset 11, the same as
the Playground's tf2onnx export.

Import: reads a policy ONNX made by the Playground (or by this trainer) back
into an ActorCritic: the observation mean/std and the dense layers. The value
net isn't in the ONNX, so it starts fresh and the trainer warms it up first.
Every import is checked by running the ONNX and the rebuilt network on the
same random observations.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from .networks import ActorCritic, cpu_state


class _Exported(nn.Module):
    def __init__(self, net: ActorCritic) -> None:
        super().__init__()
        self.register_buffer("mean", net.obs_norm.mean32.detach().clone())
        self.register_buffer("std", net.obs_norm.std.detach().clone())
        self.policy = net.policy

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = (obs - self.mean) / self.std
        loc, _ = self.policy(x).chunk(2, dim=-1)
        return torch.tanh(loc)


def export_onnx(net: ActorCritic, path: str | Path) -> None:
    import copy

    module = _Exported(copy.deepcopy(net).cpu().float()).eval()
    example = torch.zeros(1, net.obs_size)
    kwargs = dict(input_names=["obs"], output_names=["continuous_actions"], opset_version=11)
    try:
        torch.onnx.export(module, (example,), str(path), dynamo=False, **kwargs)
    except TypeError:  # older torch without the dynamo switch
        torch.onnx.export(module, (example,), str(path), **kwargs)


def _initializers(model) -> dict[str, np.ndarray]:
    from onnx import numpy_helper

    out = {i.name: np.array(numpy_helper.to_array(i)) for i in model.graph.initializer}
    for node in model.graph.node:  # tf2onnx sometimes stores weights as Constant nodes
        if node.op_type == "Constant":
            for a in node.attribute:
                if a.name == "value":
                    out[node.output[0]] = np.array(numpy_helper.to_array(a.t))
    return out


def import_onnx(path: str | Path, net: ActorCritic) -> None:
    """Load an ONNX policy's normalizer and weights into net (in place)."""
    import onnx

    model = onnx.load(str(path))
    inits = _initializers(model)
    obs_size, act2 = net.obs_size, 2 * net.action_size

    # Observation normalization: the initializer a Sub node takes away is the
    # mean; the one a Div node divides by is the std (a Mul by 1/std also works).
    mean = std = None
    for node in model.graph.node:
        for name in node.input:
            v = inits.get(name)
            if v is None or v.size != obs_size:
                continue
            v = v.reshape(-1).astype(np.float64)
            if node.op_type == "Sub":
                mean = v
            elif node.op_type == "Div":
                std = v
            elif node.op_type == "Mul" and std is None:
                std = 1.0 / v
    if mean is None or std is None:
        raise ValueError(f"{path}: can't find the observation mean and std")

    # Dense layers in graph order: MatMul (or Gemm) weights, then the Add that
    # takes the MatMul's output, if any (tf2onnx folds away all-zero biases).
    consumers: dict[str, list] = {}
    for node in model.graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)
    kernels, biases = [], []
    for node in model.graph.node:
        if node.op_type not in ("MatMul", "Gemm"):
            continue
        w = next((inits[n] for n in node.input if n in inits and inits[n].ndim == 2), None)
        if w is None:
            continue
        if node.op_type == "Gemm" and any(a.name == "transB" and a.i == 1 for a in node.attribute):
            w = w.T
        bias = np.zeros(w.shape[1], np.float32)
        if node.op_type == "Gemm" and len(node.input) > 2:
            bias = inits[node.input[2]].reshape(-1)
        else:
            for nxt in consumers.get(node.output[0], []):
                if nxt.op_type in ("Add", "BiasAdd"):
                    b = next((inits[n] for n in nxt.input if n in inits), None)
                    if b is not None and b.size == w.shape[1]:
                        bias = b.reshape(-1)
        kernels.append(w)
        biases.append(bias)
    linears = [m for m in net.policy if isinstance(m, nn.Linear)]
    if len(kernels) != len(linears) or len(biases) != len(linears):
        raise ValueError(
            f"{path}: found {len(kernels)} layers, expected {len(linears)} "
            f"(policy {[l.in_features for l in linears]} -> {act2})"
        )
    with torch.no_grad():
        for lin, w, b in zip(linears, kernels, biases):
            if tuple(w.shape) != (lin.in_features, lin.out_features):
                raise ValueError(f"{path}: layer shape {w.shape} doesn't fit {lin}")
            lin.weight.copy_(torch.as_tensor(w.T))
            lin.bias.copy_(torch.as_tensor(b))
    net.obs_norm.set(mean, std)
    check_onnx(path, net)


def check_onnx(path: str | Path, net: ActorCritic, tol: float = 1e-4) -> float:
    """Largest difference between the ONNX file and net on random observations."""
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    rng = np.random.default_rng(0)
    mean = net.obs_norm.mean32.cpu().numpy()
    std = net.obs_norm.std.cpu().numpy()
    worst = 0.0
    ref = ActorCritic(net.obs_size, net.priv_size, net.action_size)
    ref.load_state_dict(cpu_state(net))
    for _ in range(8):
        obs = (mean + std * rng.standard_normal(net.obs_size)).astype(np.float32)[None]
        a_onnx = sess.run(None, {name: obs})[0]
        with torch.no_grad():
            a_net = ref.deterministic(torch.as_tensor(obs)).numpy()
        worst = max(worst, float(np.abs(a_onnx - a_net).max()))
    if worst > tol:
        raise ValueError(f"{path}: rebuilt policy differs from the ONNX by {worst:.2e}")
    return worst
