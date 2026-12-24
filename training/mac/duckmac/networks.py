"""Policy and value networks, observation normalizer and tanh-Gaussian, as Brax PPO.

Brax's make_ppo_networks with the settings the Playground runner uses for the
duck: MLPs (512, 256, 128) with swish, lecun_uniform kernels, zero biases;
the policy outputs 2 x 14 numbers (mean and pre-softplus scale) of a Gaussian
squashed by tanh; the value net reads the privileged observation; both read
observations normalized by running mean and std.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

HIDDEN = (512, 256, 128)
MIN_STD = 0.001


def mlp(n_in: int, n_out: int, hidden=HIDDEN) -> nn.Sequential:
    layers: list[nn.Module] = []
    sizes = [n_in, *hidden, n_out]
    for i in range(len(sizes) - 1):
        lin = nn.Linear(sizes[i], sizes[i + 1])
        bound = math.sqrt(3.0 / sizes[i])  # lecun_uniform
        nn.init.uniform_(lin.weight, -bound, bound)
        nn.init.zeros_(lin.bias)
        layers.append(lin)
        if i < len(sizes) - 2:
            layers.append(nn.SiLU())
    return nn.Sequential(*layers)


class Normalizer(nn.Module):
    """Running mean and std over every observation seen (Brax running_statistics)."""

    def __init__(self, size: int) -> None:
        super().__init__()
        # Running sums in float64 NumPy (MPS has no float64); float32 copies for use.
        self.count = 0.0
        self.mean = np.zeros(size)
        self.summed_var = np.zeros(size)
        self.register_buffer("std", torch.ones(size, dtype=torch.float32))
        self.register_buffer("mean32", torch.zeros(size, dtype=torch.float32))

    def get_extra_state(self):
        return {"count": self.count, "mean": self.mean.copy(), "summed_var": self.summed_var.copy()}

    def set_extra_state(self, state) -> None:
        self.count = float(state["count"])
        self.mean = np.array(state["mean"], dtype=np.float64)
        self.summed_var = np.array(state["summed_var"], dtype=np.float64)

    @torch.no_grad()
    def update(self, x) -> None:
        x = np.asarray(x, dtype=np.float64).reshape(-1, self.mean.shape[0])
        new_count = self.count + x.shape[0]
        diff = x - self.mean
        new_mean = self.mean + diff.sum(0) / new_count
        self.summed_var = self.summed_var + (diff * (x - new_mean)).sum(0)
        self.mean, self.count = new_mean, new_count
        self._publish()

    @torch.no_grad()
    def set(self, mean, std, count: float = 1e8) -> None:
        self.mean = np.asarray(mean, dtype=np.float64).copy()
        std = np.asarray(std, dtype=np.float64)
        self.count = float(count)
        self.summed_var = std * std * count
        self._publish()

    def _publish(self) -> None:
        std = np.sqrt(np.clip(self.summed_var / max(self.count, 1e-12), 0.0, None))
        self.std.copy_(torch.as_tensor(np.clip(std, 1e-6, 1e6), dtype=torch.float32))
        self.mean32.copy_(torch.as_tensor(self.mean, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean32) / self.std


class ActorCritic(nn.Module):
    def __init__(self, obs_size: int, priv_size: int, action_size: int) -> None:
        super().__init__()
        self.obs_size, self.priv_size, self.action_size = obs_size, priv_size, action_size
        self.obs_norm = Normalizer(obs_size)
        self.priv_norm = Normalizer(priv_size)
        self.policy = mlp(obs_size, 2 * action_size)
        self.value = mlp(priv_size, 1)

    def dist_params(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.policy(self.obs_norm(obs))
        loc, scale = out.chunk(2, dim=-1)
        return loc, nn.functional.softplus(scale) + MIN_STD

    def values(self, priv: torch.Tensor) -> torch.Tensor:
        return self.value(self.priv_norm(priv)).squeeze(-1)

    def deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        """What the duck runs: tanh of the mean (the ONNX graph)."""
        loc, _ = self.policy(self.obs_norm(obs)).chunk(2, dim=-1)
        return torch.tanh(loc)


def cpu_state(net: nn.Module) -> dict:
    """state_dict copied to the CPU (tensors) or deep-copied (normalizer sums)."""
    import copy

    return {k: v.detach().to("cpu", copy=True) if torch.is_tensor(v) else copy.deepcopy(v)
            for k, v in net.state_dict().items()}


# ----------------------------------------------------------- tanh-Gaussian
LOG_2 = math.log(2.0)
HALF_LOG_2PI = 0.5 * math.log(2 * math.pi)


def tanh_log_det(x: torch.Tensor) -> torch.Tensor:
    """log |d tanh(x) / dx|, stable (as Brax's TanhBijector)."""
    return 2.0 * (LOG_2 - x - nn.functional.softplus(-2.0 * x))


def log_prob(loc: torch.Tensor, scale: torch.Tensor, raw: torch.Tensor) -> torch.Tensor:
    """Log-probability of tanh(raw) when raw ~ N(loc, scale), summed over actions."""
    z = (raw - loc) / scale
    lp = -0.5 * z * z - torch.log(scale) - HALF_LOG_2PI
    return (lp - tanh_log_det(raw)).sum(-1)


def entropy(loc: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Brax's estimate: Gaussian entropy plus the tanh log-det at one sample."""
    ent = 0.5 + HALF_LOG_2PI + torch.log(scale)
    sample = loc + scale * torch.randn_like(loc)
    return (ent + tanh_log_det(sample)).sum(-1)
