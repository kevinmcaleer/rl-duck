"""PPO, a PyTorch copy of brax.training.agents.ppo with the Playground's duck settings.

One iteration: every duck takes unroll_length steps (CPU physics, policy on
the CPU), the observation normalizer takes in the new observations, then
num_updates_per_batch passes over the data, each split into num_minibatches
groups of whole duck trajectories. As in Brax, the GAE targets are worked out
per minibatch with the current value net, advantages are normalized per
minibatch, and a step that ended by the time limit doesn't bootstrap.
"""

from __future__ import annotations

import csv
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from .networks import ActorCritic, cpu_state, entropy, log_prob
from .onnx_io import export_onnx


@dataclass
class PPOConfig:
    num_timesteps: int = 300_000_000
    num_envs: int = 8192
    unroll_length: int = 20
    batch_size: int = 256  # trajectories per minibatch
    num_minibatches: int = 32
    num_updates_per_batch: int = 4
    discounting: float = 0.97
    gae_lambda: float = 0.95
    learning_rate: float = 3e-4
    entropy_cost: float = 0.005
    clipping_epsilon: float = 0.2
    max_grad_norm: float = 1.0
    num_checkpoints: int = 15  # ONNX files over the run, as Brax num_evals
    critic_warmup_iters: int = 0  # value-only updates first (after an ONNX import)
    seed: int = 0


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def gae(rewards, values, bootstrap, termination, truncation, discount, lam):
    """Brax compute_gae on [B, T] tensors. Returns (value targets, advantages)."""
    trunc_mask = 1.0 - truncation
    not_term = 1.0 - termination
    values_next = torch.cat([values[:, 1:], bootstrap[:, None]], dim=1)
    deltas = (rewards + discount * not_term * values_next - values) * trunc_mask
    acc = torch.zeros_like(bootstrap)
    vs_minus_v = torch.zeros_like(values)
    for t in range(values.shape[1] - 1, -1, -1):
        acc = deltas[:, t] + discount * not_term[:, t] * trunc_mask[:, t] * lam * acc
        vs_minus_v[:, t] = acc
    vs = vs_minus_v + values
    vs_next = torch.cat([vs[:, 1:], bootstrap[:, None]], dim=1)
    adv = (rewards + discount * not_term * vs_next - values) * trunc_mask
    return vs.detach(), adv.detach()


class Trainer:
    def __init__(
        self,
        env,
        cfg: PPOConfig,
        out_dir: Path,
        device: str = "auto",
        net: Optional[ActorCritic] = None,
        start_step: int = 0,
        optimizer_state: Optional[dict] = None,
        env_name: str = "",
        env_config: Optional[dict] = None,
    ) -> None:
        self.env, self.cfg = env, cfg
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.device = pick_device(device)
        torch.manual_seed(cfg.seed)
        obs, priv = env.observe_all()
        self.obs, self.priv = obs, priv
        self.net = net or ActorCritic(obs.shape[1], priv.shape[1], env.action_size)
        self.net.to(self.device)
        self.actor = ActorCritic(obs.shape[1], priv.shape[1], env.action_size)  # CPU copy
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg.learning_rate)
        if optimizer_state:
            self.opt.load_state_dict(optimizer_state)
        self.step = start_step
        self.env_name, self.env_config = env_name, env_config or {}
        self.log_path = self.out / "progress.csv"
        self._log_header = not self.log_path.exists()
        torch.set_num_threads(max(1, torch.get_num_threads()))

    # ------------------------------------------------------------- rollout
    def _sync_actor(self) -> None:
        self.actor.load_state_dict(cpu_state(self.net))

    @torch.no_grad()
    def rollout(self):
        c, env = self.cfg, self.env
        T, N = c.unroll_length, env.n
        obs_buf = np.zeros((T, N, self.obs.shape[1]), np.float32)
        priv_buf = np.zeros((T + 1, N, self.priv.shape[1]), np.float32)
        raw_buf = np.zeros((T, N, env.action_size), np.float32)
        logp_buf = np.zeros((T, N), np.float32)
        rew_buf = np.zeros((T, N), np.float32)
        done_buf = np.zeros((T, N), np.float32)
        trunc_buf = np.zeros((T, N), np.float32)
        episodes = {"return": [], "length": [], "fell": []}
        terms: dict[str, float] = {}
        t_env = 0.0
        for t in range(T):
            obs_buf[t], priv_buf[t] = self.obs, self.priv
            o = torch.from_numpy(self.obs)
            loc, scale = self.actor.dist_params(o)
            raw = loc + scale * torch.randn_like(loc)
            logp_buf[t] = log_prob(loc, scale, raw).numpy()
            raw_buf[t] = raw.numpy()
            t0 = time.perf_counter()
            self.obs, self.priv, r, d, tr, info = env.step(torch.tanh(raw).numpy())
            t_env += time.perf_counter() - t0
            rew_buf[t], done_buf[t], trunc_buf[t] = r, d, tr
            for k, v in info["reward_terms"].items():
                terms[k] = terms.get(k, 0.0) + v / T
            if "episode_return" in info:
                episodes["return"].extend(info["episode_return"].tolist())
                episodes["length"].extend(info["episode_length"].tolist())
                episodes["fell"].extend(info["episode_fell"].tolist())
        priv_buf[T] = self.priv
        data = dict(obs=obs_buf, priv=priv_buf, raw=raw_buf, logp=logp_buf, rew=rew_buf,
                    done=done_buf, trunc=trunc_buf)
        return data, episodes, terms, t_env

    # -------------------------------------------------------------- update
    def update(self, data, critic_only: bool = False) -> dict[str, float]:
        c, dev = self.cfg, self.device
        # [T, N, ...] -> [N, T, ...] on the learner device
        tens = {k: torch.from_numpy(np.ascontiguousarray(np.swapaxes(v, 0, 1))).to(dev)
                for k, v in data.items()}
        N = tens["obs"].shape[0]
        self.net.obs_norm.update(data["obs"])
        self.net.priv_norm.update(data["priv"][:-1])
        mb = max(1, N // c.num_minibatches)
        stats = {"policy_loss": 0.0, "v_loss": 0.0, "entropy_loss": 0.0}  # tensors once summed
        count = 0
        for _ in range(c.num_updates_per_batch):
            perm = torch.randperm(N, device=dev)
            for i in range(0, N - mb + 1, mb):
                ids = perm[i : i + mb]
                loss, parts = self._loss({k: v[ids] for k, v in tens.items()}, critic_only)
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), c.max_grad_norm)
                self.opt.step()
                for k in stats:
                    stats[k] = stats[k] + parts[k]
                count += 1
        # one device sync per update, not one per minibatch
        return {k: float(v) / max(count, 1) for k, v in stats.items()}

    def _loss(self, b, critic_only: bool):
        c = self.cfg
        B, T = b["rew"].shape
        values = self.net.values(b["priv"][:, :-1].reshape(B * T, -1)).reshape(B, T)
        bootstrap = self.net.values(b["priv"][:, -1])
        trunc = b["trunc"]
        term = b["done"] * (1.0 - trunc)
        vs, adv = gae(b["rew"], values.detach(), bootstrap.detach(), term, trunc,
                      c.discounting, c.gae_lambda)
        v_loss = torch.mean((vs - values) ** 2) * 0.5 * 0.5
        if critic_only:
            return v_loss, {"policy_loss": 0.0, "v_loss": v_loss.detach(), "entropy_loss": 0.0}
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        loc, scale = self.net.dist_params(b["obs"].reshape(B * T, -1))
        logp = log_prob(loc, scale, b["raw"].reshape(B * T, -1)).reshape(B, T)
        rho = torch.exp(logp - b["logp"])
        s1 = rho * adv
        s2 = torch.clamp(rho, 1 - c.clipping_epsilon, 1 + c.clipping_epsilon) * adv
        policy_loss = -torch.mean(torch.minimum(s1, s2))
        ent = torch.mean(entropy(loc, scale))
        entropy_loss = -c.entropy_cost * ent
        total = policy_loss + v_loss + entropy_loss
        return total, {"policy_loss": policy_loss.detach(), "v_loss": v_loss.detach(),
                       "entropy_loss": entropy_loss.detach()}

    # ------------------------------------------------------------ save/log
    def save(self) -> Path:
        stamp = f"{datetime.now().strftime('%Y_%m_%d_%H%M%S')}_{self.step}"
        onnx_path = self.out / f"{stamp}.onnx"
        export_onnx(self.net, onnx_path)
        torch.save(
            {
                "net": cpu_state(self.net),
                "optimizer": self.opt.state_dict(),
                "step": self.step,
                "sizes": (self.net.obs_size, self.net.priv_size, self.net.action_size),
                "ppo": asdict(self.cfg),
                "env": self.env_name,
                "env_config": self.env_config,
            },
            self.out / f"{stamp}.pt",
        )
        return onnx_path

    def log(self, row: dict) -> None:
        with open(self.log_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if self._log_header:
                w.writeheader()
                self._log_header = False
            w.writerow(row)

    # ---------------------------------------------------------------- train
    def train(self) -> Path:
        c = self.cfg
        per_iter = c.num_envs * c.unroll_length
        if self.env.n != c.num_envs:
            raise ValueError("env and PPO config disagree on num_envs")
        ckpt_every = max(per_iter, c.num_timesteps // max(1, c.num_checkpoints - 1))
        next_ckpt = (self.step // ckpt_every + 1) * ckpt_every if self.step else ckpt_every
        recent: list[float] = []
        fell: list[float] = []
        last = None
        it = 0
        print(f"Training {self.env_name} on {self.env.n} ducks, learner on {self.device}, "
              f"{self.env.batch.nthread} physics threads, {per_iter:,} steps per iteration")
        t_start = time.time()
        steps_at_start = self.step
        while self.step < c.num_timesteps:
            t0 = time.time()
            self._sync_actor()
            data, eps, terms, t_env = self.rollout()
            t1 = time.time()
            critic_only = it < c.critic_warmup_iters
            losses = self.update(data, critic_only)
            t2 = time.time()
            self.step += per_iter
            it += 1
            recent = (recent + eps["return"])[-2000:]
            fell = (fell + [float(f) for f in eps["fell"]])[-2000:]
            ret = float(np.mean(recent)) if recent else float("nan")
            sps = per_iter / (t2 - t0)
            elapsed = time.time() - t_start
            done_steps = self.step - steps_at_start
            eta = (c.num_timesteps - self.step) / max(done_steps / elapsed, 1)
            row = {
                "step": self.step,
                "episode_return": round(ret, 3),
                "fell_rate": round(float(np.mean(fell)), 3) if fell else "",
                "episode_length": round(float(np.mean(eps["length"])), 1) if eps["length"] else "",
                "steps_per_s": round(sps),
                "physics_s": round(t_env, 2),
                "rollout_s": round(t1 - t0, 2),
                "learn_s": round(t2 - t1, 2),
                **{k: round(v, 5) for k, v in losses.items()},
                **{f"r/{k}": round(v, 4) for k, v in terms.items()},
                "critic_warmup": int(critic_only),
            }
            self.log(row)
            if it == 1 or it % 10 == 0:
                print(f"step {self.step:>12,}  return {ret:8.2f}  fell {row['fell_rate']}  "
                      f"{sps:,.0f} steps/s (physics {t_env:.1f}s, rollout {t1 - t0:.1f}s, "
                      f"learn {t2 - t1:.1f}s)  eta {eta / 60:.0f} min")
            if self.step >= next_ckpt or self.step >= c.num_timesteps:
                last = self.save()
                print(f"saved {last.name}")
                next_ckpt += ckpt_every
        return last
