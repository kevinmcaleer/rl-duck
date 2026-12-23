"""PPO for the duck, in PyTorch on the CPU.

Mirrors the parts of Brax PPO that matter for the exported policy:
- running mean/std observation normalization (baked into the ONNX at export),
- a tanh-squashed Gaussian policy on the 101-float observation (swish MLP),
- an asymmetric critic on the 212-float privileged observation,
- GAE where a time-limit truncation cuts the advantage instead of bootstrapping.
"""

from __future__ import annotations

import csv
import json
import math
import os
import signal
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .config import RunConfig
from .env import ACT_SIZE, OBS_SIZE, BatchDuckEnv


class RunningNorm:
    """Running mean and variance, like Brax's running_statistics."""

    def __init__(self, size: int):
        self.count = 1e-4
        self.mean = np.zeros(size, dtype=np.float64)
        self.var = np.ones(size, dtype=np.float64)

    def update(self, x: np.ndarray):
        x = x.reshape(-1, x.shape[-1]).astype(np.float64)
        b_mean, b_var, b_count = x.mean(0), x.var(0), len(x)
        delta = b_mean - self.mean
        total = self.count + b_count
        self.mean = self.mean + delta * b_count / total
        m2 = self.var * self.count + b_var * b_count + delta**2 * self.count * b_count / total
        self.var = m2 / total
        self.count = total

    @property
    def std(self) -> np.ndarray:
        return np.clip(np.sqrt(self.var), 1e-6, 1e6)

    def torch(self):
        return (torch.as_tensor(self.mean, dtype=torch.float32),
                torch.as_tensor(self.std, dtype=torch.float32))

    def state(self):
        return {"count": self.count, "mean": self.mean, "var": self.var}

    def load(self, s):
        self.count, self.mean, self.var = s["count"], np.asarray(s["mean"]), np.asarray(s["var"])


def mlp(sizes, out):
    layers, prev = [], sizes[0]
    for h in sizes[1:]:
        layers += [nn.Linear(prev, h), nn.SiLU()]
        prev = h
    layers.append(nn.Linear(prev, out))
    return nn.Sequential(*layers)


class Actor(nn.Module):
    def __init__(self, obs_size, act_size, hidden):
        super().__init__()
        self.net = mlp([obs_size, *hidden], 2 * act_size)
        self.act_size = act_size

    def forward(self, x):
        loc, raw = self.net(x).chunk(2, dim=-1)
        scale = nn.functional.softplus(raw) + 0.001
        return loc, scale


def tanh_log_det(u):
    # log|d tanh(u)/du| = 2 * (log 2 - u - softplus(-2u)), summed over action dims
    return (2.0 * (math.log(2.0) - u - nn.functional.softplus(-2.0 * u))).sum(-1)


def log_prob(loc, scale, u):
    dist = torch.distributions.Normal(loc, scale)
    return dist.log_prob(u).sum(-1) - tanh_log_det(u)


class Trainer:
    def __init__(self, cfg: RunConfig, run_dir: Path, playground: str | None = None):
        self.cfg = cfg
        self.run_dir = Path(run_dir)
        self.ckpt_dir = self.run_dir / "checkpoints"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        p = cfg.ppo
        torch.manual_seed(cfg.seed)
        self.env = BatchDuckEnv(cfg.env, p.num_envs, playground=playground,
                                threads=cfg.threads, seed=cfg.seed)
        torch.set_num_threads(max(1, self.env.threads))
        priv_size = self.env.reset()[1].shape[1]
        self.priv_size = priv_size
        self.actor = Actor(OBS_SIZE, ACT_SIZE, p.hidden)
        self.critic = mlp([priv_size, *p.value_hidden], 1)
        self.opt = torch.optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()), lr=p.learning_rate
        )
        self.obs_norm = RunningNorm(OBS_SIZE)
        self.priv_norm = RunningNorm(priv_size)
        self.global_step = 0
        self.iteration = 0
        self.best_return = -1e9
        self.ep_return = np.zeros(p.num_envs)
        self.ep_len = np.zeros(p.num_envs)
        self.finished_returns: list[float] = []
        self.finished_lens: list[float] = []
        self.stop = False

    # ------------------------------------------------------------ checkpoints
    def save(self, tag: str | None = None) -> Path:
        state = {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "opt": self.opt.state_dict(),
            "obs_norm": self.obs_norm.state(),
            "priv_norm": self.priv_norm.state(),
            "global_step": self.global_step,
            "iteration": self.iteration,
            "best_return": self.best_return,
            "np_rng": self.env.rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(),
            "config": json.loads(self.cfg.to_json()),
        }
        name = tag or f"step_{self.global_step:012d}"
        path = self.ckpt_dir / f"{name}.pt"
        tmp = path.with_suffix(".tmp")
        torch.save(state, tmp)
        os.replace(tmp, path)
        from .export import export_onnx

        export_onnx(self.actor, self.obs_norm, path.with_suffix(".onnx"))
        if tag is None:
            olds = sorted(self.ckpt_dir.glob("step_*.pt"))[: -self.cfg.keep_checkpoints]
            for old in olds:
                old.unlink(missing_ok=True)
                old.with_suffix(".onnx").unlink(missing_ok=True)
        return path

    def load(self, path: Path):
        s = torch.load(path, map_location="cpu", weights_only=False)
        self.actor.load_state_dict(s["actor"])
        self.critic.load_state_dict(s["critic"])
        self.opt.load_state_dict(s["opt"])
        self.obs_norm.load(s["obs_norm"])
        self.priv_norm.load(s["priv_norm"])
        self.global_step = s["global_step"]
        self.iteration = s["iteration"]
        self.best_return = s.get("best_return", -1e9)
        self.env.rng.bit_generator.state = s["np_rng"]
        torch.set_rng_state(s["torch_rng"])
        print(f"Resumed from {path.name} at {self.global_step:,} steps")

    @staticmethod
    def latest_checkpoint(run_dir: Path) -> Path | None:
        ckpts = sorted((Path(run_dir) / "checkpoints").glob("step_*.pt"))
        return ckpts[-1] if ckpts else None

    # ------------------------------------------------------------ training
    def train(self):
        p, env = self.cfg.ppo, self.env
        n, T = p.num_envs, p.unroll_length
        obs, priv = env.reset()
        logger = Logger(self.run_dir)
        last_ckpt = time.time()
        signal.signal(signal.SIGINT, self._on_signal)
        signal.signal(signal.SIGTERM, self._on_signal)
        print(f"Training {n} envs x {T} steps per iteration on {env.threads} threads, "
              f"target {p.total_steps:,} steps. Ctrl-C saves and stops.")

        while self.global_step < p.total_steps and not self.stop:
            t0 = time.time()
            buf_obs = np.zeros((T, n, OBS_SIZE), np.float32)
            buf_priv = np.zeros((T + 1, n, self.priv_size), np.float32)
            buf_u = np.zeros((T, n, ACT_SIZE), np.float32)
            buf_logp = np.zeros((T, n), np.float32)
            buf_rew = np.zeros((T, n), np.float32)
            buf_done = np.zeros((T, n), np.float32)
            buf_trunc = np.zeros((T, n), np.float32)
            term_sums: dict[str, float] = {}
            m_o, s_o = self.obs_norm.torch()

            sim_time = 0.0
            for t in range(T):
                buf_obs[t], buf_priv[t] = obs, priv
                with torch.no_grad():
                    x = (torch.from_numpy(obs) - m_o) / s_o
                    loc, scale = self.actor(x)
                    u = loc + scale * torch.randn_like(loc)
                    lp = log_prob(loc, scale, u)
                buf_u[t], buf_logp[t] = u.numpy(), lp.numpy()
                ts = time.time()
                obs, priv, rew, done, trunc, terms = env.step(np.tanh(u.numpy()))
                sim_time += time.time() - ts
                buf_rew[t], buf_done[t], buf_trunc[t] = rew, done, trunc
                for k, v in terms.items():
                    term_sums[k] = term_sums.get(k, 0.0) + float(v.mean())
                self.ep_return += rew
                self.ep_len += 1
                ended = done | trunc
                if ended.any():
                    self.finished_returns += self.ep_return[ended].tolist()
                    self.finished_lens += self.ep_len[ended].tolist()
                    self.ep_return[ended] = 0
                    self.ep_len[ended] = 0
            buf_priv[T] = priv
            self.global_step += n * T
            self.iteration += 1

            # Brax updates the normalizer with the new batch before the SGD step.
            self.obs_norm.update(buf_obs)
            self.priv_norm.update(buf_priv[:T])
            stats = self._update(buf_obs, buf_priv, buf_u, buf_logp, buf_rew, buf_done, buf_trunc)

            dt = time.time() - t0
            stats.update({
                "steps_per_sec": n * T / dt,
                "sim_fraction": sim_time / dt,
                "reward_per_step": float(buf_rew.mean()),
            })
            for k, v in term_sums.items():
                stats[f"reward_terms/{k}"] = v / T
            done_any = bool(self.finished_returns)
            stats["episode_return"] = float(np.mean(self.finished_returns[-200:])) if done_any else float("nan")
            stats["episode_length"] = float(np.mean(self.finished_lens[-200:])) if done_any else float("nan")
            logger.log(self.global_step, stats)
            if self.iteration % 10 == 0 or self.iteration == 1:
                print(f"{self.global_step:>13,} steps | {stats['steps_per_sec']:7.0f} steps/s | "
                      f"reward/step {stats['reward_per_step']:.3f} | "
                      f"episode len {stats['episode_length']:6.0f} | "
                      f"return {stats['episode_return']:7.1f}", flush=True)

            if time.time() - last_ckpt > self.cfg.checkpoint_minutes * 60:
                self._checkpoint()
                last_ckpt = time.time()

        self._checkpoint()
        logger.close()
        env.close()
        print(f"Stopped at {self.global_step:,} steps. Checkpoints and ONNX: {self.ckpt_dir}")

    def _checkpoint(self):
        path = self.save()
        if len(self.finished_returns) >= 50:
            recent = float(np.mean(self.finished_returns[-200:]))
            if recent > self.best_return:
                self.best_return = recent
                self.save("best")
        print(f"Saved {path.name} (+ .onnx)", flush=True)

    def _on_signal(self, *_):
        if self.stop:
            raise KeyboardInterrupt
        print("\nStopping after this iteration (Ctrl-C again to quit without saving)...")
        self.stop = True

    def _update(self, obs, priv, u, logp, rew, done, trunc):
        p = self.cfg.ppo
        T, n = rew.shape
        m_o, s_o = self.obs_norm.torch()
        m_p, s_p = self.priv_norm.torch()
        with torch.no_grad():
            v = self.critic((torch.from_numpy(priv) - m_p) / s_p).squeeze(-1).numpy()
        adv = np.zeros((T, n), np.float32)
        last = np.zeros(n, np.float32)
        for t in reversed(range(T)):
            notdone = 1.0 - done[t]
            keep = 1.0 - trunc[t]
            delta = (rew[t] + p.gamma * notdone * v[t + 1] - v[t]) * keep
            last = delta + p.gamma * p.gae_lambda * notdone * keep * last
            adv[t] = last
        ret = adv + v[:T]

        flat = lambda a: torch.from_numpy(a.reshape(T * n, *a.shape[2:]))
        b_obs = (flat(obs) - m_o) / s_o
        b_priv = (flat(np.ascontiguousarray(priv[:T])) - m_p) / s_p
        b_u, b_logp, b_adv, b_ret = flat(u), flat(logp), flat(adv), flat(ret)
        b_keep = flat(1.0 - trunc)

        size = T * n
        mb = max(1, size // p.num_minibatches)
        stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0,
                 "approx_kl": 0.0, "clip_frac": 0.0}
        count = 0
        for _ in range(p.update_epochs):
            perm = torch.randperm(size)
            for start in range(0, size, mb):
                idx = perm[start : start + mb]
                loc, scale = self.actor(b_obs[idx])
                new_logp = log_prob(loc, scale, b_u[idx])
                ratio = torch.exp(new_logp - b_logp[idx])
                a = b_adv[idx]
                if p.normalize_advantage:
                    a = (a - a.mean()) / (a.std() + 1e-8)
                pg = -torch.min(ratio * a, ratio.clamp(1 - p.clip_eps, 1 + p.clip_eps) * a)
                pg = (pg * b_keep[idx]).mean()
                value = self.critic(b_priv[idx]).squeeze(-1)
                vloss = 0.5 * ((value - b_ret[idx]) ** 2).mean()
                # Entropy of the squashed Gaussian, estimated with one sample (as Brax does).
                sample = loc + scale * torch.randn_like(loc)
                ent = (torch.distributions.Normal(loc, scale).entropy().sum(-1)
                       + tanh_log_det(sample)).mean()
                loss = pg + p.vf_coef * vloss - p.entropy_cost * ent
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.actor.parameters()) + list(self.critic.parameters()), p.max_grad_norm
                )
                self.opt.step()
                with torch.no_grad():
                    log_r = new_logp - b_logp[idx]
                    stats["approx_kl"] += float(((torch.exp(log_r) - 1) - log_r).mean())
                    stats["clip_frac"] += float(((ratio - 1).abs() > p.clip_eps).float().mean())
                stats["policy_loss"] += pg.item()
                stats["value_loss"] += vloss.item()
                stats["entropy"] += ent.item()
                count += 1
        return {k: v / count for k, v in stats.items()}


class Logger:
    """CSV always; TensorBoard if it's installed."""

    def __init__(self, run_dir: Path):
        self.csv_path = Path(run_dir) / "metrics.csv"
        self.fields: list[str] | None = None
        self.tb = None
        try:
            from torch.utils.tensorboard import SummaryWriter

            self.tb = SummaryWriter(str(Path(run_dir) / "tb"))
        except Exception:
            pass

    def log(self, step: int, stats: dict):
        row = {"step": step, "time": time.time(), **stats}
        if self.fields is None:
            exists = self.csv_path.exists()
            if exists:
                with open(self.csv_path) as f:
                    self.fields = next(csv.reader(f), None)
            if not self.fields:
                self.fields = list(row.keys())
                with open(self.csv_path, "w", newline="") as f:
                    csv.writer(f).writerow(self.fields)
        with open(self.csv_path, "a", newline="") as f:
            csv.DictWriter(f, self.fields, extrasaction="ignore").writerow(row)
        if self.tb is not None:
            for k, v in stats.items():
                self.tb.add_scalar(k, v, step)

    def close(self):
        if self.tb is not None:
            self.tb.close()
