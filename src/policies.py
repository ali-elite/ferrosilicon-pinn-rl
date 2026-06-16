"""Control policies for the FeSi-SAF environment.

Contents
--------
* :class:`ExpertPolicy`     -- an operator-style PID-on-temperature baseline
                               with a fixed charge ratio and electrode depth
                               (the "logged operator" of the observational-RL
                               story).
* :class:`ActorCritic`      -- a compact Gaussian-policy / value network.
* :func:`behaviour_cloning` -- supervised warm-start from logged expert actions.
* :class:`PPO`              -- a small, dependency-light PPO implementation.

Everything is pure PyTorch + NumPy and runs on CPU in minutes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from .rl_env import ACTION_DIM, OBS_DIM, EnvConfig, FurnaceEnv


# --------------------------------------------------------------------------- #
# Operator / expert baseline
# --------------------------------------------------------------------------- #
@dataclass
class ExpertPolicy:
    """Proportional temperature controller with fixed charge ratio / electrode.

    This is the deliberately conservative "manual operation" baseline: it holds
    a (slightly high) temperature setpoint for the *whole* heat and never trims
    the electrode or charge.  It reliably hits the purity spec but wastes energy
    by holding temperature long after the reduction has completed.
    """

    cfg: EnvConfig
    T_set_C: float = 2250.0
    kp: float = 1.2e5            # W / K
    h_fixed: float = 0.55
    r_fixed: float = 1.95
    noise_std: float = 0.0       # exploration noise for logged demonstrations

    def act(self, obs: np.ndarray, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        T = obs[0] * 500.0 + 2000.0
        err = (self.T_set_C + 273.0) - T
        P = float(np.clip(self.kp * err, 0.0, self.cfg.P_max))

        a0 = 2.0 * P / self.cfg.P_max - 1.0
        a1 = 2.0 * (self.h_fixed - self.cfg.h_lo) / (self.cfg.h_hi - self.cfg.h_lo) - 1.0
        a2 = 2.0 * (self.r_fixed - self.cfg.r_lo) / (self.cfg.r_hi - self.cfg.r_lo) - 1.0
        action = np.array([a0, a1, a2], dtype=np.float64)

        if self.noise_std > 0.0 and rng is not None:
            action = action + rng.normal(0.0, self.noise_std, size=ACTION_DIM)
        return np.clip(action, -1.0, 1.0)


# --------------------------------------------------------------------------- #
# Neural policy
# --------------------------------------------------------------------------- #
def _mlp(sizes: List[int], activation=nn.Tanh) -> nn.Sequential:
    layers: List[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(activation())
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """Gaussian policy with a state-independent log-std and a value head."""

    def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = ACTION_DIM,
                 hidden: int = 64, log_std_init: float = -0.5) -> None:
        super().__init__()
        self.pi = _mlp([obs_dim, hidden, hidden, act_dim])
        self.v = _mlp([obs_dim, hidden, hidden, 1])
        self.log_std = nn.Parameter(torch.full((act_dim,), float(log_std_init)))

    def _dist(self, obs: torch.Tensor) -> Normal:
        mean = self.pi(obs)
        std = torch.exp(self.log_std).clamp(1e-3, 2.0)
        return Normal(mean, std)

    def act(self, obs: torch.Tensor, deterministic: bool = False
            ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist = self._dist(obs)
        action = dist.mean if deterministic else dist.sample()
        logp = dist.log_prob(action).sum(-1)
        value = self.v(obs).squeeze(-1)
        return action, logp, value

    def evaluate(self, obs: torch.Tensor, action: torch.Tensor
                 ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist = self._dist(obs)
        logp = dist.log_prob(action).sum(-1)
        entropy = dist.entropy().sum(-1)
        value = self.v(obs).squeeze(-1)
        return logp, entropy, value


# --------------------------------------------------------------------------- #
# Rollout helpers
# --------------------------------------------------------------------------- #
def run_expert_episode(
    env: FurnaceEnv, expert: ExpertPolicy, seed: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[List[np.ndarray], List[np.ndarray], Dict]:
    """Roll out the expert; return (observations, actions, terminal info)."""
    obs, _ = env.reset(seed=seed)
    obs_list, act_list = [], []
    done = False
    info: Dict = {}
    while not done:
        a = expert.act(obs, rng=rng)
        obs_list.append(obs.copy())
        act_list.append(a.copy())
        obs, _, term, trunc, info = env.step(a)
        done = term or trunc
    return obs_list, act_list, info


def evaluate_policy(
    env: FurnaceEnv, model: ActorCritic, n_episodes: int = 20, seed: int = 0,
) -> Dict[str, float]:
    """Greedy evaluation of a neural policy; returns mean metrics."""
    model.eval()
    secs, purities, recs = [], [], []
    with torch.no_grad():
        for k in range(n_episodes):
            obs, _ = env.reset(seed=seed + k)
            done = False
            info: Dict = {}
            while not done:
                ot = torch.as_tensor(obs, dtype=torch.float32)
                a, _, _ = model.act(ot, deterministic=True)
                obs, _, term, trunc, info = env.step(a.numpy())
                done = term or trunc
            secs.append(info["specific_energy_kwh_per_ton"])
            purities.append(info["purity_si_pct"])
            recs.append(info["recovery"])
    return {
        "specific_energy_kwh_per_ton": float(np.mean(secs)),
        "purity_si_pct": float(np.mean(purities)),
        "recovery": float(np.mean(recs)),
        "sec_std": float(np.std(secs)),
    }


# --------------------------------------------------------------------------- #
# Behaviour cloning (observational warm-start)
# --------------------------------------------------------------------------- #
def behaviour_cloning(
    model: ActorCritic,
    obs: np.ndarray,
    actions: np.ndarray,
    epochs: int = 200,
    lr: float = 1e-3,
    batch_size: int = 256,
    verbose: bool = False,
) -> List[float]:
    """Fit the policy mean to logged expert actions (MSE).  Returns loss curve."""
    obs_t = torch.as_tensor(obs, dtype=torch.float32)
    act_t = torch.as_tensor(actions, dtype=torch.float32)
    opt = torch.optim.Adam(model.pi.parameters(), lr=lr)
    n = obs_t.shape[0]
    losses: List[float] = []
    for ep in range(epochs):
        perm = torch.randperm(n)
        ep_loss = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            pred = model.pi(obs_t[idx])
            loss = ((pred - act_t[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += loss.item() * len(idx)
        losses.append(ep_loss / n)
        if verbose and ep % 50 == 0:
            print(f"  [BC] epoch {ep:4d}  mse={losses[-1]:.4f}")
    return losses


# --------------------------------------------------------------------------- #
# PPO
# --------------------------------------------------------------------------- #
@dataclass
class PPOConfig:
    iterations: int = 200
    episodes_per_iter: int = 12
    epochs: int = 10
    minibatch: int = 256
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    lr: float = 3e-4
    value_coef: float = 0.5
    entropy_coef: float = 0.0
    max_grad_norm: float = 0.5
    target_kl: float = 0.05


class PPO:
    """A compact PPO trainer for :class:`FurnaceEnv`."""

    def __init__(self, env: FurnaceEnv, model: ActorCritic,
                 cfg: Optional[PPOConfig] = None, seed: int = 0) -> None:
        self.env = env
        self.model = model
        self.cfg = cfg or PPOConfig()
        self.opt = torch.optim.Adam(model.parameters(), lr=self.cfg.lr)
        self.rng = np.random.default_rng(seed)
        self._ep_seed = 10_000  # disjoint from evaluation seeds

    def _collect(self) -> Dict[str, torch.Tensor]:
        cfg = self.cfg
        obs_b, act_b, logp_b, rew_b, val_b, done_b = [], [], [], [], [], []
        ep_returns: List[float] = []
        for _ in range(cfg.episodes_per_iter):
            obs, _ = self.env.reset(seed=self._ep_seed)
            self._ep_seed += 1
            done = False
            ep_ret = 0.0
            while not done:
                ot = torch.as_tensor(obs, dtype=torch.float32)
                with torch.no_grad():
                    a, logp, v = self.model.act(ot)
                a_np = a.numpy()
                nobs, rew, term, trunc, _ = self.env.step(a_np)
                done = term or trunc
                obs_b.append(obs)
                act_b.append(a_np)
                logp_b.append(logp.item())
                rew_b.append(rew)
                val_b.append(v.item())
                done_b.append(float(done))
                ep_ret += rew
                obs = nobs
            ep_returns.append(ep_ret)

        adv, ret = self._gae(np.array(rew_b), np.array(val_b), np.array(done_b))
        batch = {
            "obs": torch.as_tensor(np.array(obs_b), dtype=torch.float32),
            "act": torch.as_tensor(np.array(act_b), dtype=torch.float32),
            "logp": torch.as_tensor(np.array(logp_b), dtype=torch.float32),
            "adv": torch.as_tensor(adv, dtype=torch.float32),
            "ret": torch.as_tensor(ret, dtype=torch.float32),
        }
        batch["mean_return"] = float(np.mean(ep_returns))
        return batch

    def _gae(self, rew: np.ndarray, val: np.ndarray, done: np.ndarray
             ) -> Tuple[np.ndarray, np.ndarray]:
        cfg = self.cfg
        n = len(rew)
        adv = np.zeros(n, dtype=np.float64)
        last = 0.0
        for t in reversed(range(n)):
            nonterminal = 1.0 - done[t]
            next_val = val[t + 1] if (t + 1 < n and done[t] == 0.0) else 0.0
            delta = rew[t] + cfg.gamma * next_val * nonterminal - val[t]
            last = delta + cfg.gamma * cfg.lam * nonterminal * last
            adv[t] = last
        ret = adv + val
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        return adv, ret

    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        cfg = self.cfg
        n = batch["obs"].shape[0]
        idx = np.arange(n)
        last_kl = 0.0
        for _ in range(cfg.epochs):
            self.rng.shuffle(idx)
            for start in range(0, n, cfg.minibatch):
                mb = idx[start : start + cfg.minibatch]
                logp, entropy, value = self.model.evaluate(
                    batch["obs"][mb], batch["act"][mb]
                )
                ratio = torch.exp(logp - batch["logp"][mb])
                adv = batch["adv"][mb]
                clipped = torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv
                pi_loss = -torch.min(ratio * adv, clipped).mean()
                v_loss = ((value - batch["ret"][mb]) ** 2).mean()
                loss = pi_loss + cfg.value_coef * v_loss - cfg.entropy_coef * entropy.mean()
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), cfg.max_grad_norm)
                self.opt.step()
            with torch.no_grad():
                logp, _, _ = self.model.evaluate(batch["obs"], batch["act"])
                last_kl = (batch["logp"] - logp).mean().item()
            if last_kl > cfg.target_kl:
                break
        return {"kl": last_kl}

    def train(self, log_every: int = 10, eval_fn=None, eval_every: int = 0
              ) -> List[Dict[str, float]]:
        history: List[Dict[str, float]] = []
        for it in range(self.cfg.iterations):
            batch = self._collect()
            stats = self.update(batch)
            rec = {"iter": it, "mean_return": batch["mean_return"], "kl": stats["kl"]}
            if eval_every and (it % eval_every == 0 or it == self.cfg.iterations - 1):
                ev = eval_fn(self.model)
                rec["eval_sec"] = ev["specific_energy_kwh_per_ton"]
                rec["eval_purity"] = ev["purity_si_pct"]
            history.append(rec)
            if it % log_every == 0 or it == self.cfg.iterations - 1:
                extra = (f"  eval_SEC={rec['eval_sec']:.0f}  Si={rec['eval_purity']:.1f}%"
                         if "eval_sec" in rec else "")
                print(f"[PPO] iter {it:3d}  return={rec['mean_return']:8.2f}  "
                      f"kl={rec['kl']:.4f}{extra}")
        return history
