"""Gymnasium-style control environment around the FeSi-SAF simulator.

A pure-PyTorch/NumPy environment with no ``gymnasium`` dependency (to keep the
repo light and CPU-friendly on Python 3.8).  The interface mirrors Gymnasium:

    obs, info = env.reset(seed=...)
    obs, reward, terminated, truncated, info = env.step(action)

One **episode** is a single tap/heat cycle.  The agent issues, at each control
interval, a 3-dimensional continuous action in ``[-1, 1]``:

    action[0] -> electrical power setpoint     P    in [0, P_max]
    action[1] -> electrode immersion depth     h    in [h_lo, h_hi]
    action[2] -> target charge ratio           r    in [r_lo, r_hi]  (add-only coke)

The reward minimises specific energy consumption subject to a silicon-purity
constraint, with shaping terms for reaction progress and an overheating
penalty.  See ``docs/methods.md`` for the full specification.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Optional, Tuple

import numpy as np

from .config import J_PER_KWH, PARAMS, T_AMB, FurnaceParams
from .furnace_model import (
    A_IDX,
    C_IDX,
    E_IDX,
    SI_IDX,
    SIC_IDX,
    T_IDX,
    compute_metrics,
    initial_state,
    rk4_step,
)

ACTION_DIM = 3
OBS_DIM = 6


@dataclass
class EnvConfig:
    duration_s: float = 7200.0       # heat length (2 h)
    control_dt: float = 120.0        # control interval (2 min) -> 60 steps
    sub_dt: float = 30.0             # ODE integration sub-step
    P_max: float = 9.0e6             # max electrical power [W]
    h_lo: float = 0.30
    h_hi: float = 1.00
    r_lo: float = 1.85
    r_hi: float = 2.40
    r_init: float = 1.85             # initial (lean) charge ratio
    max_carbon_add: float = 4000.0   # mol of coke addable per control step
    purity_target: float = 74.0      # % Si required for on-spec FeSi-75
    recovery_min: float = 0.85       # minimum recovery for an on-spec heat
    recovery_target: float = 0.95    # recovery beyond which progress is not rewarded
    T_overheat: float = 2773.0       # K (~2500 C) above which lining is stressed

    # Heat-to-heat disturbances (charge mass, blend, lining condition).
    charge_jitter: float = 0.04      # +/- fractional silica-charge variation
    r_init_jitter: float = 0.02      # +/- carbon-blend variation
    loss_jitter: float = 0.05        # +/- heat-loss (lining condition) variation

    # Reward weights.  The terminal specific-energy term is the true objective;
    # smooth purity / recovery shortfall penalties enforce the on-spec constraint
    # (and make the degenerate "produce nothing" policy unattractive without
    # introducing a reward discontinuity, which would destabilise PPO).
    w_progress: float = 0.7          # dense per +1% recovery, up to recovery_target
    w_energy: float = 0.003          # small dense per-kWh penalty
    w_overheat: float = 0.5          # per-step overheating penalty
    w_sec_terminal: float = 0.012    # terminal weight on specific energy
    w_purity_penalty: float = 3.0    # terminal, per % below the purity target
    w_recovery_penalty: float = 80.0 # terminal, per unit recovery below the minimum
    w_purity_bonus: float = 0.5      # terminal bonus per % above spec (capped)
    purity_bonus_cap: float = 2.0


class FurnaceEnv:
    """Single-heat control environment for the FeSi-75 SAF surrogate."""

    def __init__(
        self,
        cfg: Optional[EnvConfig] = None,
        params: Optional[FurnaceParams] = None,
    ) -> None:
        self.cfg = cfg or EnvConfig()
        self.p = params or PARAMS
        self.pe = self.p  # per-episode (disturbed) parameters
        self.n_steps = int(round(self.cfg.duration_s / self.cfg.control_dt))
        self.n_sub = int(round(self.cfg.control_dt / self.cfg.sub_dt))
        self._rng = np.random.default_rng()
        self.y: np.ndarray = initial_state(self.cfg.r_init, self.p)
        self._reset_internal()

    # ------------------------------------------------------------------ #
    # Gymnasium-style API
    # ------------------------------------------------------------------ #
    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, Dict]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        cfg = self.cfg
        # Sample heat-to-heat disturbances.
        loss_mult = 1.0 + self._rng.uniform(-cfg.loss_jitter, cfg.loss_jitter)
        charge_mult = 1.0 + self._rng.uniform(-cfg.charge_jitter, cfg.charge_jitter)
        r0 = cfg.r_init + self._rng.uniform(-cfg.r_init_jitter, cfg.r_init_jitter)
        self.pe = replace(
            self.p,
            U_loss=self.p.U_loss * loss_mult,
            sigma_eff=self.p.sigma_eff * loss_mult,
            n_sio2_0=self.p.n_sio2_0 * charge_mult,
        )
        self.y = initial_state(r0, self.pe)
        self._reset_internal()
        return self._obs(), {}

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        action = np.asarray(action, dtype=np.float64).reshape(ACTION_DIM)
        P, h, r_target = self._decode_action(action)

        # Add-only coke trim toward the requested working ratio.
        c_target = r_target * max(self.y[A_IDX], 1e-9)
        if self.y[C_IDX] < c_target:
            self.y[C_IDX] += min(c_target - self.y[C_IDX], self.cfg.max_carbon_add)

        rec_before = self.y[SI_IDX] / self.pe.n_sio2_0
        e_before = self.y[E_IDX]

        for _ in range(self.n_sub):
            self.y = rk4_step(self.y, P, h, self.cfg.sub_dt, self.pe)
            self.peak_T = max(self.peak_T, self.y[T_IDX])

        rec_after = self.y[SI_IDX] / self.pe.n_sio2_0
        energy_step_kwh = (self.y[E_IDX] - e_before) / J_PER_KWH

        # Progress is only rewarded up to the spec recovery, so that completing
        # the reduction is incentivised but pushing recovery past spec (and the
        # wasteful holding it requires) is not.
        rt = self.cfg.recovery_target
        d_recovery = max(0.0, min(rec_after, rt) - min(rec_before, rt))

        self.t += self.cfg.control_dt
        self.step_idx += 1
        terminated = self.step_idx >= self.n_steps
        truncated = False

        reward = self._reward(
            energy_step_kwh, d_recovery, self.y[T_IDX], terminated
        )
        return self._obs(), float(reward), bool(terminated), bool(truncated), self._info(terminated)

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _reset_internal(self) -> None:
        self.t = 0.0
        self.step_idx = 0
        self.peak_T = self.y[T_IDX]

    def _decode_action(self, action: np.ndarray) -> Tuple[float, float, float]:
        a = np.clip(action, -1.0, 1.0)
        P = 0.5 * (a[0] + 1.0) * self.cfg.P_max
        h = self.cfg.h_lo + 0.5 * (a[1] + 1.0) * (self.cfg.h_hi - self.cfg.h_lo)
        r = self.cfg.r_lo + 0.5 * (a[2] + 1.0) * (self.cfg.r_hi - self.cfg.r_lo)
        return P, h, r

    def _obs(self) -> np.ndarray:
        a_frac = self.y[A_IDX] / self.pe.n_sio2_0
        ratio = self.y[C_IDX] / max(self.y[A_IDX], 1e-9)
        return np.array(
            [
                (self.y[T_IDX] - 2000.0) / 500.0,
                a_frac,
                (np.clip(ratio, 0.0, 5.0) - 2.0) / 0.5,
                self.y[SIC_IDX] / self.pe.n_sio2_0,
                self.t / self.cfg.duration_s,
                self.y[E_IDX] / 4.0e10,
            ],
            dtype=np.float64,
        )

    def _reward(
        self, energy_step_kwh: float, d_recovery: float, T: float, terminated: bool
    ) -> float:
        cfg = self.cfg
        # Dense shaping: reward silicon produced (capped at the spec recovery),
        # charge for the energy spent.  The cap means that, once the heat is on
        # spec, only the energy term matters -> the agent cuts power.
        r = cfg.w_progress * max(d_recovery, 0.0) * 100.0
        r -= cfg.w_energy * energy_step_kwh
        if T > cfg.T_overheat:
            r -= cfg.w_overheat * ((T - cfg.T_overheat) / 100.0) ** 2

        if terminated:
            m = compute_metrics(self.y, self.peak_T, self.pe)
            r -= cfg.w_sec_terminal * m.specific_energy_kwh_per_ton
            r -= cfg.w_purity_penalty * max(0.0, cfg.purity_target - m.purity_si_pct)
            r -= cfg.w_recovery_penalty * max(0.0, cfg.recovery_min - m.recovery)
            if m.purity_si_pct >= cfg.purity_target:
                r += min(cfg.w_purity_bonus * (m.purity_si_pct - cfg.purity_target),
                         cfg.purity_bonus_cap)
        return r

    def _info(self, terminated: bool) -> Dict:
        info: Dict = {"t": self.t, "T": float(self.y[T_IDX])}
        if terminated:
            m = compute_metrics(self.y, self.peak_T, self.pe)
            info["metrics"] = m
            info["specific_energy_kwh_per_ton"] = m.specific_energy_kwh_per_ton
            info["purity_si_pct"] = m.purity_si_pct
            info["recovery"] = m.recovery
        return info

    # Convenience for evaluation/rollout collection.
    def rollout_metrics(self):
        return compute_metrics(self.y, self.peak_T, self.pe)
