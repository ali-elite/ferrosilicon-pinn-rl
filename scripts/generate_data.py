"""Generate all synthetic datasets used in the study.

Outputs (written to ``data/``):
    * ``expert_demos.npz``  -- logged "operator" trajectories (obs, action pairs)
                               from a population of slightly varied PID operators,
                               used for behaviour cloning / observational RL.
    * ``pinn_dataset.npz``  -- sparse, noisy thermocouple samples plus the dense
                               ground-truth trajectory for the PINN study.

Everything is seeded; re-running reproduces identical files.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DATA_DIR, set_global_seed
from src.pinn import ThermalParams, make_dataset
from src.policies import ExpertPolicy, run_expert_episode
from src.rl_env import EnvConfig, FurnaceEnv

N_OPERATOR_EPISODES = 40       # logged heats
N_CLEAN_EVAL = 20              # noise-free baseline-evaluation heats


def generate_expert_demos(seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    cfg = EnvConfig()
    env = FurnaceEnv(cfg)

    obs_all, act_all = [], []
    sample_trajectories = []  # a few full (t, T, P) traces for figures

    for ep in range(N_OPERATOR_EPISODES):
        # A population of operators with slightly different habits.
        expert = ExpertPolicy(
            cfg,
            T_set_C=float(rng.uniform(2200.0, 2320.0)),
            h_fixed=float(rng.uniform(0.50, 0.65)),
            r_fixed=float(rng.uniform(1.90, 2.00)),
            noise_std=0.05,
        )
        obs_list, act_list, _ = run_expert_episode(env, expert, seed=ep, rng=rng)
        obs_all.extend(obs_list)
        act_all.extend(act_list)

        if ep < 3:  # keep a few representative traces
            t = np.arange(len(obs_list)) * cfg.control_dt
            T = np.array([o[0] * 500.0 + 2000.0 for o in obs_list])
            sample_trajectories.append(np.stack([t, T], axis=1))

    # Clean (noise-free, canonical operator) baseline evaluation.
    clean_expert = ExpertPolicy(cfg)  # default conservative operator
    secs, purities, recs = [], [], []
    for ep in range(N_CLEAN_EVAL):
        _, _, info = run_expert_episode(env, clean_expert, seed=1000 + ep)
        m = info["metrics"]
        secs.append(m.specific_energy_kwh_per_ton)
        purities.append(m.purity_si_pct)
        recs.append(m.recovery)

    return {
        "obs": np.asarray(obs_all, dtype=np.float32),
        "actions": np.asarray(act_all, dtype=np.float32),
        "sample_traj": np.asarray(sample_trajectories, dtype=np.float32),
        "expert_sec_mean": float(np.mean(secs)),
        "expert_sec_std": float(np.std(secs)),
        "expert_purity_mean": float(np.mean(purities)),
        "expert_recovery_mean": float(np.mean(recs)),
    }


def main() -> None:
    set_global_seed()

    print("Generating logged operator demonstrations ...")
    demos = generate_expert_demos(seed=0)
    np.savez(DATA_DIR / "expert_demos.npz", **demos)
    print(f"  {demos['obs'].shape[0]} (obs, action) pairs from "
          f"{N_OPERATOR_EPISODES} heats")
    print(f"  expert baseline: SEC={demos['expert_sec_mean']:.0f}"
          f" +/- {demos['expert_sec_std']:.0f} kWh/ton, "
          f"Si={demos['expert_purity_mean']:.1f}%, "
          f"recovery={demos['expert_recovery_mean']:.2f}")

    print("Generating PINN thermocouple dataset ...")
    p = ThermalParams()
    pinn_data = make_dataset(p, n_points=18, noise_K=15.0, seed=1)
    np.savez(DATA_DIR / "pinn_dataset.npz", **pinn_data)
    print(f"  {pinn_data['t_obs'].shape[0]} sparse noisy samples over "
          f"{p.t_max:.0f} s")

    print("Done. Datasets written to", DATA_DIR)


if __name__ == "__main__":
    main()
