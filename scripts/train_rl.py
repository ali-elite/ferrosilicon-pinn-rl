"""Observational-RL pipeline: behaviour-cloning warm-start + PPO fine-tuning.

Compares three controllers on the FeSi-75 SAF environment:
    1. EXPERT          -- the logged operator (PID-on-temperature) baseline.
    2. BC              -- behaviour cloning of the logged operator demonstrations.
    3. BC + PPO        -- the observational learner: BC warm-start then PPO.
    4. PPO (scratch)   -- PPO from random init (same budget) for comparison.

Produces:
    results/figures/rl_learning_curves.png
    results/figures/rl_comparison.png
    results/figures/rl_trajectory.png
    results/metrics/rl_metrics.json
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import torch

from src.config import DATA_DIR, FIGURES_DIR, METRICS_DIR, set_global_seed
from src.policies import (
    PPO,
    ActorCritic,
    ExpertPolicy,
    PPOConfig,
    behaviour_cloning,
    evaluate_policy,
)
from src.rl_env import EnvConfig, FurnaceEnv
from src.utils import save_json, savefig, setup_plot_style


def load_demos() -> dict:
    path = DATA_DIR / "expert_demos.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python3 scripts/generate_data.py` first."
        )
    return dict(np.load(path))


def collect_trajectory(env: FurnaceEnv, act_fn, seed: int = 0):
    """Roll out a policy, returning per-step (t, T, P_MW, recovery)."""
    obs, _ = env.reset(seed=seed)
    ts, Ts, Ps, recs = [], [], [], []
    done = False
    while not done:
        a = act_fn(obs)
        P, _, _ = env._decode_action(np.clip(a, -1, 1))
        ts.append(env.t)
        Ts.append(obs[0] * 500.0 + 2000.0 - 273.0)
        Ps.append(P / 1e6)
        recs.append(env.y[3] / env.pe.n_sio2_0)
        obs, _, term, trunc, _ = env.step(a)
        done = term or trunc
    return np.array(ts), np.array(Ts), np.array(Ps), np.array(recs)


def main() -> None:
    set_global_seed()
    setup_plot_style()

    cfg = EnvConfig()
    env = FurnaceEnv(cfg)
    demos = load_demos()
    expert_sec = float(demos["expert_sec_mean"])
    expert_purity = float(demos["expert_purity_mean"])
    print(f"Expert baseline: SEC={expert_sec:.0f} kWh/ton, Si={expert_purity:.1f}%")

    def eval_fn(model):
        return evaluate_policy(env, model, n_episodes=5, seed=500)

    # ------------------------------------------------------------------ #
    # 1) Behaviour cloning (observational warm-start)
    # ------------------------------------------------------------------ #
    print("\nBehaviour cloning from logged operator demonstrations ...")
    bc_model = ActorCritic()
    behaviour_cloning(bc_model, demos["obs"], demos["actions"], epochs=200, verbose=True)
    bc_eval = evaluate_policy(env, bc_model, n_episodes=20, seed=500)
    print(f"  BC policy: SEC={bc_eval['specific_energy_kwh_per_ton']:.0f}, "
          f"Si={bc_eval['purity_si_pct']:.1f}%")

    # ------------------------------------------------------------------ #
    # 2) BC + PPO fine-tuning (the observational learner)
    # ------------------------------------------------------------------ #
    print("\nPPO fine-tuning from the BC warm-start ...")
    bcppo_model = copy.deepcopy(bc_model)
    ppo = PPO(env, bcppo_model, PPOConfig(), seed=1)
    hist_bcppo = ppo.train(eval_fn=eval_fn, eval_every=10)
    bcppo_eval = evaluate_policy(env, bcppo_model, n_episodes=20, seed=500)

    # ------------------------------------------------------------------ #
    # 3) PPO from scratch (same budget) -- ablation of the warm-start
    # ------------------------------------------------------------------ #
    print("\nPPO from random initialisation (no warm-start) ...")
    scratch_model = ActorCritic()
    ppo_s = PPO(env, scratch_model, PPOConfig(), seed=2)
    hist_scratch = ppo_s.train(eval_fn=eval_fn, eval_every=10)
    scratch_eval = evaluate_policy(env, scratch_model, n_episodes=20, seed=500)

    rl_sec = bcppo_eval["specific_energy_kwh_per_ton"]
    rl_purity = bcppo_eval["purity_si_pct"]
    reduction = 100.0 * (expert_sec - rl_sec) / expert_sec
    print(f"\n=== RESULT ===")
    print(f"Expert : SEC={expert_sec:.0f}  Si={expert_purity:.1f}%")
    print(f"BC+PPO : SEC={rl_sec:.0f}  Si={rl_purity:.1f}%")
    print(f"Specific-energy reduction vs expert: {reduction:.1f}%")

    # ------------------------------------------------------------------ #
    # Figures
    # ------------------------------------------------------------------ #
    def eval_curve(hist):
        its = [h["iter"] for h in hist if "eval_sec" in h]
        secs = [h["eval_sec"] for h in hist if "eval_sec" in h]
        return its, secs

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0))
    axes[0].plot([h["iter"] for h in hist_bcppo],
                 [h["mean_return"] for h in hist_bcppo], label="BC + PPO", color="C0")
    axes[0].plot([h["iter"] for h in hist_scratch],
                 [h["mean_return"] for h in hist_scratch], label="PPO (scratch)",
                 color="C1", alpha=0.8)
    axes[0].set_xlabel("PPO iteration")
    axes[0].set_ylabel("mean episode return")
    axes[0].set_title("Training return")
    axes[0].legend(fontsize=9)

    its_b, secs_b = eval_curve(hist_bcppo)
    its_s, secs_s = eval_curve(hist_scratch)
    axes[1].plot(its_b, secs_b, "-o", ms=3, label="BC + PPO", color="C0")
    axes[1].plot(its_s, secs_s, "-o", ms=3, label="PPO (scratch)", color="C1", alpha=0.8)
    axes[1].axhline(expert_sec, color="C3", ls="--", label="expert baseline")
    axes[1].set_xlabel("PPO iteration")
    axes[1].set_ylabel("specific energy [kWh/ton]")
    axes[1].set_title("Greedy-policy specific energy")
    axes[1].legend(fontsize=9)
    savefig(fig, FIGURES_DIR / "rl_learning_curves.png")

    # Comparison bars: SEC and purity.
    labels = ["Expert", "BC", "BC+PPO", "PPO\n(scratch)"]
    secs = [expert_sec, bc_eval["specific_energy_kwh_per_ton"], rl_sec,
            scratch_eval["specific_energy_kwh_per_ton"]]
    purs = [expert_purity, bc_eval["purity_si_pct"], rl_purity,
            scratch_eval["purity_si_pct"]]
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0))
    colors = ["C3", "C2", "C0", "C1"]
    axes[0].bar(labels, secs, color=colors)
    axes[0].set_ylabel("specific energy [kWh/ton]")
    axes[0].set_ylim(min(secs) * 0.92, max(secs) * 1.03)
    axes[0].set_title("Specific energy consumption")
    for i, v in enumerate(secs):
        axes[0].text(i, v, f"{v:.0f}", ha="center", va="bottom", fontsize=9)
    axes[1].bar(labels, purs, color=colors)
    axes[1].axhline(cfg.purity_target, color="0.3", ls="--", lw=1,
                    label=f"spec ≥ {cfg.purity_target:.0f}%")
    axes[1].set_ylabel("Si purity [%]")
    axes[1].set_ylim(min(purs) * 0.95, max(purs) * 1.02)
    axes[1].set_title("Product purity")
    axes[1].legend(fontsize=9)
    savefig(fig, FIGURES_DIR / "rl_comparison.png")

    # Representative heat: expert vs learned policy (temperature + power).
    expert = ExpertPolicy(cfg)
    t_e, T_e, P_e, rec_e = collect_trajectory(env, lambda o: expert.act(o), seed=777)

    def greedy(o):
        with torch.no_grad():
            a, _, _ = bcppo_model.act(torch.as_tensor(o, dtype=torch.float32),
                                      deterministic=True)
        return a.numpy()

    t_r, T_r, P_r, rec_r = collect_trajectory(env, greedy, seed=777)

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0), sharex=True)
    axes[0].plot(t_e / 60, T_e, label="expert", color="C3")
    axes[0].plot(t_r / 60, T_r, label="BC+PPO", color="C0")
    axes[0].set_xlabel("time [min]")
    axes[0].set_ylabel("temperature [°C]")
    axes[0].set_title("Bath temperature")
    axes[0].legend(fontsize=9)
    ax2 = axes[1]
    ax2.plot(t_e / 60, P_e, label="expert power", color="C3")
    ax2.plot(t_r / 60, P_r, label="BC+PPO power", color="C0")
    ax2.set_xlabel("time [min]")
    ax2.set_ylabel("electrical power [MW]")
    ax2.set_title("Power schedule")
    ax2.legend(fontsize=9)
    savefig(fig, FIGURES_DIR / "rl_trajectory.png")

    # ------------------------------------------------------------------ #
    # Metrics
    # ------------------------------------------------------------------ #
    metrics = {
        "expert": {"specific_energy_kwh_per_ton": expert_sec,
                   "purity_si_pct": expert_purity,
                   "recovery": float(demos["expert_recovery_mean"])},
        "behaviour_cloning": bc_eval,
        "bc_ppo": bcppo_eval,
        "ppo_scratch": scratch_eval,
        "specific_energy_reduction_pct": reduction,
        "purity_target_pct": cfg.purity_target,
        "meets_purity_spec": bool(rl_purity >= cfg.purity_target),
        "ppo_iterations": PPOConfig().iterations,
    }
    save_json(metrics, METRICS_DIR / "rl_metrics.json")
    print("\nSaved figures to", FIGURES_DIR)
    print("Saved metrics to", METRICS_DIR / "rl_metrics.json")


if __name__ == "__main__":
    main()
