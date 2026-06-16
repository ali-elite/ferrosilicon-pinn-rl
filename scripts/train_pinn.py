"""Train the PINN: forward reconstruction + inverse parameter recovery.

Produces:
    results/figures/pinn_forward_fit.png    -- reconstruction vs ground truth
    results/figures/pinn_inverse_recovery.png -- heat-loss coefficient convergence
    results/metrics/pinn_metrics.json       -- RMSE and recovered parameter
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt

from src.config import DATA_DIR, FIGURES_DIR, METRICS_DIR, set_global_seed
from src.pinn import ThermalParams, power_schedule, train_pinn
from src.utils import save_json, savefig, setup_plot_style


def load_data() -> dict:
    path = DATA_DIR / "pinn_dataset.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python3 scripts/generate_data.py` first."
        )
    return dict(np.load(path))


def main() -> None:
    set_global_seed()
    setup_plot_style()
    p = ThermalParams()
    data = load_data()

    print("Training forward PINN (U known) ...")
    fwd = train_pinn(data, p, inverse=False, iters=4000)
    print(f"  forward RMSE = {fwd['rmse_K']:.2f} K")

    print("Training inverse PINN (U unknown, init = 0.5 x true) ...")
    inv = train_pinn(data, p, inverse=True, U_init=0.5, iters=5000)
    u_err = 100.0 * abs(inv["U_final"] - inv["U_true"]) / inv["U_true"]
    print(f"  recovered U = {inv['U_final']:.1f} W/K "
          f"(true {inv['U_true']:.0f}, error {u_err:.2f}%)")

    # --- Figure 1: forward reconstruction --------------------------------- #
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.plot(data["t_dense"] / 60.0, data["T_dense"] - 273.0,
            label="ground truth", color="0.4", lw=2.2)
    ax.plot(data["t_dense"] / 60.0, fwd["T_pred_dense"] - 273.0,
            label=f"PINN fit (RMSE {fwd['rmse_K']:.1f} K)",
            color="C0", ls="--", lw=2.0)
    ax.scatter(data["t_obs"] / 60.0, data["T_obs"] - 273.0,
               s=36, color="C3", zorder=5, label="sparse noisy samples")
    ax.set_xlabel("time [min]")
    ax.set_ylabel("temperature [°C]")
    ax.set_title("PINN forward reconstruction from sparse, noisy data")
    ax.legend(loc="lower right", fontsize=9)
    savefig(fig, FIGURES_DIR / "pinn_forward_fit.png")

    # --- Figure 2: inverse parameter recovery ----------------------------- #
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))
    u_hist = np.array(inv["history"]["U"])
    axes[0].plot(u_hist, color="C0", label="recovered U")
    axes[0].axhline(inv["U_true"], color="C3", ls="--", label="true U")
    axes[0].set_xlabel("iteration")
    axes[0].set_ylabel("heat-loss coefficient U [W/K]")
    axes[0].set_title("Inverse recovery of U")
    axes[0].legend(fontsize=9)

    axes[1].semilogy(inv["history"]["data"], label="data loss")
    axes[1].semilogy(inv["history"]["phys"], label="physics residual")
    axes[1].set_xlabel("iteration")
    axes[1].set_ylabel("loss (log scale)")
    axes[1].set_title("Inverse-PINN training losses")
    axes[1].legend(fontsize=9)
    savefig(fig, FIGURES_DIR / "pinn_inverse_recovery.png")

    metrics = {
        "forward_rmse_K": fwd["rmse_K"],
        "inverse_rmse_K": inv["rmse_K"],
        "U_true": inv["U_true"],
        "U_recovered": inv["U_final"],
        "U_recovery_error_pct": u_err,
        "n_data_points": int(data["t_obs"].shape[0]),
        "noise_K": 15.0,
    }
    save_json(metrics, METRICS_DIR / "pinn_metrics.json")
    print("Saved figures to", FIGURES_DIR)
    print("Saved metrics to", METRICS_DIR / "pinn_metrics.json")


if __name__ == "__main__":
    main()
