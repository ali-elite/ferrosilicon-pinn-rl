"""Characterise the FeSi-75 SAF surrogate operating regime and trade-offs.

Runs temperature-controlled (operator-style) heats over a grid of bath-temperature
setpoints and charge ratios, and produces:

    results/figures/furnace_regime.png  -- the energy/purity/recovery trade-offs
    results/metrics/furnace_regime.json -- the calibrated operating point

This documents how the physical parameters in ``src/config.py`` were tuned to a
plausible FeSi-75 regime (~8000-9000 kWh/ton, ~75% Si).  No plant data is used.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt

from src.config import FIGURES_DIR, METRICS_DIR, PARAMS, set_global_seed
from src.furnace_model import T_IDX, compute_metrics, initial_state, rk4_step
from src.utils import save_json, savefig, setup_plot_style


def pid_heat(T_set_C, r, h=0.65, dur=7200.0, dt=30.0, kp=1.2e5):
    p = PARAMS
    y = initial_state(r, p)
    peak = y[T_IDX]
    for _ in range(int(dur / dt)):
        P = float(np.clip(kp * ((T_set_C + 273.0) - y[T_IDX]), 0.0, 9e6))
        y = rk4_step(y, P, h, dt, p)
        peak = max(peak, y[T_IDX])
    return compute_metrics(y, peak, p)


def main() -> None:
    set_global_seed()
    setup_plot_style()

    setpoints = np.arange(1950, 2451, 50)
    ratios = np.array([1.70, 1.80, 1.85, 1.90, 1.95, 2.00, 2.05, 2.10, 2.20, 2.35])

    sp = [pid_heat(T, 1.95) for T in setpoints]
    cr = [pid_heat(2150, r) for r in ratios]

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))

    # --- charge-ratio trade-off (purity peak) ----------------------------- #
    ax = axes[0]
    ax.plot(ratios, [m.purity_si_pct for m in cr], "-o", ms=4, color="C0",
            label="Si purity")
    ax.plot(ratios, [m.recovery * 100 for m in cr], "-s", ms=4, color="C2",
            label="recovery ×100")
    ax.plot(ratios, [m.sic_fraction_pct for m in cr], "-^", ms=4, color="C3",
            label="SiC in alloy")
    ax.axvline(1.95, color="0.5", ls=":", lw=1)
    ax.set_xlabel("charge C/SiO$_2$ molar ratio")
    ax.set_ylabel("percent [%]")
    ax.set_title("Charge-ratio trade-off (T$_{set}$ = 2150 °C)")
    ax.legend(fontsize=8, loc="center left")

    # --- temperature trade-off (energy vs completeness) ------------------- #
    ax = axes[1]
    ln1 = ax.plot(setpoints, [m.specific_energy_kwh_per_ton for m in sp],
                  "-o", ms=4, color="C1", label="specific energy")
    ax.set_xlabel("bath-temperature setpoint [°C]")
    ax.set_ylabel("specific energy [kWh/ton]", color="C1")
    ax.tick_params(axis="y", labelcolor="C1")
    ax2 = ax.twinx()
    ax2.grid(False)
    ln2 = ax2.plot(setpoints, [m.recovery * 100 for m in sp],
                   "-s", ms=4, color="C2", label="recovery")
    ln3 = ax2.plot(setpoints, [m.purity_si_pct for m in sp],
                   "-^", ms=4, color="C0", label="Si purity")
    ax2.set_ylabel("recovery / purity [%]")
    ax.set_title("Temperature trade-off (r = 1.95)")
    lns = ln1 + ln2 + ln3
    ax.legend(lns, [l.get_label() for l in lns], fontsize=8, loc="center right")

    savefig(fig, FIGURES_DIR / "furnace_regime.png")

    op = pid_heat(2150, 1.95)
    metrics = {
        "operating_point": {"T_set_C": 2150, "charge_ratio": 1.95, "electrode_depth": 0.65},
        "specific_energy_kwh_per_ton": op.specific_energy_kwh_per_ton,
        "purity_si_pct": op.purity_si_pct,
        "recovery": op.recovery,
        "alloy_mass_kg": op.alloy_mass_kg,
        "peak_temperature_C": op.peak_temperature_K - 273.0,
    }
    save_json(metrics, METRICS_DIR / "furnace_regime.json")
    print(f"Operating point: SEC={op.specific_energy_kwh_per_ton:.0f} kWh/ton, "
          f"Si={op.purity_si_pct:.1f}%, recovery={op.recovery:.2f}")
    print("Saved", FIGURES_DIR / "furnace_regime.png")


if __name__ == "__main__":
    main()
