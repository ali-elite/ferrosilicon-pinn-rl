"""Global configuration: reproducible seeds, physical constants, and paths.

Everything in this repository is driven by synthetic, seeded data. Import
``set_global_seed`` at the top of every entry-point script so that runs are
bit-for-bit reproducible on CPU.
"""
from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
METRICS_DIR = RESULTS_DIR / "metrics"
DATA_DIR = ROOT / "data"

for _d in (FIGURES_DIR, METRICS_DIR, DATA_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
SEED = 20230819  # date stamp of the original plant visit; arbitrary but fixed.


def set_global_seed(seed: int = SEED) -> None:
    """Seed Python, NumPy and (if available) PyTorch for reproducible CPU runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:  # torch is optional for the pure-physics utilities.
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:  # pragma: no cover - torch always present in this repo.
        pass


# --------------------------------------------------------------------------- #
# Physical constants
# --------------------------------------------------------------------------- #
R_GAS = 8.314462618  # J / (mol K), universal gas constant
T_AMB = 300.0  # K, ambient/reference temperature
J_PER_KWH = 3.6e6  # joule per kilowatt-hour

# Molar masses [kg / mol]
M_SI = 0.0280855
M_FE = 0.0558450
M_SIO2 = 0.0600843
M_C = 0.0120107
M_SIC = 0.0401017

# Standard reaction enthalpies [J / mol of SiO2 consumed], endothermic (+).
#   R1  SiO2 + 2C -> Si  + 2CO   (productive reduction)
#   R2  SiO2 + 3C -> SiC + 2CO   (carbide formation, parasitic)
#   R3  SiO2 +  C -> SiO(g) + CO (silica fuming / loss, parasitic)
DH_R1 = 6.90e5
DH_R2 = 6.17e5
DH_R3 = 7.00e5


@dataclass(frozen=True)
class FurnaceParams:
    """Calibrated parameters of the reduced-order FeSi-75 SAF surrogate.

    The values were tuned (see ``scripts/calibrate.py``) so that a sensible
    operating point reproduces the FeSi-75 regime reported by Etemadi et al.
    (2023): specific energy ~8000-9000 kWh/ton at ~75 wt% Si.  They do **not**
    come from proprietary plant data.
    """

    # Effective thermal mass of bath + participating lining [J / K].
    C_th: float = 2.10e6

    # Heat-loss coefficients (conduction ~linear, radiation ~T^4).
    U_loss: float = 70.0           # W / K
    sigma_eff: float = 0.62e-8     # W / K^4 (lumped emissivity * area * Stefan-Boltzmann)

    # Electrical coupling efficiency vs. electrode immersion depth.
    eta_max: float = 0.92
    h_eff: float = 0.45            # immersion scale [-]

    # Arrhenius pre-factors [1/s] and activation energies [J/mol].
    A1: float = 8.00e4
    Ea1: float = 3.45e5            # productive reduction
    A2: float = 5.00e3
    Ea2: float = 3.35e5            # SiC formation
    A3: float = 1.00e5
    Ea3: float = 4.30e5            # SiO fuming (steep -> overheating penalty)

    # Kinetic gates.
    Kc: float = 6.0e3              # carbon half-saturation [mol]
    sic_ratio_threshold: float = 2.35  # C/SiO2 ratio above which SiC forms
    beta_excess: float = 10.0      # sharpness of excess-carbon -> SiC switch
    Kc_loss: float = 9.0e3         # carbon scarcity scale for fuming [mol]

    # Charge / batch definition (per tap/heat cycle).
    n_sio2_0: float = 3.00e4       # mol silica charged
    fe_mass_design: float = 265.0  # kg Fe charged (sets FeSi-75 stoichiometry)

    # Entrainment of impurities into the tapped alloy.
    sic_to_alloy: float = 1.00     # fraction of SiC reporting to alloy
    c_entrain: float = 0.05        # fraction of residual C reporting to alloy


PARAMS = FurnaceParams()
