"""Reduced-order dynamic simulator of a ferrosilicon (FeSi-75) submerged-arc
furnace (SAF).

The model is a lumped energy + species balance for a single tap/heat cycle.
It is a *transparent surrogate* used to generate all synthetic data in this
repository; it is **not** fitted to, and contains no, proprietary plant data.

State vector ``y`` (SI units, per heat)
    y[0] = T        furnace/bath temperature              [K]
    y[1] = a        silica (SiO2) remaining                [mol]
    y[2] = c        carbon (C) remaining                   [mol]
    y[3] = n_Si     elemental silicon produced (alloy)     [mol]
    y[4] = n_SiC    silicon carbide formed (impurity)      [mol]
    y[5] = n_loss   silica lost as SiO(g) fume             [mol]
    y[6] = E        cumulative electrical energy input     [J]

Governing equations (see docs/methods.md for the full derivation)

    C_th dT/dt = eta(h) P_elec - Q_loss(T, h)
                 - (dH1 r1 + dH2 r2 + dH3 r3)

with three temperature-activated (Arrhenius) reaction channels competing for
the silica inventory:

    R1  SiO2 + 2C -> Si  + 2CO     productive reduction   (rate r1)
    R2  SiO2 + 3C -> SiC + 2CO     carbide formation      (rate r2, excess C)
    R3  SiO2 +  C -> SiO(g) + CO   silica fuming / loss   (rate r3, scarce C / hot)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import numpy as np

from .config import (
    DH_R1,
    DH_R2,
    DH_R3,
    J_PER_KWH,
    M_C,
    M_FE,
    M_SI,
    M_SIC,
    PARAMS,
    R_GAS,
    T_AMB,
    FurnaceParams,
)

# State indices.
T_IDX, A_IDX, C_IDX, SI_IDX, SIC_IDX, LOSS_IDX, E_IDX = range(7)
STATE_DIM = 7

_EPS = 1e-9


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def immersion_saturation(h: float, p: FurnaceParams) -> float:
    """Electrode-immersion saturation in [0, 1) (0 = shallow, ->1 = deep)."""
    return 1.0 - np.exp(-max(h, 0.0) / p.h_eff)


def coupling_efficiency(h: float, p: FurnaceParams) -> float:
    """Fraction of electrical power delivered to the reaction zone."""
    s = immersion_saturation(h, p)
    return 0.55 + (p.eta_max - 0.55) * s


def heat_loss(T: float, h: float, p: FurnaceParams) -> float:
    """Conductive + radiative heat loss [W].

    Deeper electrode immersion buries the arc (less top-surface radiation) but
    couples more heat into the hearth (more conduction), giving an interior
    optimum in immersion depth.
    """
    s = immersion_saturation(h, p)
    cond = p.U_loss * (1.0 + 7.0 * s * s) * (T - T_AMB)  # deeper -> more hearth conduction
    rad = p.sigma_eff * (1.0 - 0.5 * s) * (T ** 4 - T_AMB ** 4)  # deeper -> less top radiation
    return cond + rad


def reaction_rates(
    T: float, a: float, c: float, p: FurnaceParams
) -> Tuple[float, float, float]:
    """Return the three reaction rates (r1, r2, r3) in [mol/s].

    All rates are proportional to the remaining silica ``a`` (self-limiting as
    the charge is consumed) and gated by carbon availability.
    """
    a = max(a, 0.0)
    c = max(c, 0.0)
    inv_RT = 1.0 / (R_GAS * max(T, 1.0))

    k1 = p.A1 * np.exp(-p.Ea1 * inv_RT)
    k2 = p.A2 * np.exp(-p.Ea2 * inv_RT)
    k3 = p.A3 * np.exp(-p.Ea3 * inv_RT)

    ratio = c / (a + _EPS)                       # local C/SiO2 molar ratio
    phi_c = c / (c + p.Kc)                       # carbon availability gate
    psi = _sigmoid(p.beta_excess * (ratio - p.sic_ratio_threshold))  # SiC switch
    chi = p.Kc_loss / (c + p.Kc_loss)            # fuming gate (carbon scarcity)

    r1 = k1 * a * phi_c
    r2 = k2 * a * psi
    r3 = k3 * a * chi
    return r1, r2, r3


def derivatives(
    y: np.ndarray, P_elec: float, h_elec: float, p: FurnaceParams
) -> np.ndarray:
    """Right-hand side dy/dt of the furnace ODE system."""
    T, a, c = y[T_IDX], y[A_IDX], y[C_IDX]
    r1, r2, r3 = reaction_rates(T, a, c, p)

    q_in = coupling_efficiency(h_elec, p) * P_elec
    q_loss = heat_loss(T, h_elec, p)
    q_rxn = DH_R1 * r1 + DH_R2 * r2 + DH_R3 * r3

    dy = np.zeros(STATE_DIM)
    dy[T_IDX] = (q_in - q_loss - q_rxn) / p.C_th
    dy[A_IDX] = -(r1 + r2 + r3)            # silica consumed by all channels
    dy[C_IDX] = -(2.0 * r1 + 3.0 * r2 + r3)
    dy[SI_IDX] = r1
    dy[SIC_IDX] = r2
    dy[LOSS_IDX] = r3
    dy[E_IDX] = P_elec                      # electrical energy meter
    return dy


def rk4_step(
    y: np.ndarray, P_elec: float, h_elec: float, dt: float, p: FurnaceParams
) -> np.ndarray:
    """One classical Runge-Kutta-4 integration step, with non-negativity clamp."""
    k1 = derivatives(y, P_elec, h_elec, p)
    k2 = derivatives(y + 0.5 * dt * k1, P_elec, h_elec, p)
    k3 = derivatives(y + 0.5 * dt * k2, P_elec, h_elec, p)
    k4 = derivatives(y + dt * k3, P_elec, h_elec, p)
    y_next = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    # Physical clamps: inventories and energy cannot go negative.
    y_next[A_IDX:E_IDX] = np.maximum(y_next[A_IDX:E_IDX], 0.0)
    y_next[T_IDX] = max(y_next[T_IDX], T_AMB)
    return y_next


@dataclass
class HeatMetrics:
    """Outcome of a completed heat."""

    specific_energy_kwh_per_ton: float
    purity_si_pct: float
    recovery: float
    alloy_mass_kg: float
    energy_kwh: float
    peak_temperature_K: float
    final_temperature_K: float
    sic_fraction_pct: float


def alloy_composition(y: np.ndarray, p: FurnaceParams) -> Dict[str, float]:
    """Convert a furnace state into tapped-alloy masses [kg]."""
    mass_si = y[SI_IDX] * M_SI
    mass_fe = p.fe_mass_design
    mass_sic = p.sic_to_alloy * y[SIC_IDX] * M_SIC
    mass_c = p.c_entrain * y[C_IDX] * M_C
    alloy = mass_si + mass_fe + mass_sic + mass_c
    return {
        "mass_si": mass_si,
        "mass_fe": mass_fe,
        "mass_sic": mass_sic,
        "mass_c": mass_c,
        "alloy_mass": alloy,
    }


def compute_metrics(y: np.ndarray, peak_T: float, p: FurnaceParams) -> HeatMetrics:
    comp = alloy_composition(y, p)
    alloy = comp["alloy_mass"]
    energy_kwh = y[E_IDX] / J_PER_KWH
    sec = energy_kwh / max(alloy / 1000.0, _EPS)
    purity = 100.0 * comp["mass_si"] / max(alloy, _EPS)
    recovery = y[SI_IDX] / max(p.n_sio2_0, _EPS)
    sic_frac = 100.0 * comp["mass_sic"] / max(alloy, _EPS)
    return HeatMetrics(
        specific_energy_kwh_per_ton=sec,
        purity_si_pct=purity,
        recovery=recovery,
        alloy_mass_kg=alloy,
        energy_kwh=energy_kwh,
        peak_temperature_K=peak_T,
        final_temperature_K=y[T_IDX],
        sic_fraction_pct=sic_frac,
    )


def initial_state(charge_ratio: float, p: FurnaceParams, T0: float = T_AMB) -> np.ndarray:
    """Build the initial state for a heat with carbon/silica molar ratio ``r``."""
    y = np.zeros(STATE_DIM)
    y[T_IDX] = T0
    y[A_IDX] = p.n_sio2_0
    y[C_IDX] = charge_ratio * p.n_sio2_0
    return y


def simulate_heat(
    power_w: Callable[[float], float] | float,
    charge_ratio: float = 1.9,
    electrode_depth: float = 0.5,
    duration_s: float = 9000.0,
    dt: float = 30.0,
    T0: float = T_AMB,
    p: Optional[FurnaceParams] = None,
    record: bool = True,
) -> Tuple[HeatMetrics, Optional[np.ndarray]]:
    """Integrate a complete heat under a (possibly time-varying) power schedule.

    Parameters
    ----------
    power_w
        Either a constant power [W] or a callable ``t -> power [W]``.
    charge_ratio
        Carbon/silica molar ratio of the charge (stoichiometric R1 = 2.0).
    electrode_depth
        Normalised electrode immersion in ~[0, 1].
    """
    p = p or PARAMS
    power_fn = power_w if callable(power_w) else (lambda _t: float(power_w))

    n_steps = int(round(duration_s / dt))
    y = initial_state(charge_ratio, p, T0)
    peak_T = y[T_IDX]

    traj = np.zeros((n_steps + 1, STATE_DIM + 1)) if record else None
    if record:
        traj[0, 0] = 0.0
        traj[0, 1:] = y

    for i in range(n_steps):
        t = i * dt
        P = power_fn(t)
        y = rk4_step(y, P, electrode_depth, dt, p)
        peak_T = max(peak_T, y[T_IDX])
        if record:
            traj[i + 1, 0] = t + dt
            traj[i + 1, 1:] = y

    metrics = compute_metrics(y, peak_T, p)
    return metrics, traj
