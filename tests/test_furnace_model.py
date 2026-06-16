"""Sanity checks for the reduced-order FeSi-SAF simulator."""
import numpy as np

from src.config import PARAMS, set_global_seed
from src.furnace_model import (
    A_IDX,
    E_IDX,
    SI_IDX,
    compute_metrics,
    initial_state,
    reaction_rates,
    simulate_heat,
)


def pid_heat(T_set_C, r, h=0.65, dur=7200.0, dt=30.0, kp=1.2e5):
    """Helper: temperature-controlled heat (operator-style)."""
    from src.furnace_model import T_IDX, rk4_step

    p = PARAMS
    y = initial_state(r, p)
    peak = y[T_IDX]
    for _ in range(int(dur / dt)):
        P = float(np.clip(kp * ((T_set_C + 273.0) - y[T_IDX]), 0.0, 9e6))
        y = rk4_step(y, P, h, dt, p)
        peak = max(peak, y[T_IDX])
    return compute_metrics(y, peak, p)


def test_metrics_in_physical_ranges():
    m = pid_heat(2200, 1.95)
    assert 0.0 <= m.purity_si_pct <= 100.0
    assert 0.0 <= m.recovery <= 1.0
    assert m.alloy_mass_kg > 0.0
    assert m.energy_kwh > 0.0


def test_realistic_fesi75_regime():
    """A sensible operating point lands in the FeSi-75 regime."""
    m = pid_heat(2150, 1.95)
    assert 7500.0 <= m.specific_energy_kwh_per_ton <= 10500.0
    assert 73.0 <= m.purity_si_pct <= 78.0
    assert m.recovery >= 0.85


def test_carbon_deficiency_lowers_recovery():
    """Too little carbon -> incomplete reduction -> lower recovery."""
    lean = pid_heat(2150, 1.70)
    good = pid_heat(2150, 1.95)
    assert lean.recovery < good.recovery


def test_carbon_excess_lowers_purity_via_sic():
    """Too much carbon -> SiC -> lower purity."""
    good = pid_heat(2150, 1.95)
    rich = pid_heat(2150, 2.30)
    assert rich.sic_fraction_pct > good.sic_fraction_pct
    assert rich.purity_si_pct < good.purity_si_pct


def test_overheating_wastes_energy():
    """Beyond the point of complete recovery, more heat only costs energy."""
    hot = pid_heat(2400, 1.95)
    mid = pid_heat(2150, 1.95)
    assert hot.specific_energy_kwh_per_ton > mid.specific_energy_kwh_per_ton


def test_more_power_raises_temperature():
    m_lo, _ = simulate_heat(3.0e6, charge_ratio=1.95, duration_s=3600, record=False)
    m_hi, _ = simulate_heat(7.0e6, charge_ratio=1.95, duration_s=3600, record=False)
    assert m_hi.peak_temperature_K > m_lo.peak_temperature_K


def test_energy_meter_monotonic_and_inventory_nonnegative():
    _, traj = simulate_heat(5.0e6, charge_ratio=1.95, duration_s=3600, record=True)
    energy = traj[:, 1 + E_IDX]
    assert np.all(np.diff(energy) >= 0.0)          # energy only accumulates
    assert np.all(traj[:, 1 + A_IDX] >= -1e-6)     # silica never negative
    assert np.all(traj[:, 1 + SI_IDX] >= -1e-6)    # produced Si never negative


def test_reaction_rates_increase_with_temperature():
    r_cold = reaction_rates(2000.0, 1.5e4, 3.0e4, PARAMS)[0]
    r_hot = reaction_rates(2600.0, 1.5e4, 3.0e4, PARAMS)[0]
    assert r_hot > r_cold


def test_determinism():
    set_global_seed()
    m1 = pid_heat(2150, 1.95)
    m2 = pid_heat(2150, 1.95)
    assert m1.specific_energy_kwh_per_ton == m2.specific_energy_kwh_per_ton
