"""Sanity checks for the PINN forward/inverse demonstrations (reduced iters)."""
import numpy as np

from src.config import set_global_seed
from src.pinn import ThermalParams, make_dataset, simulate_truth, train_pinn


def test_ground_truth_trajectory_is_physical():
    p = ThermalParams()
    t, T = simulate_truth(p, n=200)
    assert t[0] == 0.0 and abs(t[-1] - p.t_max) < 1e-6
    assert np.all(np.isfinite(T))
    # Heats up well past the reaction onset, then cools after the power tap-down.
    assert T.max() > p.T_on
    assert T[-1] < T.max()


def test_dataset_shapes_and_noise():
    p = ThermalParams()
    data = make_dataset(p, n_points=18, noise_K=15.0, seed=1)
    assert data["t_obs"].shape == (18,)
    assert data["T_obs"].shape == (18,)
    assert data["t_dense"].shape[0] == data["T_dense"].shape[0]


def test_forward_reconstruction_is_accurate():
    set_global_seed()
    p = ThermalParams()
    data = make_dataset(p, n_points=18, noise_K=15.0, seed=1)
    out = train_pinn(data, p, inverse=False, iters=1500)
    assert out["rmse_K"] < 60.0  # loose; full run reaches ~20 K


def test_inverse_recovers_heat_loss_coefficient():
    set_global_seed()
    p = ThermalParams()
    data = make_dataset(p, n_points=18, noise_K=15.0, seed=1)
    out = train_pinn(data, p, inverse=True, U_init=0.5, iters=2500)
    err = abs(out["U_final"] - out["U_true"]) / out["U_true"]
    assert err < 0.15  # within 15%; full run reaches < 1%
