"""Physics-informed neural network (PINN) for the furnace thermal dynamics.

To keep the PINN demonstration self-contained, fast, and clearly interpretable,
it targets a *reduced one-state thermal model* of the furnace -- a lumped energy
balance with a linear heat-loss term and a temperature-activated (sigmoidal)
endothermic reaction sink:

    C dT/dt = P(t) - U (T - T_amb) - Q_rxn(T),
    Q_rxn(T) = q0 * sigmoid((T - T_on) / w_on).

This is the scalar reduction of the full species-resolved model in
:mod:`src.furnace_model`.  We use it to demonstrate two canonical PINN tasks:

1. **Forward modelling** -- reconstruct the full temperature trajectory T(t)
   from only a handful of sparse, noisy "thermocouple" samples, with the ODE
   residual (via autograd) regularising the fit.
2. **Inverse problem** -- treat the heat-loss coefficient ``U`` as unknown and
   recover it jointly with the trajectory from the same sparse data.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.integrate import solve_ivp

from .config import T_AMB


@dataclass(frozen=True)
class ThermalParams:
    """Ground-truth parameters of the reduced thermal model."""

    C: float = 2.10e6        # effective heat capacity [J/K]
    U_true: float = 1500.0   # heat-loss coefficient [W/K]  (inverse target)
    q0: float = 2.50e6       # endothermic reaction sink magnitude [W]
    T_on: float = 2000.0     # reaction onset temperature [K]
    w_on: float = 120.0      # onset width [K]
    t_max: float = 6000.0    # horizon [s]
    Theta_s: float = 2300.0  # temperature scale for non-dimensionalisation [K]
    P_ref: float = 5.0e6     # power scale for residual normalisation [W]
    P_hi: float = 6.0e6      # plateau power [W]
    P_lo: float = 2.0e6      # tap-down power [W]
    t_ramp: float = 1500.0   # ramp duration [s]
    t_drop: float = 4500.0   # power tap-down time [s]


def power_schedule(t: np.ndarray | float, p: ThermalParams) -> np.ndarray | float:
    """Known electrical power forcing P(t): ramp -> hold -> tap-down."""
    t = np.asarray(t, dtype=np.float64)
    ramp = p.P_hi * np.clip(t / p.t_ramp, 0.0, 1.0)
    out = np.where(t < p.t_drop, ramp, p.P_lo)
    return out


def _q_rxn(T: np.ndarray | float, p: ThermalParams) -> np.ndarray | float:
    return p.q0 / (1.0 + np.exp(-(T - p.T_on) / p.w_on))


def simulate_truth(p: ThermalParams, n: int = 600, T0: float = T_AMB
                   ) -> Tuple[np.ndarray, np.ndarray]:
    """Integrate the ground-truth reduced ODE with SciPy; return (t, T)."""

    def rhs(t, y):
        T = y[0]
        dT = (power_schedule(t, p) - p.U_true * (T - T_AMB) - _q_rxn(T, p)) / p.C
        return [dT]

    t_eval = np.linspace(0.0, p.t_max, n)
    sol = solve_ivp(rhs, (0.0, p.t_max), [T0], t_eval=t_eval, rtol=1e-7, atol=1e-6)
    return sol.t, sol.y[0]


def make_dataset(
    p: ThermalParams, n_points: int = 18, noise_K: float = 15.0, seed: int = 0,
) -> Dict[str, np.ndarray]:
    """Sample sparse, noisy temperature observations from the ground truth."""
    rng = np.random.default_rng(seed)
    t_dense, T_dense = simulate_truth(p)
    # Spread sample times over the horizon (avoid the trivial t=0 point).
    t_obs = np.sort(rng.uniform(p.t_max * 0.03, p.t_max, size=n_points))
    T_obs = np.interp(t_obs, t_dense, T_dense) + rng.normal(0.0, noise_K, size=n_points)
    return {
        "t_obs": t_obs,
        "T_obs": T_obs,
        "t_dense": t_dense,
        "T_dense": T_dense,
        "T0": float(T_dense[0]),
    }


class PINN(nn.Module):
    """MLP mapping normalised time tau in [0,1] to scaled temperature theta."""

    def __init__(self, hidden: int = 32, depth: int = 3) -> None:
        super().__init__()
        layers: List[nn.Module] = [nn.Linear(1, hidden), nn.Tanh()]
        for _ in range(depth - 1):
            layers += [nn.Linear(hidden, hidden), nn.Tanh()]
        layers += [nn.Linear(hidden, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, tau: torch.Tensor) -> torch.Tensor:
        return self.net(tau)


def _theta_to_T(theta: torch.Tensor, p: ThermalParams) -> torch.Tensor:
    return T_AMB + p.Theta_s * theta


def physics_residual(
    model: PINN, t_coll: torch.Tensor, U: torch.Tensor, p: ThermalParams
) -> torch.Tensor:
    """Normalised ODE residual at collocation times (seconds)."""
    t_coll = t_coll.clone().requires_grad_(True)
    tau = (t_coll / p.t_max).unsqueeze(-1)
    theta = model(tau).squeeze(-1)
    T = _theta_to_T(theta, p)
    dT_dt = torch.autograd.grad(
        T, t_coll, grad_outputs=torch.ones_like(T), create_graph=True
    )[0]
    P = torch.as_tensor(power_schedule(t_coll.detach().numpy(), p), dtype=torch.float32)
    q_rxn = p.q0 / (1.0 + torch.exp(-(T - p.T_on) / p.w_on))
    res = p.C * dT_dt - (P - U * (T - T_AMB) - q_rxn)
    return res / p.P_ref


def train_pinn(
    data: Dict[str, np.ndarray],
    p: ThermalParams,
    inverse: bool = False,
    U_init: float = 1.0,
    n_collocation: int = 100,
    iters: int = 4000,
    lr: float = 5e-3,
    w_phys: float = 0.05,
    w_ic: float = 1.0,
    hidden: int = 32,
    seed: int = 0,
) -> Dict[str, object]:
    """Train a PINN in forward (``inverse=False``) or inverse mode.

    In inverse mode the heat-loss coefficient ``U`` is a trainable parameter
    (initialised to ``U_init * U_true``) recovered jointly with the trajectory.
    """
    torch.manual_seed(seed)
    model = PINN(hidden=hidden)

    if inverse:
        # Parametrise U as U_true * exp(raw) so it stays positive; init off-truth.
        raw_U = nn.Parameter(torch.tensor(float(np.log(U_init)), dtype=torch.float32))
        params = list(model.parameters()) + [raw_U]
    else:
        raw_U = None
        params = list(model.parameters())
    opt = torch.optim.Adam(params, lr=lr)

    t_obs = torch.as_tensor(data["t_obs"], dtype=torch.float32)
    theta_obs = torch.as_tensor(
        (data["T_obs"] - T_AMB) / p.Theta_s, dtype=torch.float32
    )
    tau_obs = (t_obs / p.t_max).unsqueeze(-1)
    theta0 = torch.tensor((data["T0"] - T_AMB) / p.Theta_s, dtype=torch.float32)
    t_coll = torch.linspace(0.0, p.t_max, n_collocation)

    history = {"loss": [], "data": [], "phys": [], "U": []}
    for it in range(iters):
        U = (p.U_true * torch.exp(raw_U)) if inverse else torch.tensor(p.U_true)

        theta_pred = model(tau_obs).squeeze(-1)
        data_loss = ((theta_pred - theta_obs) ** 2).mean()
        ic_loss = (model(torch.zeros(1, 1)).squeeze() - theta0) ** 2
        res = physics_residual(model, t_coll, U, p)
        phys_loss = (res ** 2).mean()
        loss = data_loss + w_phys * phys_loss + w_ic * ic_loss

        opt.zero_grad()
        loss.backward()
        opt.step()

        history["loss"].append(loss.item())
        history["data"].append(data_loss.item())
        history["phys"].append(phys_loss.item())
        history["U"].append(float(U.item()))

    # Dense prediction for plotting / error metrics.
    with torch.no_grad():
        tau_dense = torch.as_tensor(
            data["t_dense"] / p.t_max, dtype=torch.float32
        ).unsqueeze(-1)
        T_pred = _theta_to_T(model(tau_dense).squeeze(-1), p).numpy()

    rmse = float(np.sqrt(np.mean((T_pred - data["T_dense"]) ** 2)))
    out = {
        "model": model,
        "history": history,
        "T_pred_dense": T_pred,
        "rmse_K": rmse,
        "U_final": history["U"][-1],
        "U_true": p.U_true,
    }
    return out
