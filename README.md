# Intelligent control of a ferrosilicon submerged-arc furnace — a synthetic PINN + Observational-RL study

A reproducible, **fully synthetic** research repository that reconstructs and
simulates an undergraduate internship project: an *intelligent control system*
for a **ferrosilicon (FeSi-75) submerged-arc furnace (SAF)** that

1. models the furnace thermal + chemical dynamics with a **physics-informed
   neural network (PINN)**, and
2. learns an energy-saving control policy with **observational reinforcement
   learning (RL)** — behaviour-cloning a logged operator, then PPO fine-tuning —
   to **reduce specific energy consumption (kWh/ton)** while **maintaining or
   improving silicon purity (Si %)**.

> ### Data & ethics statement
> This repository uses **only synthetic, self-generated data** produced by a
> transparent reduced-order simulator (`src/furnace_model.py`). It contains **no
> proprietary company data and no PLC logs.** It is a synthetic *reconstruction*
> by **Ali Ghelichkhani** of an internship carried out at **Lotus Adli
> Ferroalloy** in collaboration with **Sharif University of Technology**. The
> original project had only ~two 10-day windows of plant PLC data — far too
> little to train the intended models — so this repository deliberately replaces
> that with a seeded, reproducible simulator. **Nothing here is industrially
> validated.**

---

## 1. Motivation

Ferrosilicon is produced by carbothermic reduction of quartz in an electric SAF
at bath temperatures above ~2000 °C:

```
SiO2 + 2 C  ->  Si  + 2 CO        (productive reduction, strongly endothermic)
Fe2O3 + 3 C ->  2 Fe + 3 CO
```

It is one of the most energy-intensive metallurgical processes (thousands of
kWh per ton). In current practice the furnace is steered **manually**: operators
hold conservative setpoints to guarantee product grade, which wastes energy and
introduces heat-to-heat inconsistency. The internship asked whether modern
scientific machine learning — PINNs for the physics and RL for the control —
could trim that energy without sacrificing purity. With essentially no usable
historical data, a faithful *simulator* is the only honest way to study the idea.

---

## 2. The physics model (reduced-order FeSi-75 SAF simulator)

A single tap/heat cycle is modelled as a lumped **energy + species balance** over
the state `(T, SiO2, C, Si, SiC, SiO_loss, E)`. Three temperature-activated
(Arrhenius) channels compete for the silica inventory `a`:

| channel | reaction | role |
|--------|----------|------|
| R1 | `SiO2 + 2C -> Si + 2CO`  | productive reduction |
| R2 | `SiO2 + 3C -> SiC + 2CO` | carbide formation (excess carbon ⇒ impurity) |
| R3 | `SiO2 + C -> SiO(g) + CO` | silica fuming / loss (carbon-scarce or overheated) |

**Energy balance**

```
C_th dT/dt = η(h) P_elec(t) − Q_loss(T, h) − (ΔH1 r1 + ΔH2 r2 + ΔH3 r3)
```

with electrode-immersion-dependent coupling efficiency `η(h)` and a
conduction + radiation loss `Q_loss(T,h)` whose immersion dependence yields an
interior optimum in electrode depth. The reaction rates
`r_i = k_i(T)·a·gate_i` use `k_i(T) = A_i exp(−E_{a,i}/RT)`; the fuming channel
R3 has the largest activation energy, so **overheating accelerates silicon
loss**. Full derivation: [`docs/methods.md`](docs/methods.md).

The parameters in `src/config.py` are calibrated (`scripts/calibrate.py`) to a
plausible FeSi-75 regime — **~8000–9800 kWh/ton at ~75 % Si** — reproducing the
intended trade-offs:

![Furnace operating regime](results/figures/furnace_regime.png)

* **Charge ratio (left):** purity peaks near the stoichiometric C/SiO₂ ≈ 1.95.
  Too little carbon ⇒ incomplete reduction (low recovery); too much ⇒ SiC ⇒
  purity collapses.
* **Temperature (right):** below ~2050 °C the reduction cannot complete (low
  recovery and purity); above the completion point, extra heat only burns energy.

This is consistent with the industrial FeSi-75 study of Etemadi et al. (2023).

---

## 3. PINN: forward modelling and inverse parameter recovery

The PINN targets the **scalar reduction** of the energy balance — a one-state
thermal model with a sigmoidal endothermic reaction sink:

```
C dT/dt = P(t) − U (T − T_amb) − q0 · sigmoid((T − T_on)/w_on)
```

A network `T̂_θ(t)` is trained on ~18 sparse, noisy "thermocouple" samples with
the ODE residual (computed by autograd) added to the loss.

| task | result |
|------|--------|
| **Forward** (U known): reconstruct `T(t)` from sparse noisy data | RMSE ≈ **8 K** over the full heat |
| **Inverse** (U unknown, init = 0.5 × true): recover the heat-loss coefficient | **< 1 %** error |

<p align="center">
  <img src="results/figures/pinn_forward_fit.png" width="48%"/>
  <img src="results/figures/pinn_inverse_recovery.png" width="48%"/>
</p>

The inverse case shows the defining PINN capability: an unknown physical
parameter is recovered from a handful of noisy points because the governing
equation regularises the otherwise ill-posed fit.

---

## 4. Observational RL: learning an energy-saving policy from a logged operator

### Environment
A Gymnasium-style environment (`src/rl_env.py`, no `gymnasium` dependency) wraps
the simulator. One episode is one heat (60 × 2-min control steps). The agent
observes 6 sensor signals and sets a 3-D continuous action — **power setpoint,
electrode depth, charge ratio**. Heat-to-heat disturbances (charge mass ±4 %,
blend, lining condition ±5 %) are sampled per episode, so the policy must be
robust. The reward minimises specific energy subject to a purity constraint.

### The observational pipeline (after Borsa et al., 2017)
1. **Log operator demonstrations** — a population of PID-on-temperature operators
   with varied setpoints/electrode/charge produces logged `(obs, action)` data.
2. **Behaviour cloning (BC)** — warm-start a policy network from the logged data.
3. **PPO fine-tuning** — improve the warm-started policy against the reward,
   discovering the energy-saving *complete-the-reduction-then-cut-power* schedule
   that the conservative operator never uses.

A compact PPO is implemented in pure PyTorch (`src/policies.py`) — no
`stable-baselines3` needed.

### Result

<!-- RL_RESULTS_START -->
| controller | specific energy (kWh/ton) | Si purity (%) | recovery | on-spec? |
|-----------|:--:|:--:|:--:|:--:|
| Expert (logged operator) | 9628 | 75.4 | 0.98 | ✅ |
| Behaviour cloning | 9547 | 75.5 | 0.98 | ✅ |
| **BC + PPO (observational)** | **9024** | **74.9** | **0.98** | ✅ |
| PPO from scratch (ablation) | 8437 | 73.8 | 0.97 | ❌ (below 74 %) |

**The observational learner cuts specific energy by ≈ 6 % versus the operator
baseline while holding purity on-spec (74.9 % ≈ the operator's 75.4 %).** It does
so by maintaining a steadier, lower bath temperature and cutting power once the
reduction is complete, instead of holding heat for the full tap (see the
trajectory figure).

Notably, **PPO trained *without* the observational warm-start reaches lower
nominal energy but drifts *below* the purity specification** (73.8 %): with no
operator prior it exploits the reward by under-cooking the heat. This is the
core argument for observational RL — the logged-operator demonstrations anchor
the policy in the safe, constraint-respecting region of behaviour.

*(Numbers are the committed reference run in `results/metrics/rl_metrics.json`.
Across seeds the reduction is ≈ 6–9 %, always on-spec; exact values shift at the
third significant figure run-to-run due to CPU multi-threaded floating-point
non-determinism — the conclusion is stable.)*
<!-- RL_RESULTS_END -->

<p align="center">
  <img src="results/figures/rl_comparison.png" width="80%"/>
</p>
<p align="center">
  <img src="results/figures/rl_learning_curves.png" width="80%"/>
</p>
<p align="center">
  <img src="results/figures/rl_trajectory.png" width="80%"/>
</p>

The learned policy reaches the same purity spec as the operator but cuts power
once the reduction is essentially complete (see the trajectory figure), removing
the wasteful holding of temperature. PPO trained from scratch under the same
budget is shown as an ablation of the observational warm-start.

---

## 5. Reproduce everything (CPU, a few minutes)

```bash
pip install -r requirements.txt     # numpy, scipy, torch (CPU), matplotlib
make reproduce                      # data -> furnace regime -> PINN -> RL
make test                           # sanity-check suite (pytest)
```

`make reproduce` runs, in order:

| step | script | output |
|------|--------|--------|
| data | `scripts/generate_data.py` | synthetic operator demos + PINN dataset (`data/`) |
| furnace | `scripts/calibrate.py` | operating-regime figure + metrics |
| PINN | `scripts/train_pinn.py` | forward fit + inverse recovery figures + metrics |
| RL | `scripts/train_rl.py` | learning curves, comparison, trajectory + metrics |

All randomness is seeded from `src/config.py::SEED`; runs are reproducible.

---

## 6. Repository layout

```
ferrosilicon-pinn-rl/
├── src/
│   ├── config.py         # seeds, physical constants, calibrated parameters
│   ├── furnace_model.py  # reduced-order ODE simulator (energy + species)
│   ├── pinn.py           # PINN model + reduced thermal ODE (forward & inverse)
│   ├── rl_env.py         # Gymnasium-style control environment
│   ├── policies.py       # expert PID baseline, actor-critic, BC, compact PPO
│   └── utils.py          # seeding, JSON I/O, plotting helpers
├── scripts/              # generate_data, calibrate, train_pinn, train_rl
├── docs/methods.md       # full derivation of the ODEs, PINN and RL formulations
├── tests/                # pytest sanity checks (physics, env, PINN)
├── results/              # figures + metrics JSON (regenerated by `make reproduce`)
├── requirements.txt · Makefile · LICENSE (MIT)
```

---

## 7. Limitations

This is a **simplified surrogate on synthetic data**, intended to demonstrate the
*methodology*, not to deliver a deployable controller. In particular:

* The furnace model is **zero-dimensional and lumped** — no spatial fields, no
  electrode/arc electrodynamics, no slag chemistry, no SiO recirculation,
  simplified iron reduction, and idealised tapping. Real SAFs are multiphase,
  3-D, and far stiffer.
* Parameters are **hand-calibrated to a plausible regime**, not fitted to plant
  measurements. Absolute numbers (kWh/ton, Si %) are *illustrative*.
* The PINN uses a **further-reduced one-state** thermal ODE for clarity and speed.
* The RL agent is trained and evaluated **entirely inside the same simulator**;
  there is no sim-to-real transfer and no industrial validation.
* The reported energy reduction is a property of *this* synthetic environment and
  its reward; it should be read as a proof-of-concept of the observational-RL
  workflow, not a performance guarantee.

The value of the repository is the **transparent, reproducible, end-to-end
pipeline** (physics → PINN → observational RL), which mirrors the internship's
intended methodology with honest, self-generated data.

---

## 8. References

1. Etemadi, A., Koohestani, H., & Tajally, M. (2023). *The effect of different
   carbon reductants on the production of ferrosilicon 75 % on an industrial
   scale in an electric arc furnace.* **Heliyon, 9(3), e13956.**
   https://doi.org/10.1016/j.heliyon.2023.e13956
2. Wang, H., Yang, Z., & Eric, H. (2020). *Modelling of ferroalloy production
   processes in the SAF and converter.* **Mineral Processing and Extractive
   Metallurgy, 129(2), 221–228.** https://doi.org/10.1080/25726641.2020.1714188
3. Cai, S., Mao, Z., Wang, Z., Yin, M., & Karniadakis, G. E. (2021).
   *Physics-informed neural networks (PINNs) for fluid mechanics: A review.*
   **arXiv:2105.09506.** https://doi.org/10.48550/arXiv.2105.09506
4. Cuomo, S., Di Cola, V. S., Giampaolo, F., Rozza, G., Raissi, M., & Piccialli,
   F. (2022). *Scientific Machine Learning Through Physics-Informed Neural
   Networks: Where we are and What's Next.* **Journal of Scientific Computing,
   92(3).** https://doi.org/10.1007/s10915-022-01939-z
5. Borsa, D., Piot, B., Munos, R., & Pietquin, O. (2017). *Observational learning
   by reinforcement learning.* **arXiv:1706.06617.**
   https://arxiv.org/abs/1706.06617

---

## 9. Author & acknowledgements

**Ali Ghelichkhani.** Synthetic reconstruction of an undergraduate internship at
**Lotus Adli Ferroalloy** in collaboration with **Sharif University of
Technology**. With thanks to the project supervisors and the R&D team. Released
under the MIT License. No proprietary or plant data is included.
