# Methods: derivation of the FeSi-75 SAF surrogate, PINN, and RL formulation

This document derives the governing equations of the reduced-order ferrosilicon
submerged-arc-furnace (SAF) simulator and specifies the PINN and reinforcement-
learning formulations. **All quantities are synthetic.** The model is a
transparent pedagogical surrogate calibrated to a *plausible* FeSi-75 operating
regime; it is not fitted to, and contains no, proprietary plant data.

---

## 1. Process background

Ferrosilicon (FeSi-75, ~75 wt% Si, balance Fe) is produced by **carbothermic
reduction** of quartz (SiO₂) with a carbon reductant in an electric SAF at bath
temperatures above ~2000 °C. The principal reactions are

$$
\mathrm{SiO_2 + 2\,C \rightarrow Si + 2\,CO} \qquad(\Delta H_1 \approx +690\ \mathrm{kJ/mol})
$$
$$
\mathrm{Fe_2O_3 + 3\,C \rightarrow 2\,Fe + 3\,CO}
$$

Two well-known parasitic channels govern yield and purity:

$$
\mathrm{SiO_2 + 3\,C \rightarrow SiC + 2\,CO} \qquad(\text{carbide formation, excess C})
$$
$$
\mathrm{SiO_2 + C \rightarrow SiO_{(g)} + CO} \qquad(\text{silica fuming / loss})
$$

Carbide formation consumes excess carbon and reports SiC to the alloy as an
impurity (lowering Si purity); silica fuming dominates when carbon is deficient
or the bath is overheated, lowering silicon recovery. The control levers are the
**electrical power** (electrode current), the **electrode immersion depth**, and
the **charge C/SiO₂ ratio** — exactly the levers exposed by the environment.

---

## 2. Reduced-order dynamic model

We model a single tap/heat cycle as a lumped (zero-dimensional) energy + species
balance. Let the state be

$$
\mathbf{y} = (T,\ a,\ c,\ n_{Si},\ n_{SiC},\ n_{loss},\ E),
$$

where $T$ is bath temperature [K], $a$ the silica inventory [mol], $c$ the carbon
inventory [mol], $n_{Si}, n_{SiC}, n_{loss}$ the moles of produced Si, SiC, and
fumed SiO, and $E$ the cumulative electrical energy [J].

### 2.1 Reaction kinetics

Each channel is temperature-activated (Arrhenius) and proportional to the
remaining silica $a$ (so the heat is self-limiting as the charge is consumed):

$$
k_i(T) = A_i \exp\!\left(-\frac{E_{a,i}}{R T}\right), \quad i \in \{1,2,3\}.
$$

The three rates [mol/s] are

$$
r_1 = k_1(T)\, a\, \underbrace{\frac{c}{c + K_c}}_{\text{carbon available}}, \qquad
r_2 = k_2(T)\, a\, \underbrace{\sigma\!\big(\beta(\tfrac{c}{a} - \rho_{SiC})\big)}_{\text{excess-carbon switch}}, \qquad
r_3 = k_3(T)\, a\, \underbrace{\frac{K_{c,\text{loss}}}{c + K_{c,\text{loss}}}}_{\text{carbon scarcity}},
$$

with $\sigma$ the logistic function and $\rho_{SiC}$ the C/SiO₂ ratio above which
carbide formation switches on. The activation energy of the fuming channel is the
largest ($E_{a,3} > E_{a,1}$), so **overheating accelerates silica loss** —
penalising wasted energy.

### 2.2 Species balances

$$
\dot a = -(r_1 + r_2 + r_3), \quad
\dot c = -(2 r_1 + 3 r_2 + r_3), \quad
\dot n_{Si} = r_1, \quad
\dot n_{SiC} = r_2, \quad
\dot n_{loss} = r_3 .
$$

### 2.3 Energy balance

$$
C_{th}\,\dot T = \eta(h)\,P_{elec}(t) \;-\; Q_{loss}(T, h) \;-\; \big(\Delta H_1 r_1 + \Delta H_2 r_2 + \Delta H_3 r_3\big),
$$

with effective thermal mass $C_{th}$ and electrical coupling efficiency that
increases with electrode immersion saturation $s(h) = 1 - e^{-h/h_{\text{eff}}}$:

$$
\eta(h) = 0.55 + (\eta_{\max} - 0.55)\, s(h).
$$

Heat loss combines conduction and radiation. Deeper immersion buries the arc
(less top-surface radiation) but couples more heat into the hearth (more
conduction), producing an **interior optimum** in immersion depth:

$$
Q_{loss}(T,h) = U_{loss}\big(1 + 7 s(h)^2\big)(T - T_{amb}) \;+\; \sigma_{\text{eff}}\big(1 - 0.5 s(h)\big)\big(T^4 - T_{amb}^4\big).
$$

The electrical-energy meter is simply $\dot E = P_{elec}(t)$.

### 2.4 Tapped alloy and performance metrics

The iron charge is fixed at $m_{Fe}$ (setting the FeSi-75 stoichiometry).
Silicon, the SiC impurity, and entrained residual carbon report to the alloy:

$$
m_{alloy} = m_{Si} + m_{Fe} + m_{SiC} + m_{C}, \qquad m_{Si} = n_{Si} M_{Si}, \ \ m_{SiC} = n_{SiC} M_{SiC}.
$$

The three reported outcomes are

$$
\text{Si purity} = 100\,\frac{m_{Si}}{m_{alloy}}\ [\%], \qquad
\text{recovery} = \frac{n_{Si}}{a_0}, \qquad
\text{SEC} = \frac{E/3.6\times10^6}{m_{alloy}/1000}\ \left[\frac{\mathrm{kWh}}{\mathrm{ton}}\right].
$$

The ODE is integrated with classical RK4. Calibration (`scripts/calibrate.py`)
places a sensible operating point at **~8000–9800 kWh/ton and ~75 % Si**,
consistent with the FeSi-75 industrial regime reported by Etemadi et al. (2023),
with the intended trade-offs: too little carbon ⇒ low recovery; too much carbon ⇒
SiC ⇒ low purity; overheating ⇒ wasted energy.

---

## 3. Physics-informed neural network (PINN)

For a fast, interpretable PINN demonstration we use the **scalar reduction** of
the energy balance — a one-state thermal model with a linear heat-loss term and a
sigmoidal endothermic reaction sink:

$$
C\,\frac{dT}{dt} = P(t) - U\,(T - T_{amb}) - Q_{rxn}(T), \qquad
Q_{rxn}(T) = \frac{q_0}{1 + e^{-(T - T_{on})/w_{on}}}.
$$

A network $\hat T_\theta(t)$ is trained on $N$ sparse, noisy temperature samples
$\{(t_i, T_i^{obs})\}$ with the ODE residual enforced at collocation points via
automatic differentiation:

$$
\mathcal{L}(\theta) = \underbrace{\frac{1}{N}\sum_i \big(\hat T_\theta(t_i) - T_i^{obs}\big)^2}_{\text{data}}
+ w_{ic}\,\big(\hat T_\theta(0) - T_0\big)^2
+ w_{phys}\,\frac{1}{M}\sum_j \mathcal{R}\big(t_j;\theta\big)^2,
$$
$$
\mathcal{R}(t;\theta) = \frac{1}{P_{ref}}\Big(C\,\tfrac{d\hat T_\theta}{dt} - \big[P(t) - U(T - T_{amb}) - Q_{rxn}(\hat T_\theta)\big]\Big).
$$

* **Forward problem** ($U$ known): reconstruct $T(t)$ over the full horizon from
  only ~18 noisy samples.
* **Inverse problem** ($U$ unknown): make the heat-loss coefficient $U$ a
  trainable parameter (parametrised as $U = U_{true}\,e^{\rho}$ to stay positive,
  initialised off-truth) and recover it jointly with the trajectory.

Temperatures are non-dimensionalised by $\Theta_s$ and time by $t_{max}$ for
conditioning; the residual is normalised by a reference power $P_{ref}$ so the
data and physics terms are comparable.

---

## 4. Control formulation (Observational RL)

### 4.1 Environment

A single heat is one episode of $N_{step}$ control intervals (default 60 × 2 min
= 2 h). The agent observes a 6-dimensional sensor vector

$$
o = \big(\tilde T,\ a/a_0,\ \widetilde{c/a},\ n_{SiC}/a_0,\ t/t_{end},\ E/E_{ref}\big),
$$

and issues a 3-dimensional continuous action in $[-1,1]^3$ mapped to electrical
power $P \in [0, P_{\max}]$, electrode depth $h \in [h_{lo}, h_{hi}]$, and a target
charge ratio $r$ (add-only coke trim). Heat-to-heat disturbances (charge mass
±4 %, blend, lining condition ±5 %) are sampled at reset, so the policy must be
robust and evaluation statistics are meaningful.

### 4.2 Reward

The reward is a dense "value-the-product, charge-for-the-energy" shaping plus a
terminal purity constraint:

$$
r_t = w_p\,\Delta\text{recovery}_t \cdot 100 \;-\; w_e\,\Delta E_t^{\mathrm{kWh}} \;-\; w_{oh}\,\big[(T - T_{oh})_+/100\big]^2,
$$

and, at the terminal step,

$$
r_T \mathrel{+}= \begin{cases}
\min\big(w_{pb}(\text{Si}\% - \text{target}),\ \text{cap}\big) & \text{Si}\% \ge \text{target} \\
- w_{pp}\,(\text{target} - \text{Si}\%) & \text{Si}\% < \text{target}.
\end{cases}
$$

At fixed product this is equivalent to minimising specific energy. The large
production weight $w_p$ ensures the agent always **completes** the reduction
(never cutting power early); the energy term then removes the wasteful holding of
temperature *after* the reaction is complete — the dominant inefficiency of the
naive operator.

### 4.3 Observational learning pipeline

Following the observational-RL idea of Borsa et al. (2017) — a learner improving
its policy from *logged behaviour of a more-informed agent* rather than explicit
imitation or reward inference — we:

1. **Log operator demonstrations.** A population of PID-on-temperature operators
   (varied setpoint, electrode depth, charge ratio, with action noise) produces
   logged $(o, a)$ trajectories.
2. **Behaviour-cloning warm-start.** A policy network is fit to the logged
   actions (MSE), giving a controller that reproduces operator behaviour.
3. **PPO fine-tuning.** The warm-started policy is improved by PPO against the
   environment reward, discovering the energy-saving complete-then-cut schedule.

We report the specific-energy reduction versus the operator baseline at
equal-or-better purity, and compare against PPO trained from scratch (no
warm-start) under an identical budget to quantify the value of the observational
prior.

---

## 5. Reproducibility

All randomness (NumPy, PyTorch, environment resets, data sampling) is seeded from
`src/config.py::SEED`. `make reproduce` regenerates every dataset, figure, and
metrics file from scratch on CPU.
