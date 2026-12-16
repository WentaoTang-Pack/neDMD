# neDMD — Identification of Noisy Koopman Models

[![Paper](https://img.shields.io/badge/Comput.%20Chem.%20Eng.-10.1016%2Fj.compchemeng.2025.109366-blue)](https://doi.org/10.1016/j.compchemeng.2025.109366)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)

Python code for **noisy extended dynamic mode decomposition (neDMD)**, a data-driven Koopman modeling approach that identifies the lifted linear dynamics of a nonlinear system together with a model of the process noise. The noise distribution, its autocorrelation, and the governing equations are all assumed unknown.

This repository accompanies

> M. Woelk and W. Tang, "Identification of noisy Koopman models," *Computers & Chemical Engineering*, vol. 204, 109366, 2026. [doi:10.1016/j.compchemeng.2025.109366](https://doi.org/10.1016/j.compchemeng.2025.109366)

and contains both case studies of the paper, the Van der Pol oscillator (Section 5.1) and the four-stage binary distillation column (Section 5.2).

---

## Method overview

The states $x_k \in \mathbb{R}^n$ are lifted with a dictionary of observables $z_k = \varphi(x_k) \in \mathbb{R}^p$ (monomials up to degree $d_\Phi$). The process noise is modeled as a nonlinear transform $\psi$ of an underlying white noise $e_k \sim \mathcal{N}(0, I_q)$, which gives the semi-linear model

```math
z_{k+1} = A z_k + B\,\psi(e_k).
```

The noise basis uses tanh terms in place of plain monomials to avoid unbounded growth. For each noise channel $e_j$, $j = 1, \dots, q$,

```math
s(e_j) = \begin{bmatrix} e_j & e_j\tanh(\zeta e_j) & e_j\tanh^2(\zeta e_j) & \cdots & e_j\tanh^{d_\Psi}(\zeta e_j) \end{bmatrix}, \qquad
\psi(e) = \begin{bmatrix} 1 & s(e_1) & \cdots & s(e_q) \end{bmatrix}^\top ,
```

with a scaling parameter $\zeta > 0$ chosen from the range of the data.

Stacking the snapshots of all $M$ trajectories into $Z$, $Z'$, and $\Psi$ (Eqs. 9 and 10 in the paper), neDMD solves the regularized least-squares problem

```math
\min_{(A,B),\,\{e_k^{(i)}\}} \; \sum_{i=1}^{M} \left[ \frac{\beta}{2} \left\| Z_i' - \left( Z_i A^\top + \Psi_i B^\top \right) \right\|_F^2 \;+\; \sum_{k=0}^{N-1} \frac{-\ell\big(e_k^{(i)}\big)}{N} \right],
```

where $\ell$ is the Gaussian log-likelihood of the noise and $\beta$ weighs model fit against the likelihood of the noise. The problem is solved by block coordinate descent (Algorithm 1).

1. **System matrices.** For fixed noise, $(A, B)$ follow from a least-squares regression
```math
\begin{bmatrix} A^\top \\ B^\top \end{bmatrix} = \begin{bmatrix} Z & \Psi \end{bmatrix}^{\dagger} Z' .
```
2. **Noise sequence.** For fixed $(A, B)$, each $e_k$ is updated by gradient descent, with a separate Armijo step size $\eta_i$ for every trajectory $i$ (a step is taken only if $J_{\text{new}} \le J_{\text{current}} - a\,\eta_i \|\nabla J\|^2$)
```math
\nabla_{e_k} J = \frac{e_k}{N} - \beta \left( D_{e_k}\psi \right)^\top B^\top \left( Z' - \left( Z A^\top + \Psi B^\top \right) \right)^\top \varepsilon_k .
```
3. The two steps alternate until the training RMSE stops improving.

On unseen data, $(A, B)$ are kept fixed and the noise is estimated by **moving horizon estimation (MHE)** over a sliding window of length $d_w$,

```math
\min_{e_k} \; \sum_{k} \left\| z_{k+1} - \left( A z_k + B\,\psi(e_k) \right) \right\|^2 .
```

The objective of Eq. (29) is nonconvex in $e_k$. Each new entry of a window is therefore initialized by a coarse grid search over $e$ for that time step and then refined over the whole window by the same Armijo gradient descent.

The resulting one-step predictions are compared with vanilla eDMD, $A^\top = Z^{\dagger} Z'$.

---

## Repository structure

```
neDMD/
├── README.md
├── requirements.txt
├── neDMD/                         shared implementation of the method
│   ├── nedmd_core.py              noise basis, objectives, gradients, Armijo descent, MHE start
│   ├── dictionary_func.py         polynomial dictionary and snapshot matrices Z, Z'
│   ├── neDMD.py                   Algorithm 1, identifies A, B and the training noise
│   ├── MHE.py                     moving horizon estimation of the noise on validation data
│   └── Method_Comparison.py       test RMSE and prediction-error plots, eDMD vs. neDMD-MHE
├── Van_der_Pol/                   case study 1 (Section 5.1)
│   ├── config.py                  all settings of this case study
│   ├── Example_vdp_sim.py         simulator
│   └── RUN.py                     runs the full pipeline for this case
└── Binary_Distillation/           case study 2 (Section 5.2)
    ├── config.py
    ├── Example_dist_binary_sim.py
    └── RUN.py
```

The scripts in `neDMD/` hold no case-specific numbers. They read `config.py` from the folder they are run in and write their outputs there, so each case study keeps its own data and results.

### Data flow within a case folder

| Step | Script | Reads | Writes |
|---|---|---|---|
| 1 | `Example_*_sim.py` | `config.py` | `State Data/state_x{1..n}.csv` |
| 2 | `../neDMD/dictionary_func.py` | `State Data/` | `Z_Data/`, `Validation_Z_Data/`, `Training_Data/`, `Validation_Data/` |
| 3 | `../neDMD/neDMD.py` | `Z_Data/` | `AB/A.csv`, `AB/B.csv`, `AB/e.csv`, `Trials_Plot/` |
| 4 | `../neDMD/MHE.py` | `AB/`, `Validation_Z_Data/` | `MHE_ej_data/e.csv` |
| 5 | `../neDMD/Method_Comparison.py` | all of the above | `Result_Plots_Separate/` |

`AB/A.csv` and `AB/B.csv` store $A^\top$ and $B^\top$, in the orientation used in the regression above.

---

## Installation

```bash
git clone https://github.com/mwoelk236/neDMD.git
cd neDMD
pip install -r requirements.txt
```

Requires Python 3.9 or newer with NumPy, SciPy and Matplotlib.

## Usage

Run a full case study from its folder

```bash
cd Van_der_Pol            # or Binary_Distillation
python RUN.py
```

Single steps can be rerun from the same folder, for example `python ../neDMD/MHE.py` after changing an MHE setting in `config.py`.

Both simulators and `neDMD.py` fix a random seed (`SEED = 0` in `config.py`) so that runs are repeatable, and `MHE.py` is deterministic. Set `SEED = None` to draw a new realization. Exact numbers depend on the noise realization and on the NumPy and SciPy versions.

---

## Case study 1: Van der Pol oscillator

```math
\dot{x}_1 = x_2 + \sqrt{0.8}\,e_1, \qquad
\dot{x}_2 = \left(\mu + \sqrt{0.1}\,e_2\right)\left(1 - x_1^2\right)x_2 - x_1 + \sqrt{0.6}\,e_3,
```

with $\mu = 2$ and independent standard normal noise components $e_1, e_2, e_3$, held constant over each sampling interval. One hundred initial points are drawn uniformly in $[-1, 1] \times [-1, 1]$ and simulated for 10 s with a sampling time of 0.1 s (fixed-step RK4). The trajectories are split 80/20 into training and validation sets. `Example_vdp_sim.py` also plots the sampled orbits with and without noise (`State Data/Orbits.png`, Fig. 1 of the paper).

| Parameter | Symbol | Value |
|---|---|---|
| Number of trajectories | $M$ | 100 |
| Time steps per trajectory | $N$ | 100 |
| Dictionary degree | $d_\Phi$ | 5 |
| Noise dimension | $q$ | 3 |
| Noise basis degree | $d_\Psi$ | 5 |
| tanh scaling | $\zeta$ | 5 |
| Regularization weight | $\beta$ | $10^{-2}$ |
| MHE initial horizon and window | $d_0$, $d_w$ | 5, 5 |

Degree-5 monomials of states that reach $|x_2| \approx 5$ span several orders of magnitude, so this case divides every observable by its standard deviation on the training data (`NORMALIZE_OBSERVABLES = True`). The scaling does not change eDMD predictions, and all reported errors are converted back to original units.

## Case study 2: Binary distillation column

The four-tray methanol–ethanol column (Hammouri et al., 2002) has liquid compositions $x_1, \dots, x_4$ as states, with the feed on tray 3,

```math
\begin{aligned}
\dot{x}_1 &= \tfrac{V}{H_1}\left(y_2 - x_1\right), \\
\dot{x}_2 &= \tfrac{L}{H_2}\left(x_1 - x_2\right) + \tfrac{V}{H_2}\left(y_3 - y_2\right), \\
\dot{x}_3 &= \tfrac{F}{H_3}\left(u - x_3\right) + \tfrac{L}{H_3}\left(x_2 - x_3\right) + \tfrac{V}{H_3}\left(y_4 - y_3\right), \\
\dot{x}_4 &= \tfrac{F + L}{H_4}\left(x_3 - x_4\right) + \tfrac{V}{H_4}\left(x_4 - y_4\right),
\end{aligned}
\qquad y_i = \frac{\alpha x_i}{1 + (\alpha - 1) x_i}.
```

The feed composition $u(t) = -0.3 \sin\left(\pi t \sqrt{0.4}\, e_1 / 2\right) + 0.6$ is driven by a standard Gaussian white noise $e_1$ that is held constant over each sampling interval. The column parameters are set in `Example_dist_binary_sim.py`. Each of the 50 trajectories is simulated for 60 min with a sampling time of 0.1 min from a random initial condition, and the trajectories are split 40/10 into training and validation sets.

| Parameter | Symbol | Value |
|---|---|---|
| Number of trajectories | $M$ | 50 |
| Time steps per trajectory | $N$ | 600 |
| Dictionary degree | $d_\Phi$ | 2 |
| Noise dimension | $q$ | 1 |
| Noise basis degree | $d_\Psi$ | 5 |
| tanh scaling | $\zeta$ | 15 |
| Regularization weight | $\beta$ | $10^{-2}$ |
| MHE initial horizon and window | $d_0$, $d_w$ | 5, 5 |

### Settings common to both cases

| Parameter | Symbol | Value |
|---|---|---|
| Initial noise | $e_k$ | $\mathcal{U}[-0.1, 0.1]$ |
| Initial step size | $\eta$ | 1 |
| Armijo constant | $a$ | 0.1 |
| Step size reduction factor | $\rho$ | 0.9 |
| Training RMSE target | — | $10^{-3}$ |
| Relative RMSE change for stopping | — | $10^{-4}$ |

Hyperparameters $\beta$, $d_\Phi$ and $d_\Psi$ were selected by grid search and cross-validation (Remark 2 in the paper). All settings can be changed in the `config.py` of each case folder.

---

## Results

`Method_Comparison.py` prints the test RMSE of both methods over the lifted space $z$ and over the states $x$, writes them to `Result_Plots_Separate/test_rmse.txt`, and plots the prediction error of each state over the first five validation trajectories.

In the paper, neDMD-MHE reduces the test RMSE from $1.98 \times 10^{-2}$ (eDMD) to $1.04 \times 10^{-2}$ for the Van der Pol oscillator and from $2.17 \times 10^{-2}$ (eDMD) to $1.74 \times 10^{-3}$ for the distillation column.

---

## Implementation notes

- The training RMSE is the root mean square over all entries of $Z' - (Z A^\top + \Psi B^\top)$. Besides the target of $10^{-3}$, training stops once this RMSE changes by less than $10^{-4}$ (relative) between outer iterations.
- In MHE, every new noise entry is initialized by a grid search over $e \in [-1, 1]^q$ before the gradient refinement, which avoids local minima of Eq. (29).

---

## Citation

If you use this code, please cite

```bibtex
@article{woelk2026noisy,
  title   = {Identification of noisy {K}oopman models},
  author  = {Woelk, Moritz and Tang, Wentao},
  journal = {Computers \& Chemical Engineering},
  volume  = {204},
  pages   = {109366},
  year    = {2026},
  doi     = {10.1016/j.compchemeng.2025.109366}
}
```

## Acknowledgments

This work was supported by the American Chemical Society Petroleum Research Fund (Award #66911-DNI9) and by the National Science Foundation, Division of Chemical, Bioengineering, Environmental and Transport Systems (Award #2414369).

## Contact

Moritz Woelk, Department of Chemical and Biomolecular Engineering, North Carolina State University.
For questions about the code, please open an issue in this repository.
