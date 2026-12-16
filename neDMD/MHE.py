"""Moving horizon estimation (MHE) of the noise on unseen validation data (Remark 3).

Run from a case-study folder (it reads config.py, AB/ and Validation_Z_Data/ there).

With (A, B) fixed from neDMD.py, the noise sequence e_k of every validation
trajectory is estimated in two stages
    1. initial horizon of d_0 steps, solved with the neDMD objective (Eq. 14)
    2. sliding window of d_w steps, solved with the MHE objective (Eq. 29) and warm-started
       from the previous window; the first entry of each window is kept and the last
       window is kept in full
Both stages use gradient descent with Armijo backtracking (Eq. 19), so a step is only
taken if it decreases the objective. The objectives are nonconvex in e, so every new
noise entry is first initialized by a coarse grid search over e for that time step
(grid_initial_guess) and then refined jointly over the horizon.
All validation trajectories are processed in parallel.

Input
    AB/A.csv, AB/B.csv
    Validation_Z_Data/val_z.csv, val_z_prime.csv
Output
    MHE_ej_data/e.csv   estimated noise for all validation time steps
"""
import os

import numpy as np

from nedmd_core import (NoiseBasis, armijo_descent, grid_initial_guess, load_config, mhe_gradient,
                        mhe_objective, nedmd_gradient, nedmd_objective)

cfg = load_config()

#############################################################################################################################################################################
#Validation data and identified model
val_z_matrix = np.loadtxt(os.path.join('Validation_Z_Data', 'val_z.csv'), delimiter=',')
val_z_prime_matrix = np.loadtxt(os.path.join('Validation_Z_Data', 'val_z_prime.csv'), delimiter=',')
AT_matrix = np.loadtxt(os.path.join('AB', 'A.csv'), delimiter=',')
BT_matrix = np.loadtxt(os.path.join('AB', 'B.csv'), delimiter=',')

N = cfg.TRIAL_LENGTH
q = cfg.NOISE_DIM
p = val_z_matrix.shape[1]
num_trials = val_z_matrix.shape[0] // N  # Number of validation trajectories
basis = NoiseBasis(cfg.PSI_DEGREE, cfg.ZETA, q)
d0, dw = cfg.HORIZON_INIT, cfg.HORIZON_LENGTH

# Residual Z' - Z A^T for every trajectory, shape (num_trials, N, p)
R_all = (val_z_prime_matrix - val_z_matrix @ AT_matrix).reshape(num_trials, N, p)

armijo = dict(eta0=cfg.ETA0, a=cfg.ARMIJO_A, rho=cfg.ARMIJO_RHO, max_backtracks=cfg.MAX_BACKTRACKS)
grid = dict(grid_range=cfg.GRID_RANGE, grid_points=cfg.GRID_POINTS)

E_est = np.zeros((num_trials, N, q))

#############################################################################################################################################################################
# Stage 1: initial horizon, neDMD objective (Eq. 14) with N = d_0
R0 = R_all[:, :d0, :]
E0 = grid_initial_guess(R0, BT_matrix, basis, **grid)
E0, _, _ = armijo_descent(
    E0,
    fun=lambda X: nedmd_objective(X, R0, BT_matrix, basis, cfg.BETA),
    grad=lambda X: nedmd_gradient(X, R0, BT_matrix, basis, cfg.BETA),
    tol=cfg.INIT_TOL, max_iter=cfg.INIT_MAX_ITER, **armijo,
)
E_est[:, :d0] = E0

#############################################################################################################################################################################
# Stage 2: sliding window, MHE objective (Eq. 29)
window = None
for horizon_start in range(d0, N - dw + 1):
    Rw = R_all[:, horizon_start:horizon_start + dw, :]

    if window is None:
        # First window: grid initialization of every entry
        window = grid_initial_guess(Rw, BT_matrix, basis, **grid)
    else:
        # Warm start: shift the previous window by one step and initialize the new entry on the grid
        new_entry = grid_initial_guess(Rw[:, -1:, :], BT_matrix, basis, **grid)
        window = np.concatenate((window[:, 1:], new_entry), axis=1)

    window, _, _ = armijo_descent(
        window,
        fun=lambda X: mhe_objective(X, Rw, BT_matrix, basis),
        grad=lambda X: mhe_gradient(X, Rw, BT_matrix, basis),
        tol=cfg.MHE_TOL, max_iter=cfg.MHE_MAX_ITER, **armijo,
    )
    E_est[:, horizon_start] = window[:, 0]

    if (horizon_start - d0) % 100 == 0:
        print(f"Window starting at step {horizon_start} of {N - dw}")

# Last window: keep the remaining entries as well
E_est[:, N - dw:] = window

os.makedirs('MHE_ej_data', exist_ok=True)
np.savetxt(os.path.join('MHE_ej_data', 'e.csv'), E_est.reshape(-1, q), delimiter=',')
print(f"Noise estimated for {num_trials} validation trajectories")
