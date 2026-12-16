"""Noisy extended dynamic mode decomposition (neDMD), Algorithm 1 in the paper.

Run from a case-study folder (it reads config.py and Z_Data/ there).

Block coordinate descent on the regularized least-squares problem (Eq. 14)
    outer step  [A^T; B^T] = [Z  Psi]^+ Z'                          (Eq. 15)
    inner step  gradient descent on the noise of every sample i     (Eqs. 16-17)
                with its own Armijo step size eta_i                 (Remark 1, Eq. 19)
The inner loop of sample i stops once (1/N) ||grad_e(i) J||^2 <= INNER_TOL. The outer loop
stops when the training RMSE drops below RMSE_TOL, when its relative change between outer
iterations falls below RMSE_REL_TOL, or after MAX_OUTER_ITERATIONS.

Input
    Z_Data/z.csv, Z_Data/z_prime.csv
Output
    AB/A.csv   A^T  (p x p)
    AB/B.csv   B^T  (m x p)
    AB/e.csv   identified noise on the training data (one row per time step, one column per channel)
    Trials_Plot/combined_plot_all_trials.png, Trials_Plot/rmse_plot.png
"""
import os

import matplotlib.pyplot as plt
import numpy as np

from nedmd_core import (NoiseBasis, armijo_descent, load_config, nedmd_gradient, nedmd_objective,
                        rmse)

plt.rcParams['figure.dpi'] = 150
cfg = load_config()
np.random.seed(cfg.SEED)

##############################################################################################################################################################################################
#Obtain/Import NOISY DATA
z_matrix = np.loadtxt(os.path.join('Z_Data', 'z.csv'), delimiter=',')
z_prime_matrix = np.loadtxt(os.path.join('Z_Data', 'z_prime.csv'), delimiter=',')

n_rows, p = z_matrix.shape
N = cfg.TRIAL_LENGTH
M = n_rows // N  # Number of training trajectories
q = cfg.NOISE_DIM
basis = NoiseBasis(cfg.PSI_DEGREE, cfg.ZETA, q)

#Initialize the noise of every sample, e_k ~ U[-INIT_EJ, INIT_EJ]
E = np.random.uniform(-cfg.INIT_EJ, cfg.INIT_EJ, size=(M, N, q))


def fit_AB(E):
    """Least-squares solution for (A^T, B^T) given the noise E (Eq. 15)."""
    Psi = basis(E.reshape(-1, q))
    Combined_AB = np.linalg.pinv(np.hstack((z_matrix, Psi))) @ z_prime_matrix
    return Combined_AB[:p, :], Combined_AB[p:, :], Psi


os.makedirs('AB', exist_ok=True)
all_results_J = []
all_results_gradient = []
trial_boundaries = []
rmse_values = []

# Initial outer step with the random noise
AT_matrix, BT_matrix, Psi = fit_AB(E)

RMSE = np.inf
RMSE_previous = np.inf
outer_counter = 0
while RMSE >= cfg.RMSE_TOL and outer_counter < cfg.MAX_OUTER_ITERATIONS:

    # Inner step: noise update for fixed (A, B), one Armijo step size per sample
    R = (z_prime_matrix - z_matrix @ AT_matrix).reshape(M, N, p)
    E, eta, history = armijo_descent(
        E,
        fun=lambda X: nedmd_objective(X, R, BT_matrix, basis, cfg.BETA),
        grad=lambda X: nedmd_gradient(X, R, BT_matrix, basis, cfg.BETA),
        tol=cfg.INNER_TOL,
        max_iter=cfg.MAX_INNER_ITERATIONS,
        eta0=cfg.ETA0, a=cfg.ARMIJO_A, rho=cfg.ARMIJO_RHO, max_backtracks=cfg.MAX_BACKTRACKS,
    )

    all_results_J.extend(history["J"])
    all_results_gradient.extend(history["grad_norm"])
    trial_boundaries.append(len(all_results_J))

    # Outer step: refit (A, B) to the updated noise (Eq. 15) and evaluate the training RMSE
    AT_matrix, BT_matrix, Psi = fit_AB(E)
    RMSE = rmse(z_prime_matrix, z_matrix @ AT_matrix + Psi @ BT_matrix)
    rmse_values.append(RMSE)

    #Storing (A, B) together with the noise they were fitted to
    np.savetxt(os.path.join('AB', 'A.csv'), AT_matrix, delimiter=',')
    np.savetxt(os.path.join('AB', 'B.csv'), BT_matrix, delimiter=',')
    np.savetxt(os.path.join('AB', 'e.csv'), E.reshape(-1, q), delimiter=',')

    print(f"Outer Iteration {outer_counter}: inner iterations = {len(history['J'])}, "
          f"J = {history['J'][-1]:.6f}, RMSE = {RMSE:.6e}, mean step size = {eta.mean():.3e}")
    outer_counter += 1

    # Also stop when the training RMSE no longer changes appreciably
    if np.isfinite(RMSE_previous) and abs(RMSE_previous - RMSE) <= cfg.RMSE_REL_TOL * RMSE_previous:
        print(f"Training RMSE changed by less than {cfg.RMSE_REL_TOL:g} (relative); stopping.")
        break
    RMSE_previous = RMSE


#############################################################################################################################################################################
######Plotting the results######

output_folder = 'Trials_Plot'
os.makedirs(output_folder, exist_ok=True)
plt.figure(figsize=(10, 10))

# Objective vs inner iteration (red lines mark the outer iterations)
plt.subplot(2, 1, 1)
plt.plot(all_results_J, label="$J$")
for boundary in trial_boundaries:
    plt.axvline(x=boundary, color='r', linestyle='--', linewidth=0.5)
plt.xlabel("Iteration")
plt.ylabel("$J$")
plt.legend()
plt.grid()

# Gradient norm vs inner iteration
plt.subplot(2, 1, 2)
plt.semilogy(all_results_gradient, label="Gradient Norm")
for boundary in trial_boundaries:
    plt.axvline(x=boundary, color='r', linestyle='--', linewidth=0.5)
plt.xlabel("Iteration")
plt.ylabel("Gradient Norm")
plt.legend()
plt.grid()
plt.savefig(os.path.join(output_folder, 'combined_plot_all_trials.png'))
plt.close()

# Training RMSE vs outer iteration
plt.figure(figsize=(10, 5))
plt.semilogy(range(len(rmse_values)), rmse_values, marker='o', label="RMSE")
plt.xlabel("Outer Iteration")
plt.ylabel("RMSE")
plt.legend()
plt.grid()
plt.savefig(os.path.join(output_folder, 'rmse_plot.png'))
plt.close()
