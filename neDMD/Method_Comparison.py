"""Compare one-step prediction error of vanilla eDMD and neDMD-MHE on the validation data.

Run from a case-study folder (it reads config.py and the outputs of the previous steps there).

eDMD      A^T = Z^+ Z'                         (Eq. 31), prediction Z A^T
neDMD     A, B from neDMD.py, e_k from MHE.py, prediction Z A^T + Psi(e) B^T

Output
    Test RMSE of both methods over the lifted space z and over the states x
    (printed and written to Result_Plots_Separate/test_rmse.txt)
    Result_Plots_Separate/x1.png, x2.png, ...   prediction error bands over the plotted trajectories
"""
import os

import matplotlib.pyplot as plt
import numpy as np

from nedmd_core import NoiseBasis, load_config, rmse

plt.rcParams['figure.dpi'] = 150
cfg = load_config()
N = cfg.TRIAL_LENGTH


def plot_trials_separate(val_z_prime_matrix, eDMD_z_prime_matrix, z_prime_MHE, num_trials, output_folder):
    """Plot the min-max band of the prediction error of every state over the first num_trials trajectories.

    The first N_STATES columns of Z are the degree-1 monomials, i.e. the states.
    """
    num_trials = min(num_trials, val_z_prime_matrix.shape[0] // N)
    t = np.arange(N) * cfg.DT

    for state in range(cfg.N_STATES):
        rows = np.arange(num_trials * N).reshape(num_trials, N)
        eDMD_diff = eDMD_z_prime_matrix[rows, state] - val_z_prime_matrix[rows, state]
        MHE_diff = z_prime_MHE[rows, state] - val_z_prime_matrix[rows, state]

        plt.figure(figsize=(10, 6))
        plt.fill_between(t, eDMD_diff.min(axis=0), eDMD_diff.max(axis=0), color='b', alpha=0.3, label='eDMD')
        plt.fill_between(t, MHE_diff.min(axis=0), MHE_diff.max(axis=0), color='g', alpha=0.3, label='neDMD-MHE')
        plt.xlabel(r'$t$')
        plt.ylabel(rf'$x_{state + 1}-\tilde{{x}}_{state + 1}$')
        plt.xlim([0, t[-1]])
        if cfg.PLOT_Y_LIMITS is not None:
            plt.ylim([-cfg.PLOT_Y_LIMITS[state], cfg.PLOT_Y_LIMITS[state]])
        plt.legend()
        plt.savefig(os.path.join(output_folder, f'x{state + 1}.png'))
        plt.close()

#############################################################################################################################################################################
#Data Loading
train_z_matrix = np.loadtxt(os.path.join('Z_Data', 'z.csv'), delimiter=',')
train_z_prime_matrix = np.loadtxt(os.path.join('Z_Data', 'z_prime.csv'), delimiter=',')
val_z_matrix = np.loadtxt(os.path.join('Validation_Z_Data', 'val_z.csv'), delimiter=',')
val_z_prime_matrix = np.loadtxt(os.path.join('Validation_Z_Data', 'val_z_prime.csv'), delimiter=',')
scale = np.loadtxt(os.path.join('Z_Data', 'scale.csv'), delimiter=',')

#############################################################################################################################################################################
#Vanilla eDMD (Eq. 31)
eDMD_AT_matrix = np.linalg.pinv(train_z_matrix) @ train_z_prime_matrix
eDMD_z_prime_matrix = val_z_matrix @ eDMD_AT_matrix

#############################################################################################################################################################################
#neDMD (A, B) with the noise estimated by MHE
AT_matrix = np.loadtxt(os.path.join('AB', 'A.csv'), delimiter=',')
BT_matrix = np.loadtxt(os.path.join('AB', 'B.csv'), delimiter=',')
MHE_e = np.loadtxt(os.path.join('MHE_ej_data', 'e.csv'), delimiter=',').reshape(-1, cfg.NOISE_DIM)

basis = NoiseBasis(cfg.PSI_DEGREE, cfg.ZETA, cfg.NOISE_DIM)
z_prime_MHE = val_z_matrix @ AT_matrix + basis(MHE_e) @ BT_matrix

#Undo the observable scaling so that all errors are in original units
val_z_prime_matrix = val_z_prime_matrix * scale
eDMD_z_prime_matrix = eDMD_z_prime_matrix * scale
z_prime_MHE = z_prime_MHE * scale

Test_RMSE_eDMD = rmse(val_z_prime_matrix, eDMD_z_prime_matrix)
Test_RMSE_OUR = rmse(val_z_prime_matrix, z_prime_MHE)

#States are the first N_STATES columns of Z
n = cfg.N_STATES
State_RMSE_eDMD = rmse(val_z_prime_matrix[:, :n], eDMD_z_prime_matrix[:, :n])
State_RMSE_OUR = rmse(val_z_prime_matrix[:, :n], z_prime_MHE[:, :n])

summary = ("Test RMSE             lifted space z     states x\n"
           f"eDMD                  {Test_RMSE_eDMD:.4e}         {State_RMSE_eDMD:.4e}\n"
           f"neDMD-MHE             {Test_RMSE_OUR:.4e}         {State_RMSE_OUR:.4e}\n")
print(summary, end='')

#############################################################################################################################################################################
#Plotting the prediction errors
output_folder = 'Result_Plots_Separate'
os.makedirs(output_folder, exist_ok=True)
with open(os.path.join(output_folder, 'test_rmse.txt'), 'w') as f:
    f.write(summary)
plot_trials_separate(val_z_prime_matrix, eDMD_z_prime_matrix, z_prime_MHE, cfg.NUM_PLOT_TRIALS, output_folder)
