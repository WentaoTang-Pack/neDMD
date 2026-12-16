"""Lift the simulated states with a polynomial dictionary and build the snapshot matrices.

Run from a case-study folder (it reads config.py and State Data/ there).

Trajectories are split into training and validation sets (TRAIN_FRACTION of the
trajectories for training). Each state x = [x1, ..., xn] is mapped to all monomials of
degree 1 to DICT_DEGREE, and the snapshots of all trajectories are stacked
vertically (Eq. 9 in the paper).

Input
    State Data/state_x1.csv, ..., state_xn.csv   (time steps x trajectories)
Output
    Training_Data/, Validation_Data/      raw state splits
    Z_Data/z.csv, Z_Data/z_prime.csv      training Z and Z'  (M_train*N x p), divided by scale
    Z_Data/scale.csv                      column scaling (ones unless NORMALIZE_OBSERVABLES)
    Validation_Z_Data/val_z.csv, val_z_prime.csv
"""
import os

import numpy as np

from nedmd_core import load_config, polynomial_dictionary

cfg = load_config()

#############################################################################################################################################################################################
#Obtain/Import NOISY DATA, one array per state of shape (N+1, n_traj)
input_folder = 'State Data'
states = [np.loadtxt(os.path.join(input_folder, f'state_x{i + 1}.csv'), delimiter=',') for i in range(cfg.N_STATES)]

#Stack to (n_traj, N+1, n): trajectory, time step, state
X = np.stack(states, axis=-1).transpose(1, 0, 2)
n_traj = X.shape[0]

#Setting up Cross-validation Dataset (split by trajectory)
train = int(cfg.TRAIN_FRACTION * n_traj)
splits = {'train': X[:train], 'val': X[train:]}

#Export the raw state splits: current (k) and shifted (k+1) states
for name, folder in (('train', 'Training_Data'), ('val', 'Validation_Data')):
    os.makedirs(folder, exist_ok=True)
    for i in range(cfg.N_STATES):
        np.savetxt(os.path.join(folder, f'x{i + 1}_{name}.csv'), splits[name][:, :-1, i].T, delimiter=',')
        np.savetxt(os.path.join(folder, f'shift_x{i + 1}_{name}.csv'), splits[name][:, 1:, i].T, delimiter=',')

##############################################################################################################################################################################################
#Polynomial dictionary, rows stacked trajectory by trajectory
def snapshot_matrices(Xs):
    Z = polynomial_dictionary(Xs[:, :-1, :], cfg.DICT_DEGREE)
    Z_prime = polynomial_dictionary(Xs[:, 1:, :], cfg.DICT_DEGREE)
    return Z.reshape(-1, Z.shape[-1]), Z_prime.reshape(-1, Z_prime.shape[-1])


z_matrix, z_prime_matrix = snapshot_matrices(splits['train'])
val_z_matrix, val_z_prime_matrix = snapshot_matrices(splits['val'])

#Optional scaling of every observable by its standard deviation on the training data.
#eDMD predictions do not change under this scaling, but it keeps high-degree monomials of
#large states from dominating the residual in Eq. (14). Method_Comparison.py undoes it.
scale = z_matrix.std(axis=0) if cfg.NORMALIZE_OBSERVABLES else np.ones(z_matrix.shape[1])
z_matrix, z_prime_matrix = z_matrix / scale, z_prime_matrix / scale
val_z_matrix, val_z_prime_matrix = val_z_matrix / scale, val_z_prime_matrix / scale

os.makedirs('Z_Data', exist_ok=True)
np.savetxt(os.path.join('Z_Data', 'z.csv'), z_matrix, delimiter=',')
np.savetxt(os.path.join('Z_Data', 'z_prime.csv'), z_prime_matrix, delimiter=',')
np.savetxt(os.path.join('Z_Data', 'scale.csv'), scale, delimiter=',')

os.makedirs('Validation_Z_Data', exist_ok=True)
np.savetxt(os.path.join('Validation_Z_Data', 'val_z.csv'), val_z_matrix, delimiter=',')
np.savetxt(os.path.join('Validation_Z_Data', 'val_z_prime.csv'), val_z_prime_matrix, delimiter=',')

print(f"{train} training and {n_traj - train} validation trajectories, "
      f"{z_matrix.shape[1]} observables (degree {cfg.DICT_DEGREE})")
