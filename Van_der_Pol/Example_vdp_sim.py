"""Simulate the noisy Van der Pol oscillator (Eq. 30).

    dx1/dt = x2 + sqrt(0.8) e1
    dx2/dt = (mu + sqrt(0.1) e2) (1 - x1^2) x2 - x1 + sqrt(0.6) e3

The noise components e1, e2, e3 are independent standard normals, held constant over each
sampling interval. Each trajectory starts from a point drawn uniformly in [-1, 1] x [-1, 1]
and is integrated with a fixed-step RK4 scheme. The same initial points are also simulated
without noise for comparison (Fig. 1). Settings are read from config.py.

Output
    State Data/state_x1.csv, state_x2.csv   (time steps x trajectories)
    State Data/Orbits.png                   sampled orbits with noise (a) and without noise (b)
"""
import os

import matplotlib.pyplot as plt
import numpy as np

import config

plt.rcParams['figure.dpi'] = 300
np.random.seed(config.SEED)

NOISE_GAINS = np.sqrt([0.8, 0.1, 0.6])  # Gains of e1, e2, e3 in Eq. (30)


def vdp_rhs(x, e):
    """Right-hand side of Eq. (30) for all trajectories at once; x (n_traj, 2), e (n_traj, 3)."""
    x1, x2 = x[:, 0], x[:, 1]
    g = NOISE_GAINS * e
    dx1 = x2 + g[:, 0]
    dx2 = (config.MU + g[:, 1]) * (1 - x1 ** 2) * x2 - x1 + g[:, 2]
    return np.stack((dx1, dx2), axis=1)


def simulate(x0, noise):
    """Integrate from x0 (n_traj, 2) with noise (n_traj, N, 3) held over each sampling interval."""
    N = noise.shape[1]
    h = config.DT / config.RK4_SUBSTEPS
    X = np.zeros((N + 1,) + x0.shape)
    X[0] = x = x0
    for k in range(N):
        e = noise[:, k, :]
        for _ in range(config.RK4_SUBSTEPS):
            k1 = vdp_rhs(x, e)
            k2 = vdp_rhs(x + 0.5 * h * k1, e)
            k3 = vdp_rhs(x + 0.5 * h * k2, e)
            k4 = vdp_rhs(x + h * k3, e)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        X[k + 1] = x
    return X  # (N+1, n_traj, 2)


x0 = np.random.uniform(-config.X0_RANGE, config.X0_RANGE, size=(config.N_TRAJ, 2))
noise = np.random.normal(0.0, 1.0, size=(config.N_TRAJ, config.TRIAL_LENGTH, 3))

X_noisy = simulate(x0, noise)
X_clean = simulate(x0, np.zeros_like(noise))

output_folder = 'State Data'
os.makedirs(output_folder, exist_ok=True)
np.savetxt(os.path.join(output_folder, 'state_x1.csv'), X_noisy[:, :, 0], delimiter=',')
np.savetxt(os.path.join(output_folder, 'state_x2.csv'), X_noisy[:, :, 1], delimiter=',')

# Sampled orbits with and without noise (Fig. 1)
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
for ax, X, label in zip(axes, (X_noisy, X_clean), ('(a)', '(b)')):
    ax.plot(X[:, :, 0], X[:, :, 1], color='k', linewidth=0.5)
    ax.set_xlabel(r'$x_1$', fontsize=14)
    ax.set_ylabel(r'$x_2$', fontsize=14)
    ax.set_title(label)
plt.tight_layout()
plt.savefig(os.path.join(output_folder, 'Orbits.png'))
plt.close()
