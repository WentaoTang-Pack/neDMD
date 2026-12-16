"""Simulate the four-stage binary (methanol-ethanol) distillation column with a noisy feed (Eq. 32).

Each trajectory starts from a random initial condition (Table 1) and is driven by a feed
composition that contains a Gaussian white-noise signal. States are sampled every
0.1 min over 60 min. Settings shared with the pipeline are read from config.py.

Output
    State Data/state_x1.csv ... state_x4.csv   (time steps x trajectories)
    State Data/SystemTrajectory.png            (last simulated trajectory)
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import numpy.random as rd
from scipy.integrate import solve_ivp

plt.rcParams['figure.dpi'] = 300

import config

rd.seed(config.SEED)

##########################################################################################################################################################################
"""Functions"""
def get_initial_state(x1_min, x1_max, x2_min, x2_max, x3_min, x3_max, x4_min, x4_max):
    x10 = rd.uniform(x1_min, x1_max)
    x20 = rd.uniform(x2_min, x2_max)
    x30 = rd.uniform(x3_min, x3_max)
    x40 = rd.uniform(x4_min, x4_max)
    return [x10, x20, x30, x40]


def system_noise(t_max, dt):
    # White noise sqrt(0.4) e1 with e1 ~ N(0, 1), one value per sampling interval (Section 5.2)
    noise_std = np.sqrt(0.4)
    e1 = np.zeros((int(round(t_max / dt)), 1))
    for j in range(e1.shape[0]):
        e1[j, 0] = rd.normal(0, noise_std)
    return e1


# ODE system
def dxdt(t, x):
    # Feed composition u(t) = -0.3 sin(pi t sqrt(0.4) e1 / 2) + 0.6, noise held over each sampling interval
    k = min(int(t / time_step), e1.shape[0] - 1)
    z_f = -0.3 * np.sin(0.5 * np.pi * t * e1[k, 0]) + 0.6

    # Vapor-liquid equilibrium y_i = alpha x_i / (1 + (alpha - 1) x_i) is written inline below
    dx1dt = (-V * x[0]) / H1 + (V * alpha * x[1]) / (H1 * (1 + ((alpha - 1) * x[1])))
    dx2dt = (L * (x[0] - x[1])) / H2 + (V / H2) * ((alpha * x[2]) / (1 + ((alpha - 1) * x[2])) - (alpha * x[1]) / (1 + ((alpha - 1) * x[1])))
    dx3dt = (-F * x[2]) / H3 + (L * (x[1] - x[2])) / H3 + (V / H3) * ((alpha * x[3]) / (1 + ((alpha - 1) * x[3])) - (alpha * x[2]) / (1 + ((alpha - 1) * x[2]))) + (F * (z_f) / H3)
    dx4dt = ((F + L) * (x[2] - x[3])) / H4 + (V / H4) * (x[3] - (alpha * x[3]) / (1 + ((alpha - 1) * x[3])))

    return [dx1dt, dx2dt, dx3dt, dx4dt]
##########################################################################################################################################################################

# Trays are numbered i = 1, 2, 3, 4 from the top; i = 3 is the feed tray
# Constants
V = 6.05      # Vapor flowrate [=] mol/min
F = 1.70      # Feed flowrate [=] mol/min
L = 4.79      # Reflux flowrate [=] mol/min
alpha = 1.60  # Relative volatility

# Time setup [=] min
t_start = 0.0
t_end = 60.0
time_step = config.DT  # Sampling time t_s
t_eval = np.arange(t_start, t_end + time_step, time_step)
t_span = (t_start, t_end)

n_traj = config.N_TRAJ  # Number of trajectories M

H1 = 5.25  # Liquid holdup tray 1 [=] mol
H2 = 0.53  # Liquid holdup tray 2 [=] mol
H3 = 0.53  # Liquid holdup tray 3 [=] mol
H4 = 5.25  # Liquid holdup tray 4 [=] mol

x1 = np.zeros((int(t_end / time_step) + 1, n_traj))
x2 = np.zeros((int(t_end / time_step) + 1, n_traj))
x3 = np.zeros((int(t_end / time_step) + 1, n_traj))
x4 = np.zeros((int(t_end / time_step) + 1, n_traj))

# Ranges for the random initial conditions
x1_min, x1_max, x2_min, x2_max, x3_min, x3_max, x4_min, x4_max = 0.88, 0.92, 0.84, 0.88, 0.83, 0.86, 0.72, 0.78

output_folder = 'State Data'
os.makedirs(output_folder, exist_ok=True)

for i in range(n_traj):
    e1 = system_noise(t_end, time_step)
    x0 = get_initial_state(x1_min, x1_max, x2_min, x2_max, x3_min, x3_max, x4_min, x4_max)
    sol = solve_ivp(dxdt, t_span, x0, method="RK45", t_eval=t_eval)
    t = sol.t
    x = sol.y

    x1[:, i] = x[0, :]
    x2[:, i] = x[1, :]
    x3[:, i] = x[2, :]
    x4[:, i] = x[3, :]

# Plot the last simulated trajectory
plt.figure()
plt.plot(t, x[0], label=r"$x_{1}$")
plt.plot(t, x[1], label=r"$x_{2}$")
plt.plot(t, x[2], label=r"$x_{3}$")
plt.plot(t, x[3], label=r"$x_{4}$")
plt.xlabel(r'$t$', fontsize=18)
plt.ylabel(r'$x$', fontsize=18)
plt.xlim(0, t_end)
plt.ylim(0.0, 1.0)
plt.legend()
plt.savefig(os.path.join(output_folder, 'SystemTrajectory.png'))
plt.close()

np.savetxt(os.path.join(output_folder, 'state_x1.csv'), x1, delimiter=',')
np.savetxt(os.path.join(output_folder, 'state_x2.csv'), x2, delimiter=',')
np.savetxt(os.path.join(output_folder, 'state_x3.csv'), x3, delimiter=',')
np.savetxt(os.path.join(output_folder, 'state_x4.csv'), x4, delimiter=',')
