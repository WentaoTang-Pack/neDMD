"""Settings for the Van der Pol case study (Section 5.1 of the paper)."""

SEED = 0                 # Random seed for the simulation and the neDMD initialization (None for a new draw)

# Data
N_STATES = 2             # x1, x2
DT = 0.1                 # Sampling time t_s [s]
TRIAL_LENGTH = 100       # Time steps per trajectory N (10 s)
N_TRAJ = 100             # Number of trajectories M (initial points)
TRAIN_FRACTION = 0.8     # 80 training, 20 validation trajectories

# Model
NORMALIZE_OBSERVABLES = True   # Divide every observable by its training standard deviation
DICT_DEGREE = 5          # d_Phi, maximum degree of the polynomial dictionary
NOISE_DIM = 3            # q = dim(e_k)
PSI_DEGREE = 5           # d_Psi, highest tanh power in the noise basis
ZETA = 5.0               # zeta, scaling inside tanh(zeta e)
BETA = 1e-2              # beta, regularization weight in Eq. (14)

# neDMD (Algorithm 1)
INIT_EJ = 0.1            # Initial noise e_k ~ U[-0.1, 0.1]
ETA0 = 1.0               # Initial step size eta_i
ARMIJO_A = 0.1           # a in Eq. (19)
ARMIJO_RHO = 0.9         # rho, step size reduction factor
MAX_BACKTRACKS = 50      # Step reductions tried per iteration before a sample is left unchanged
INNER_TOL = 1e-12        # Inner loop stops when (1/N) ||grad||^2 <= INNER_TOL for every sample
MAX_INNER_ITERATIONS = 1000
RMSE_TOL = 1e-3          # Outer loop stops when the training RMSE falls below this value
RMSE_REL_TOL = 1e-4      # ... or when it changes by less than this fraction between outer iterations
MAX_OUTER_ITERATIONS = 500

# MHE (Remark 3)
HORIZON_INIT = 5         # d_0, initial horizon length
HORIZON_LENGTH = 5       # d_w, sliding window length
INIT_TOL = 1e-10         # Stopping tolerance on (1/d_0) ||grad||^2 in the initial horizon
INIT_MAX_ITER = 500
MHE_TOL = 1e-12          # Stopping tolerance on (1/d_w) ||grad||^2 in each window
MHE_MAX_ITER = 1000
GRID_RANGE = 1.0         # Grid for the MHE starting point covers [-GRID_RANGE, GRID_RANGE]^q
GRID_POINTS = 41         # Grid points per noise channel (41^3 points for q = 3)

# Plots
NUM_PLOT_TRIALS = 5      # Validation trajectories shown in the error plots
PLOT_Y_LIMITS = [0.15, 0.10]   # Symmetric y-limits of the error plots for x1, x2 (None for automatic)

# Simulation (Eq. 30)
MU = 2.0                 # Damping coefficient mu
X0_RANGE = 1.0           # Initial points sampled uniformly in [-1, 1] x [-1, 1]
RK4_SUBSTEPS = 10        # RK4 steps per sampling interval
