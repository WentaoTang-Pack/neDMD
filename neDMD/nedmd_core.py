"""Core functions of neDMD (Woelk and Tang, Comput. Chem. Eng. 204, 109366, 2026).

The noise basis, the objectives of Eqs. (14) and (29), their gradients and the Armijo
gradient descent are defined here once and used by every pipeline step. Case-specific
settings (degrees, zeta, beta, tolerances) live in the config.py of each case-study folder.

Array conventions
    E    noise, shape (M, N, q)        M samples (trajectories or windows), N time steps,
                                       q noise channels
    R    residual Z' - Z A^T, shape (M, N, p)
    BT   B^T, shape (m, p) with m = 1 + q (d_Psi + 1)
"""
import importlib.util
import os
from functools import reduce
from itertools import combinations_with_replacement, product

import numpy as np


# ---------------------------------------------------------------------------------------------
# Case configuration
# ---------------------------------------------------------------------------------------------
def load_config(folder=None):
    """Import config.py from the case-study folder (default: the current working directory)."""
    path = os.path.join(folder or os.getcwd(), 'config.py')
    if not os.path.isfile(path):
        raise FileNotFoundError(f"No config.py in {os.path.dirname(path)}. "
                                "Run the pipeline from a case-study folder, e.g. Van_der_Pol/.")
    spec = importlib.util.spec_from_file_location('config', path)
    cfg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfg)
    return cfg


# ---------------------------------------------------------------------------------------------
# Dictionary of observables: all monomials of degree 1 to d_Phi
# ---------------------------------------------------------------------------------------------
def polynomial_dictionary(X, degree):
    """Lift states X (..., n) to all monomials of degree 1..degree, ordered
    x1, ..., xn, x1^2, x1 x2, ... Returns shape (..., p). The first n columns are the states."""
    n = X.shape[-1]
    cols = []
    for d in range(1, degree + 1):
        for combo in combinations_with_replacement(range(n), d):
            cols.append(reduce(np.multiply, [X[..., i] for i in combo]))
    return np.stack(cols, axis=-1)


# ---------------------------------------------------------------------------------------------
# Noise basis psi(e) (Section 3)
# ---------------------------------------------------------------------------------------------
class NoiseBasis:
    """psi(e) = [1, s(e_1), ..., s(e_q)] with s(e) = [e, e tanh(zeta e), ..., e tanh^d(zeta e)].

    For q = 1 this is psi(e) = [1, e, e tanh(zeta e), ..., e tanh^d_Psi(zeta e)].
    """

    def __init__(self, degree, zeta, q=1):
        self.degree = degree
        self.zeta = zeta
        self.q = q
        self.n_features = 1 + q * (degree + 1)

    def _s(self, e):
        th = np.tanh(self.zeta * e)
        return np.stack([e] + [e * th ** d for d in range(1, self.degree + 1)], axis=-1)

    def _ds(self, e):
        th = np.tanh(self.zeta * e)
        sech2 = 1.0 - th ** 2
        cols = [np.ones_like(e)]
        for d in range(1, self.degree + 1):
            cols.append(th ** d + e * d * th ** (d - 1) * self.zeta * sech2)
        return np.stack(cols, axis=-1)

    def __call__(self, E):
        """Evaluate psi on E (..., q); returns (..., n_features)."""
        E = np.asarray(E, dtype=float)
        S = self._s(E).reshape(*E.shape[:-1], -1)
        return np.concatenate((np.ones(E.shape[:-1] + (1,)), S), axis=-1)

    def chain(self, E, W):
        """Return (D_e psi)^T w for every sample, i.e. sum_c W_c d psi_c / d e_j; shape (..., q)."""
        W_blocks = W[..., 1:].reshape(*E.shape, self.degree + 1)
        return np.sum(self._ds(E) * W_blocks, axis=-1)


# ---------------------------------------------------------------------------------------------
# Objectives and gradients, evaluated for all samples at once
# ---------------------------------------------------------------------------------------------
def nedmd_objective(E, R, BT, basis, beta):
    """Per-sample objective of Eq. (14)

        J_i = beta/2 ||Z_i' - (Z_i A^T + Psi_i B^T)||_F^2 + (1/N) sum_k -l(e_k^(i))

    with -l(e) = (q/2) log(2 pi) + ||e||^2 / 2. Returns shape (M,).
    """
    N, q = E.shape[1], E.shape[2]
    D = R - basis(E) @ BT
    neg_loglik = 0.5 * q * N * np.log(2 * np.pi) + 0.5 * np.sum(E ** 2, axis=(1, 2))
    return 0.5 * beta * np.sum(D ** 2, axis=(1, 2)) + neg_loglik / N


def nedmd_gradient(E, R, BT, basis, beta):
    """Gradient of Eq. (14) with respect to every e_k^(i), Eq. (16). Returns shape (M, N, q)."""
    N = E.shape[1]
    D = R - basis(E) @ BT
    return E / N - beta * basis.chain(E, D @ BT.T)


def mhe_objective(E, R, BT, basis):
    """Per-window MHE objective of Eq. (29). Returns shape (M,)."""
    D = R - basis(E) @ BT
    return np.sum(D ** 2, axis=(1, 2))


def mhe_gradient(E, R, BT, basis):
    """Gradient of Eq. (29) with respect to every e_k in the window. Returns shape (M, N, q)."""
    D = R - basis(E) @ BT
    return -2.0 * basis.chain(E, D @ BT.T)


# ---------------------------------------------------------------------------------------------
# Gradient descent with Armijo backtracking (Eqs. 17-19), one step size per sample
# ---------------------------------------------------------------------------------------------
def armijo_descent(E, fun, grad, tol, max_iter, eta0=1.0, a=0.1, rho=0.9, max_backtracks=50):
    """Minimize sum_i fun(E)_i by gradient descent with a separate Armijo step size for each sample i.

    A step is accepted only if J_new <= J_current - a eta_i ||grad_i||^2 (Eq. 19); otherwise
    eta_i <- rho eta_i and the step is retried. A sample stops updating once
    (1/N) ||grad_i||^2 <= tol (Algorithm 1).

    Returns the updated E, the final step sizes and a history dict with the total
    objective and gradient norm at every iteration.
    """
    E = np.array(E, dtype=float, copy=True)
    M, N = E.shape[0], E.shape[1]
    axes = tuple(range(1, E.ndim))
    bshape = (-1,) + (1,) * (E.ndim - 1)
    eta = np.full(M, float(eta0))
    history = {"J": [], "grad_norm": []}

    for _ in range(max_iter):
        G = grad(E)
        g2 = np.sum(G ** 2, axis=axes)
        active = g2 / N > tol
        J = fun(E)
        history["J"].append(float(np.sum(J)))
        history["grad_norm"].append(float(np.sqrt(np.sum(g2))))
        if not active.any():
            break

        step = eta.copy()
        pending = active.copy()
        for _ in range(max_backtracks):
            trial = E - step.reshape(bshape) * G
            ok = pending & (fun(trial) <= J - a * step * g2)
            E[ok] = trial[ok]
            pending &= ~ok
            if not pending.any():
                break
            step[pending] *= rho
        eta[active] = step[active]

    return E, eta, history


# ---------------------------------------------------------------------------------------------
# Starting point for MHE
# ---------------------------------------------------------------------------------------------
def grid_initial_guess(R, BT, basis, grid_range, grid_points):
    """Per-step starting point for the noise estimate: for every residual row r_k, the e on a
    coarse grid in [-grid_range, grid_range]^q that minimizes ||r_k - B psi(e)||^2.

    The MHE objective is nonconvex in e, so a purely local descent from e = 0 can end in the
    wrong basin. R has shape (M, K, p); returns (M, K, q).
    """
    axis = np.linspace(-grid_range, grid_range, grid_points)
    grid = np.array(list(product(axis, repeat=basis.q)))       # (G, q)
    P = basis(grid) @ BT                                         # (G, p)
    # ||r - P_g||^2 = ||r||^2 - 2 r.P_g + ||P_g||^2; the first term does not depend on g
    cost = -2.0 * R @ P.T + np.sum(P ** 2, axis=1)               # (M, K, G)
    return grid[np.argmin(cost, axis=-1)]


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
