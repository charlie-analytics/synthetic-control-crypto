"""Least squares over the probability simplex.

Solves

    min_w  || R w - r ||^2    subject to  w_j >= 0,  sum_j w_j = 1

with FISTA (accelerated projected gradient). Each step takes a gradient step on
the quadratic and projects back onto the simplex with the sort-based algorithm
of Held, Wolfe and Crowder (also Duchi et al. 2008). The step size is 1 / L,
where L is the largest eigenvalue of R'R, the Lipschitz constant of the
gradient. numpy only.
"""

from __future__ import annotations

import numpy as np


def project_simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection of v onto {w : w >= 0, sum(w) = 1}.

    Sort v descending as u, find the largest rho with
    u_rho - (sum_{i<=rho} u_i - 1) / rho > 0, set
    theta = (sum_{i<=rho} u_i - 1) / rho and return max(v - theta, 0).
    """
    v = np.asarray(v, dtype=float)
    n = v.shape[0]
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - 1.0
    ind = np.arange(1, n + 1)
    cond = u - css / ind > 0
    rho = ind[cond][-1] if cond.any() else 1
    theta = css[rho - 1] / rho
    return np.maximum(v - theta, 0.0)


def fit_weights(R: np.ndarray, r: np.ndarray, iters: int = 600, tol: float = 1e-11) -> np.ndarray:
    """Non-negative, sum-to-one weights that make R w track r as closely as possible.

    Parameters
    ----------
    R : (T, J) donor returns over the pre-event window.
    r : (T,) target returns over the same days.
    iters : maximum FISTA iterations.
    tol : stop when no weight moves by more than this in one step.
    """
    R = np.asarray(R, dtype=float)
    r = np.asarray(r, dtype=float)
    n = R.shape[1]
    G = R.T @ R
    b = R.T @ r
    lip = float(np.linalg.eigvalsh(G)[-1]) if n else 1.0
    step = 1.0 / max(lip, 1e-12)
    w = np.full(n, 1.0 / n)
    y = w.copy()
    t = 1.0
    for _ in range(iters):
        w_next = project_simplex(y - step * (G @ y - b))
        t_next = (1.0 + np.sqrt(1.0 + 4.0 * t * t)) / 2.0
        y = w_next + ((t - 1.0) / t_next) * (w_next - w)
        if np.max(np.abs(w_next - w)) < tol:
            w = w_next
            break
        w, t = w_next, t_next
    return w
