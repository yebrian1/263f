"""Exact forward equilibrium g(x) = F_contact(x) for simulation (generating test frames) and reference solutions.

Residual on the free dofs:  R(x) = g(x) - F(x).   Exact tangent:  dR/dx = K(x) - dF/dx  (follower terms included).
Newton with banded linear algebra: banded LU on the exact (unsymmetric) tangent when contacts are present; banded
Cholesky when the tangent is symmetric (no contacts), with a Levenberg shift and an energy line search far from
equilibrium (finding the rest shape from a rough start). Loads that are too large for one Newton solve are reached
by load continuation from the previous equilibrium.

The estimator does NOT use this solver: it has its own lagged-frame single-loop scheme (slide.py). This one is the
ground truth that the estimator is tested against.
"""
import numpy as np
from scipy.linalg import solve_banded

from .rod import KL
from . import contacts as C


def general_band(rod, ab_sym, rows=None, cols=None, vals=None):
    """General banded storage (2 KL + 1, nf) of the free block of a matrix given its symmetric lower band ab_sym plus
    optional unsymmetric sparse entries (full-dof rows, cols, vals; entries outside the free block are ignored)."""
    nf = rod.nf; G = np.zeros((2 * KL + 1, nf))
    for k in range(KL + 1):
        n = nf - k
        G[KL + k, :n] = ab_sym[k, :n]                                  # A[j+k, j]
        if k:
            G[KL - k, k:] = ab_sym[k, :n]                              # A[j, j+k]
    if rows is not None and len(rows):
        r = rows - rod.f0; c = cols - rod.f0
        keep = (r >= 0) & (r < nf) & (c >= 0) & (c < nf) & (np.abs(r - c) <= KL)
        np.add.at(G, (KL + r[keep] - c[keep], c[keep]), vals[keep])
    return G


def residual(rod, x, s=(), p=(), pt=None, frame="interp"):
    return (rod.gradient(x) - C.forces(rod, x, s, p, pt, frame)).ravel()[rod.f0:rod.f1]


def newton(rod, x_start, s=(), p=(), pt=None, tol=1e-9, max_iter=60, max_step=2.0, frame="interp"):
    """Newton from x_start at fixed loads. Returns (x, converged, iterations, residual norm)."""
    s = np.atleast_1d(np.asarray(s, float)); p = np.atleast_1d(np.asarray(p, float))
    pt = None if pt is None else np.atleast_1d(np.asarray(pt, float))
    loaded = s.size > 0 and (np.any(p != 0) or (pt is not None and np.any(pt != 0)))
    xf = rod.free(x_start); x = rod.full(xf)
    R = residual(rod, x, s, p, pt, frame); rn = np.linalg.norm(R)
    for it in range(max_iter):
        if rn < tol:
            return x, True, it, rn
        _, ab = rod.grad_band(x)
        if loaded:
            rows, cols, vals = C.follower_entries(rod, x, s, p, pt, frame)
            try:
                d = solve_banded((KL, KL), general_band(rod, ab, rows, cols, -vals), -R, check_finite=False)
            except (np.linalg.LinAlgError, ValueError):
                return x, False, it, rn
            merit = lambda y, Ry: np.linalg.norm(Ry)
        else:                                                           # symmetric: Cholesky, shifted if indefinite
            lam = 0.0; diag = ab[0].copy()
            while True:
                ab[0] = diag + lam
                cb = rod.factor(ab)
                if cb is not None:
                    break
                lam = max(1e-6 * np.max(np.abs(diag)), 10.0 * lam)
            d = rod.solve(cb, -R)
            merit = lambda y, Ry: rod.energy(y)
        step = min(1.0, max_step / max(np.max(np.abs(d)), 1e-300))
        m0 = merit(x, R)
        while True:
            xn = rod.full(xf + step * d); Rn = residual(rod, xn, s, p, pt, frame)
            ok = (np.linalg.norm(Rn) < (1 - 1e-4 * step) * rn) if loaded else (merit(xn, Rn) <= m0 or np.linalg.norm(Rn) < rn)
            if ok or step < 1e-6:
                break
            step *= 0.5
        if step < 1e-6 and not ok:
            return x, False, it, rn
        xf, x, R, rn = xf + step * d, xn, Rn, np.linalg.norm(Rn)
    return x, rn < tol, max_iter, rn


def equilibrium(rod, x_start, s=(), p=(), pt=None, p_start=None, pt_start=None, newton_tol=1e-10, force_floor=0.1,
                max_substeps=64, max_iter=60, max_step=2.0, frame="interp"):
    """Equilibrium for loads (s, p, pt), starting from x_start, which is in equilibrium with (s, p_start, pt_start)
    (zero loads if None). Tries the full load, then 2, 4, 8, ... load increments. Returns (x, converged, info)."""
    s = np.atleast_1d(np.asarray(s, float)); m = s.size
    p = np.atleast_1d(np.asarray(p, float)) if m else np.zeros(0)
    pt = np.zeros(m) if pt is None else np.atleast_1d(np.asarray(pt, float))
    p0 = np.zeros(m) if p_start is None else np.atleast_1d(np.asarray(p_start, float))
    t0 = np.zeros(m) if pt_start is None else np.atleast_1d(np.asarray(pt_start, float))
    tol = newton_tol * max(force_floor, float(np.sum(np.abs(p)) + np.sum(np.abs(pt)))) + 1e-12
    n = 1; total_it = 0
    while n <= max_substeps:
        x = np.array(x_start, float); ok = True
        for k in range(1, n + 1):
            a = k / n
            x, ok, it, rn = newton(rod, x, s, p0 + a * (p - p0), t0 + a * (pt - t0), tol, max_iter, max_step, frame)
            total_it += it
            if not ok:
                break
        if ok:
            return x, True, dict(substeps=n, newton_iterations=total_it, residual=rn)
        n *= 2
    return x, False, dict(substeps=n // 2, newton_iterations=total_it, residual=rn)
