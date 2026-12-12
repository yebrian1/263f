"""Stage 1 (coarse NNLS radar) and Stage 2 (island centroids), method document Sections 3.1-3.2.

Offline: the coarse grid C_c is n_coarse fine nodes spread evenly over the strip (snapped to the nearest free node, so
its columns are columns of the fine dictionary A_sim), its whitened responses A_c = W H0 K0^{-1} B_c (66 x n_coarse)
and Gram matrix G_c = A_c^T A_c.
Online: d = W (y_obs - h(x0));  p_c = argmin_{p >= 0} |A_c p - d|^2  (Lawson-Hanson, no regularization);
the positive entries of p_c split into contiguous islands (runs of neighbouring coarse nodes), and each island becomes
one contact at its force-weighted centroid with its summed force (Stage 2), handed on to the fine mesh.

Stage 2 linear refinement (on by default): a contact between two coarse nodes cannot be represented exactly by the
coarse columns, so NNLS also puts small positive forces on distant nodes to fit the leftover curvature ("ghost"
islands, present even in noiseless linear data, with a signal proportional to the load). Refitting all island contacts
jointly in the same linear rest model, but at continuous positions (forces >= 0), makes those ghosts unnecessary;
backward pruning then drops the weakest contact while the misfit rises by less than tau without it. No rod solves:
only the precomputed responses a(s) and their exact derivatives a'(s). Ghosts from noise or from the nonlinearity of
the real deformation are not removed here when they improve the linear fit by more than tau; Stage 3 handles those.

Non-negativity, not conditioning, is what keeps Stage 1 usable: the coarse dictionary is badly conditioned
(cond(G_c) about 1e8 at 24 nodes), but p >= 0 rules out the large sign-cancelling force patterns that an
unconstrained least-squares fit would put along its weakest directions.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import nnls

from scipy.optimize import least_squares

from . import contacts as C


@dataclass
class CoarseGrid:
    s: np.ndarray            # material positions of the coarse nodes (mm), increasing
    nodes: np.ndarray        # their fine-node indices
    A: np.ndarray            # whitened dictionary (66, n_coarse) [1/N]
    G: np.ndarray            # Gram matrix
    cond: float              # condition number of G (= cond(A)^2)

    @property
    def n(self):
        return len(self.s)

    @property
    def h(self):
        return float(np.mean(np.diff(self.s)))


def coarse_grid(sens, n_coarse):
    """n_coarse fine nodes spread evenly over the strip, excluding the two feet (their responses are zero): node k at
    the free node nearest to lo + k (hi - lo) / (n_coarse + 1), k = 1..n_coarse."""
    rod = sens.arch.rod; lo, hi = C.domain(rod)
    target = lo + (hi - lo) * np.arange(1, n_coarse + 1) / (n_coarse + 1)
    free_s = rod.s[rod.free_nodes]
    nodes = rod.free_nodes[np.abs(free_s[None, :] - target[:, None]).argmin(1)]
    if len(np.unique(nodes)) != n_coarse:
        raise ValueError("coarse grid finer than the rod mesh")
    s = rod.s[nodes]; A = sens.a(s).T; G = A.T @ A
    return CoarseGrid(s=s, nodes=nodes, A=A, G=G, cond=float(np.linalg.cond(G)))


def nnls_radar(grid, d):
    """Stage 1: unregularized non-negative least squares. Returns the coarse forces p_c (N) and the residual norm."""
    p, rn = nnls(grid.A, d)
    return p, float(rn)


def islands(p, s, A=None, dust=1e-9):
    """Stage 2: contiguous runs of positive coarse forces -> list of dicts (nodes, force, centroid s, signal).
    With the dictionary A given, weights whose signal p_j |a_j| (whitened, noise units) is below `dust` times the largest
    one are round-off left by the solver on nearly dependent columns and are set to zero first; each island's `signal`
    is |A_I p_I| in noise units (how strongly it shows in the data)."""
    p = np.asarray(p, float).copy()
    if A is not None:
        sig = p * np.linalg.norm(A, axis=0)
        if sig.max() > 0:
            p[sig < dust * sig.max()] = 0.0
    on = p > 0
    out, i, n = [], 0, len(p)
    while i < n:
        if on[i]:
            j = i
            while j + 1 < n and on[j + 1]:
                j += 1
            idx = np.arange(i, j + 1); F = float(p[idx].sum())
            isl = dict(nodes=idx, force=F, s=float(np.dot(p[idx], s[idx]) / F))
            if A is not None:
                isl["signal"] = float(np.linalg.norm(A[:, idx] @ p[idx]))
            out.append(isl)
            i = j + 1
        else:
            i += 1
    return out


def stage12(grid, d, min_signal=0.0):
    """Stages 1 and 2 on one whitened displacement d: the coarse forces and the island contacts (strongest signal first).
    Islands whose signal is below min_signal noise units are dropped (0: keep everything above round-off)."""
    p, rn = nnls_radar(grid, d)
    isl = [q for q in islands(p, grid.s, grid.A) if q["signal"] >= min_signal]
    return dict(p=p, residual=rn, islands=sorted(isl, key=lambda q: -q["signal"]))


# ------------------------------------------------------------------ Stage 2 linear refinement and pruning
def _fit_linear(sens, d, s0, p0):
    """Least squares of the linear model sum_k p_k a(s_k) to d over continuous positions s and forces p >= 0, from
    (s0, p0). Returns (s, p, misfit J = |model - d|^2)."""
    m = len(s0)
    if m == 0:
        return np.zeros(0), np.zeros(0), float(d @ d)
    lo, hi = C.domain(sens.arch.rod); eps = 1e-6

    def res(th):
        a, _ = sens.a_da(th[:m]); return a.T @ th[m:] - d

    def jac(th):
        a, da = sens.a_da(th[:m]); return np.concatenate([(da * th[m:, None]).T, a.T], axis=1)
    x0 = np.r_[np.clip(s0, lo + 2 * eps, hi - 2 * eps), np.maximum(p0, 1e-12)]
    r = least_squares(res, x0, jac=jac, x_scale="jac",
                      bounds=(np.r_[np.full(m, lo + eps), np.zeros(m)], np.r_[np.full(m, hi - eps), np.full(m, np.inf)]))
    return r.x[:m], r.x[m:], float(2.0 * r.cost)


def linear_refine(sens, d, contacts, tau, merge_mm=1.5):
    """Stage 2 linear refinement: refit the contacts [(s, p), ...] jointly at continuous positions; drop contacts whose
    force reaches zero and merge pairs closer than merge_mm (summed force at the force-weighted position); then prune
    backward: remove the weakest contact (smallest signal p |a(s)|) while the misfit rises by less than tau without it.
    Returns dict(contacts=[(s, p), ...] strongest first, J, history)."""
    s = np.array([c[0] for c in contacts], float); p = np.array([c[1] for c in contacts], float)
    s, p, J = _fit_linear(sens, d, s, p); hist = [("fit", len(s), J)]
    while True:                                                    # clean up: zero forces, merged pairs
        changed = False
        keep = p > 1e-12 * max(p.max(), 1e-300) if len(p) else np.zeros(0, bool)
        if len(p) and not keep.all():
            s, p = s[keep], p[keep]; changed = True
        o = np.argsort(s); s, p = s[o], p[o]
        close = np.flatnonzero(np.diff(s) < merge_mm)
        if len(close):
            i = close[0]; P = p[i] + p[i + 1]
            s = np.r_[s[:i], (p[i] * s[i] + p[i + 1] * s[i + 1]) / P, s[i + 2:]]; p = np.r_[p[:i], P, p[i + 2:]]
            changed = True
        if not changed:
            break
        s, p, J = _fit_linear(sens, d, s, p); hist.append(("clean", len(s), J))
    while len(s):                                                  # backward pruning with the noise threshold
        k = int(np.argmin(p * np.linalg.norm(sens.a(s), axis=1)))
        s2, p2, J2 = _fit_linear(sens, d, np.delete(s, k), np.delete(p, k))
        if J2 - J < tau:
            s, p, J = s2, p2, J2; hist.append(("prune", len(s), J))
        else:
            break
    order = np.argsort(-p * np.linalg.norm(sens.a(s), axis=1)) if len(s) else np.zeros(0, int)
    return dict(contacts=[(float(s[i]), float(p[i])) for i in order], J=J, history=hist)


def stage2(sens, grid, d, tau, refine=True, min_signal=0.0):
    """Stages 1 and 2: NNLS islands, collapsed to contacts, then (refine=True) the linear refinement with pruning.
    Returns dict(contacts=[(s, p), ...] strongest first, islands, ...)."""
    out = stage12(grid, d, min_signal)
    cont = [(q["s"], q["force"]) for q in out["islands"]]
    if refine and cont:
        r = linear_refine(sens, d, cont, tau); out.update(contacts=r["contacts"], J=r["J"], history=r["history"])
    else:
        out.update(contacts=cont)
    return out
