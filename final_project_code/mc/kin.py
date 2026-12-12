"""Kinematic contacts: rigid probes impose POSITIONS (the stage is displacement controlled); the contact force is the
reaction (a Lagrange multiplier).

Contact k: material point s_k is held at c_k (lab frame):  x(s_k) = (1 - w) x_e + w x_{e+1} = c_k.
Equilibrium (KKT), solved for (x, lambda) with the exact augmented-Lagrangian shift (same root for any rho > 0):
    g(x) - C^T lambda + rho C^T (C x - c) = 0,      C x - c = 0
Newton on the shifted system: K_rho = K + rho C^T C (C^T C couples the two nodes of each contact edge, inside the band),
banded Cholesky of K_rho (if it fails even with the shift, the constrained stiffness Z^T K Z is not positive definite:
the gate reports it and a banded LU is used), and the 2m x 2m Schur complement S = C K_rho^-1 C^T.
lambda_k is the force the probe applies to the strip (lab frame); normal / tangential parts p_n = n.lambda,
p_t = t.lambda with the strip's contact frame at s_k.

Inverse problem: theta = (s_1..s_m, c_1..c_m) (3m unknowns). Differentiating the KKT system gives dx/dtheta and
dlambda/dtheta together (one banded solve with 3m right-hand sides plus the Schur complement). Gauss-Newton on the
whitened misfit with s inside the strip and the linearized force bounds p_n >= 0, |p_t| <= mu p_n (small QP), and a
line search with the equilibrium re-solved (warm) at every trial point.
"""
import numpy as np
from scipy.optimize import minimize, LinearConstraint, Bounds

from . import contacts as C


# ------------------------------------------------------------------ the constraint map C(s)
def cmat(rod, s):
    """C (2m x nf) on the free dofs, edge e and weight w of every contact."""
    s = np.atleast_1d(np.asarray(s, float)); e, w = C.locate(rod, s)
    m = len(s); Cm = np.zeros((2 * m, rod.nf))
    for k in range(m):
        for node, wt in ((e[k], 1.0 - w[k]), (e[k] + 1, w[k])):
            for d in range(2):
                j = 2 * node + d - rod.f0
                if 0 <= j < rod.nf:
                    Cm[2 * k + d, j] += wt
    return Cm, e, w


def interp(rod, x, s):
    e, w = C.locate(rod, np.atleast_1d(np.asarray(s, float)))
    return (1 - w)[:, None] * x[e] + w[:, None] * x[e + 1]


def _add_band(ab, Cm, rho):
    """ab (lower banded) + rho C^T C, in place on a copy."""
    ab = ab.copy(); cols = np.flatnonzero(np.any(Cm != 0, axis=0)); CtC = Cm[:, cols].T @ Cm[:, cols]
    for a_, ja in enumerate(cols):
        for b_, jb in enumerate(cols):
            d = ja - jb
            if 0 <= d < ab.shape[0]:
                ab[d, jb] += rho * CtC[a_, b_]
    return ab


def frames(rod, x, s):
    """Unit inward normal n_k and tangent t_k of the strip at s_k: the directions of a unit normal / tangential push
    (the contact frame of contacts.forces), for all points in one vectorized call."""
    s = np.atleast_1d(np.asarray(s, float)); e, xi = C.locate(rod, s)
    t, n = C.pin_frames(rod, np.asarray(x, float), e, xi)
    return n, t


# ------------------------------------------------------------------ equilibrium with imposed positions
def equilibrium(arch, x0, s, c, lam0=None, rho=None, tol=1e-9, max_iter=60):
    """Newton on the shifted KKT system from (x0, lam0). Returns dict(x, lam (m,2), ok, chol (K_rho Cholesky at the
    solution), iterations, rho)."""
    rod = arch.rod; s = np.atleast_1d(np.asarray(s, float)); c = np.asarray(c, float).reshape(-1, 2); m = len(s)
    Cm, _, _ = cmat(rod, s); x = np.array(x0, float); lam = np.zeros((m, 2)) if lam0 is None else np.array(lam0, float).reshape(m, 2)
    sl = slice(rod.f0, rod.f1)
    if rho is None:
        _, ab = rod.grad_band(x); rho = float(np.max(ab[0]))
    def resid(x_, l_):
        rc = interp(rod, x_, s) - c
        r1 = rod.gradient(x_).ravel()[sl] - Cm.T @ l_.ravel() + rho * (Cm.T @ rc.ravel())
        return r1, rc
    r1, rc = resid(x, lam); chol = None
    fscale = max(0.1, float(np.abs(lam).sum()))
    merit = lambda a, b: float(a @ a) + rho ** 2 * float(np.sum(b * b))
    for it in range(max_iter):
        if np.linalg.norm(r1) < tol * fscale and np.max(np.abs(rc)) < 1e-9:
            return dict(x=x, lam=lam, ok=True, chol=chol, iterations=it, rho=rho)
        _, ab = rod.grad_band(x); cb = rod.factor(_add_band(ab, Cm, rho))
        if cb is None:
            return dict(x=x, lam=lam, ok=False, chol=False, iterations=it, rho=rho, reason="singular K_rho")
        chol = isinstance(cb, np.ndarray)
        KiCt = rod.solve(cb, Cm.T); Kir = rod.solve(cb, r1); S = Cm @ KiCt
        try:                                                  # coincident contacts make the constraints dependent
            dl = np.linalg.solve(S, -rc.ravel() + Cm @ Kir)
        except np.linalg.LinAlgError:
            return dict(x=x, lam=lam, ok=False, chol=chol, iterations=it, rho=rho, reason="dependent constraints")
        dx = KiCt @ dl - Kir
        m0 = merit(r1, rc); acc = False
        for a in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625):
            xt = x.copy(); xt.ravel()[sl] += a * dx; lt = lam + a * dl.reshape(m, 2)
            r1t, rct = resid(xt, lt)
            if np.isfinite(r1t).all() and merit(r1t, rct) < (1 - 1e-4 * a) * m0:
                x, lam, r1, rc, acc = xt, lt, r1t, rct, True
                break
        if not acc:
            return dict(x=x, lam=lam, ok=bool(np.linalg.norm(r1) < 1e-6 * fscale), chol=chol, iterations=it, rho=rho, reason="line search")
        fscale = max(0.1, float(np.abs(lam).sum()))
    return dict(x=x, lam=lam, ok=False, chol=chol, iterations=max_iter, rho=rho, reason="iteration limit")


def jacobian(arch, W, x, lam, s, rho):
    """J_obs = d(W h(x))/dtheta (n_obs x 3m) and dlambda/dtheta (2m x 3m), theta = (s_1..m, c_1x, c_1y, ..., c_mx, c_my);
    and whether K_rho is positive definite (Cholesky)."""
    rod = arch.rod; s = np.atleast_1d(np.asarray(s, float)); m = len(s)
    Cm, e, w = cmat(rod, s)
    _, ab = rod.grad_band(x); cb = rod.factor(_add_band(ab, Cm, rho)); chol = isinstance(cb, np.ndarray)
    KiCt = rod.solve(cb, Cm.T); S = Cm @ KiCt
    P = 3 * m; R1 = np.zeros((rod.nf, P)); R2 = np.zeros((2 * m, P))
    for k in range(m):
        l = rod.lbar[e[k]]; a_k = (x[e[k] + 1] - x[e[k]]) / l               # d x(s_k) / d s_k
        dCtl = np.zeros(rod.nf)                                             # d(C^T lambda)/ds_k
        for node, sg in ((e[k], -1.0), (e[k] + 1, 1.0)):
            for d in range(2):
                j = 2 * node + d - rod.f0
                if 0 <= j < rod.nf:
                    dCtl[j] += sg * lam[k, d] / l
        R1[:, k] = dCtl - rho * Cm[2 * k:2 * k + 2].T @ a_k; R2[2 * k:2 * k + 2, k] = -a_k
        for d in range(2):
            col = m + 2 * k + d
            R1[:, col] = rho * Cm[2 * k + d]; R2[2 * k + d, col] = 1.0
    KiR = rod.solve(cb, R1)
    try:
        dL = np.linalg.solve(S, R2 - Cm @ KiR)
    except np.linalg.LinAlgError:
        dL = np.linalg.lstsq(S, R2 - Cm @ KiR, rcond=None)[0]
    dX = KiR + KiCt @ dL
    return W @ dX[arch.obs_free_cols()], dL, chol


# ------------------------------------------------------------------ force bounds and the step QP
DS_MAX = 3.0        # trust region: a contact's material point moves at most this much [mm] per Gauss-Newton step
PUSH_DOWN = False   # optional: every reaction's vertical component <= 0 (indenters pressing from above); off by default (too strong an assumption)


def violation(rod, x, lam, s, mu):
    """Total violation of p_n >= 0, |p_t| <= mu p_n and (PUSH_DOWN) lambda_y <= 0 [N]."""
    if len(s) == 0:
        return 0.0
    n, t = frames(rod, x, s); pn = np.einsum("ki,ki->k", n, lam); pt = np.einsum("ki,ki->k", t, lam)
    v = np.maximum(-pn, 0.0) + (np.maximum(np.asarray(lam)[:, 1], 0.0) if PUSH_DOWN else 0.0)
    if mu is not None:
        mk = np.broadcast_to(np.asarray(mu, float), pn.shape)
        v = v + np.where(np.isfinite(mk), np.maximum(np.abs(pt) - mk * pn, 0.0), 0.0)
    return float(v.sum())


def force_rows(rod, x, lam, s, dL, mu):
    """Linearized force bounds A d >= b (frames held at the current state): p_n >= 0, mu p_n -+ p_t >= 0."""
    n, t = frames(rod, x, s); A, b = [], []
    mus = np.broadcast_to(np.asarray(np.nan if mu is None else mu, float), (len(s),))   # per-contact friction coefficient
    for k in range(len(s)):
        Ln = n[k] @ dL[2 * k:2 * k + 2]; Lt = t[k] @ dL[2 * k:2 * k + 2]; pn0 = n[k] @ lam[k]; pt0 = t[k] @ lam[k]; mk = float(mus[k])
        if not np.isfinite(mk) or mk <= 0:
            A.append(Ln); b.append(-pn0)
        if np.isfinite(mk) and mk > 0:
            A.append(mk * Ln - Lt); b.append(-(mk * pn0 - pt0)); A.append(mk * Ln + Lt); b.append(-(mk * pn0 + pt0))
        if PUSH_DOWN:                                         # -(lambda_y + dlambda_y/dtheta d) >= 0
            A.append(-dL[2 * k + 1]); b.append(float(lam[k][1]))
    return np.array(A), np.array(b)


def qp(H, g, A, b, lb, ub, ridge=1e-10):
    """min d^T H d - 2 g^T d  s.t. A d >= b, lb <= d <= ub: a small strictly convex QP (3m unknowns), solved exactly by the
    Goldfarb-Idnani dual active-set method, which starts from the unconstrained minimum (so a start that violates the
    constraints is natural). A tiny ridge (relative to the Hessian's scale) keeps it strictly convex when J_theta loses
    rank at lift-off (a contact without force has no defined position)."""
    P = len(g); scale = max(float(np.max(np.abs(np.diag(H)))), 1e-30)
    G = 2.0 * (H / scale + ridge * np.eye(P)); a = -2.0 * g / scale          # 1/2 d'Gd + a'd
    rows, rhs = [], []
    for k in range(P):                                                       # bounds as rows
        if np.isfinite(lb[k]):
            e_ = np.zeros(P); e_[k] = 1.0; rows.append(e_); rhs.append(lb[k])
        if np.isfinite(ub[k]):
            e_ = np.zeros(P); e_[k] = -1.0; rows.append(e_); rhs.append(-ub[k])
    if len(A):
        rows += list(A); rhs += list(b)
    Cm = np.array(rows).reshape(-1, P); bb = np.array(rhs, float)
    return _gi(G, a, Cm, bb)


def _gi(G, a, Cm, b, tol=1e-12, max_iter=200):
    """Goldfarb-Idnani dual method for min 1/2 x'Gx + a'x s.t. Cm x >= b (G positive definite; dense, small)."""
    Gi = np.linalg.inv(G); x = -Gi @ a; act = []; u = np.zeros(0)
    for _ in range(max_iter):
        viol = Cm @ x - b
        if len(act):
            viol[act] = np.inf
        p = int(np.argmin(viol)) if len(viol) else 0
        if not len(viol) or viol[p] >= -tol * max(1.0, abs(b[p])):
            return x
        u_p = 0.0
        while True:                                                          # add constraint p (possibly after drops)
            n_p = Cm[p]
            if act:
                N = Cm[act].T; M = N.T @ Gi @ N
                Ninv = np.linalg.solve(M, N.T @ Gi)                          # N^+ (pseudo-inverse in the G metric)
                z = Gi @ n_p - Gi @ N @ (Ninv @ n_p); r = Ninv @ n_p
            else:
                z = Gi @ n_p; r = np.zeros(0)
            s_p = float(n_p @ x - b[p])
            t2, k_drop = np.inf, None
            for i_, rj in enumerate(r):
                if rj > tol and u[i_] / rj < t2:
                    t2, k_drop = u[i_] / rj, i_
            zn = float(z @ n_p)
            t1 = -s_p / zn if zn > tol else np.inf
            t = min(t1, t2)
            if not np.isfinite(t):
                return x                                                     # infeasible: keep the best point so far
            if np.isfinite(t1) or zn > tol:
                x = x + t * z
            u = u - t * r; u_p += t
            if t == t1:
                act.append(p); u = np.r_[u, u_p]; break
            act.pop(k_drop); u = np.delete(u, k_drop)                        # partial step: drop the blocking constraint
    return x


# ------------------------------------------------------------------ the inverse fit
def observed_at(arch, y, s):
    """Observed position at material points s: linear interpolation of the observed dots (feet from the model)."""
    z = np.vstack([arch.x0[arch.dot_nodes[0]], np.asarray(y, float).reshape(-1, 2), arch.x0[arch.dot_nodes[-1]]])
    sd = arch.s_dot
    return np.c_[np.interp(s, sd, z[:, 0]), np.interp(s, sd, z[:, 1])]


def observed_shape(arch, y):
    """All nodes placed on the observed shape (clamped nodes from the model): a start on the observed branch."""
    rod = arch.rod; q = observed_at(arch, y, rod.s)
    fixed = np.r_[np.arange(rod.n_clamp), np.arange(rod.N - rod.n_clamp, rod.N)]
    q[fixed] = arch.x0[fixed]
    return q


def fit(arch, W, y, s0, c0=None, x0=None, lam0=None, mu=2.0, max_iter=40, eps_J=1e-4, bounds_forces=True, verbose=False, s_range=None):
    """Gauss-Newton on theta = (s, c). s_range: admissible material interval (lo, hi) for every contact (the region a
    probe can reach; default the whole strip). Returns dict(s, c, lam, pn, pt, x, J, ok, chol, iterations, reason)."""
    rod = arch.rod; y = np.asarray(y, float).ravel(); lo, hi = C.domain(rod)
    if s_range is not None:
        lo, hi = max(lo, float(s_range[0])), min(hi, float(s_range[1]))
    s = np.clip(np.atleast_1d(np.asarray(s0, float)), lo + 1e-6, hi - 1e-6); m = len(s)
    c = observed_at(arch, y, s) if c0 is None else np.asarray(c0, float).reshape(m, 2)
    x = observed_shape(arch, y) if x0 is None else np.array(x0, float)
    eq = equilibrium(arch, x, s, c, lam0)
    if not eq["ok"]:
        return dict(s=s, c=c, lam=eq["lam"], x=eq["x"], J=np.inf, ok=False, chol=eq["chol"], iterations=0, reason="no equilibrium at the seed")
    x, lam, rho = eq["x"], eq["lam"], eq["rho"]
    robs = lambda x_: W @ (y - arch.observe(x_).ravel())
    r = robs(x); J = float(r @ r); it = 0; reason = "iteration limit"; chol = eq["chol"]
    for it in range(1, max_iter + 1):
        Jo, dL, chol = jacobian(arch, W, x, lam, s, rho)
        n, t = frames(rod, x, s)
        # QP: min |r - Jo d|^2 with s inside the strip and the linearized p_n >= 0, |p_t| <= mu p_n (trust-constr handles a
        # start that already violates them: the step then restores feasibility)
        H = Jo.T @ Jo; g = Jo.T @ r; P = 3 * m
        lb = np.r_[np.maximum(lo + 1e-6 - s, -DS_MAX), np.full(2 * m, -np.inf)]          # trust region on s per step:
        ub = np.r_[np.minimum(hi - 1e-6 - s, DS_MAX), np.full(2 * m, np.inf)]             # no single-step leap along the strip
        Ain, bin_ = force_rows(rod, x, lam, s, dL, mu) if bounds_forces else (np.zeros((0, P)), np.zeros(0))
        d = qp(H, g, Ain, bin_, lb, ub)
        pred = float(2 * g @ d - d @ H @ d)
        if pred < eps_J and (not bounds_forces or violation(rod, x, lam, s, mu) <= 1e-4 * max(1e-3, float(np.abs(lam).sum()))):
            reason = "converged"; break
        acc = False; v0 = violation(rod, x, lam, s, mu) if bounds_forces else 0.0
        for a in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125):
            s_t = np.clip(s + a * d[:m], lo + 1e-6, hi - 1e-6); c_t = c + a * d[m:].reshape(m, 2)
            eq = equilibrium(arch, x, s_t, c_t, lam, rho=rho)
            if not eq["ok"]:
                continue
            r_t = robs(eq["x"]); J_t = float(r_t @ r_t)
            v_t = violation(rod, eq["x"], eq["lam"], s_t, mu) if bounds_forces else 0.0
            vtol = 1e-4 * max(1e-3, float(np.abs(lam).sum()))
            if (J_t < J and v_t <= max(v0, vtol)) or v_t < v0 - vtol:        # filter: lower misfit without more
                s, c, x, lam, r, J, acc = s_t, c_t, eq["x"], eq["lam"], r_t, J_t, True   # violation, or less violation
                break
        if verbose:
            print(f"    it {it}: J {J:.1f}, pred {pred:.2e}, step accepted {acc}, K_rho Cholesky {chol}")
        if not acc:
            reason = "line search"; break
    n, t = frames(rod, x, s)
    return dict(s=s, c=c, lam=lam, pn=np.einsum("ki,ki->k", n, lam), pt=np.einsum("ki,ki->k", t, lam), x=x, J=J, ok=True,
                chol=chol, iterations=it, reason=reason, rho=rho)