"""Stage 3: continuous sliding of all active contacts (SlideGN), method document Section 3.3 and Algorithm 2.

Unknowns theta = (p_1..p_m, s_1..s_m): normal forces p >= 0 and material positions s; with friction (mu > 0) also
r_1..r_m, the tangential / normal force ratio of each contact, bounded to [-mu, mu] (theta = (p, r, s)).
Data y: the observed dot coordinates (absolute, 66 numbers), whitened by W; misfit J = |W (y - h(x))|^2.

One iteration (single loop: equilibrium and contacts move together, no inner Newton solve to convergence):
  R = g(x) - F(x; theta)                     equilibrium residual on the free dofs
  K_tot = K(x_fac) - U V^T                   follower tangent: cached banded Cholesky of the elastic stiffness plus
                                             one rank-1 term per contact, applied through Woodbury (class Tangent)
  dx_eq = -K_tot^{-1} R                      equilibrium step
  dx/dtheta = K_tot^{-1} dF/dtheta;  J_theta = W H dx/dtheta
  dtheta = argmin |W (y - h(x)) - W H dx_eq - J_theta dtheta|^2 + lambda |D dtheta|^2  subject to p + dp >= 0,
                                             s in the strip and step limits (column-scaled bounded least squares, D the
                                             column scaling); lambda is Levenberg-Marquardt damping adapted by the ratio
                                             of actual to predicted decrease (lm=False: plain Gauss-Newton, ablation)
  trial: x + a (dx_eq + dx/dtheta dtheta), theta + a dtheta for a = 1, 1/2, ...
    line_search="corrector" (default): 1-2 equilibrium corrector steps with the cached tangent, reject a if the
      equilibrium residual grows, accept if J decreases;
    line_search="merit": accept if J + mu |R|^2 decreases, no corrector (ablation).
Load-level pre-fit (prefit=True, default): before the first step, one common factor c on all seed loads is fitted by
exact equilibrium solves (a scan upward from c = 0.1 in steps of 25%, warm-started, until the misfit has risen twice or
equilibrium is lost at the limit load, then golden-section refinement). Stage 2 overestimates large loads, and starting
above the true load crawls through the soft regime near the limit load; a fixed down-scaling helps those seeds but
hurts seeds that were right. seed_scale (default 1) is a fixed scaling for the ablation.
Stopping (stop="fisher", default): at equilibrium, right after a fresh factorization, the undamped Gauss-Newton
step's predicted decrease |J_theta d_GN|^2 < eps_J (noise units; J_theta is whitened, so this is the step length in the
Fisher metric and stops cleanly in flat valleys of pairs below the resolution). stop="step": small steps in s and p.
Lazy refactorization of K(x) when the equilibrium contraction |R_t| / |R_{t-1}| exceeds rho_max or an edge tangent
has turned by more than dphi_max since the last factorization. Convergence is declared only right after a fresh
factorization, so the final Jacobian (hence the optimality condition) is exact. Validity flags: K not positive
definite (Cholesky fails) or the follower tangent singular, sigma_min(M) < eta_hard (1e-4). Between eta_hard and eta_tan
(1e-2) the fit continues and is flagged near_limit: real loads near the plateau of the load curve are close to a limit
point, and rejecting those fits loses good estimates.
Contacts whose force reaches zero are dropped; contacts closer than merge_mm are merged.

fit_reference() is the slow, plain reference: bounded least squares over theta with an exact equilibrium solve at
every evaluation and an exact Jacobian.
"""
import time
import numpy as np
from scipy.optimize import lsq_linear, least_squares

from . import contacts as C
from . import solve

DEFAULTS = dict(max_iter=80, mu=0.0, stop="fisher", eps_J=1e-4, prefit=True, prefit_lo=0.1, prefit_hi=1.6, prefit_ratio=1.25, prefit_refine=6,
                seed_scale=1.0, lm=True, lm_lambda0=1e-3, lm_max=1e6, line_search="corrector", n_corrector=4, n_equil=6, merit_mu=1e6, refactor="lazy", rho_max=0.5,
                dphi_max=0.05, eta_tan=1e-2, eta_hard=1e-4, merge_mm=1.5, ds_max=10.0, dp_floor=0.02, p_drop=1e-10,
                eq_tol_rel=1e-9, s_tol=1e-6, p_tol=1e-9,
                alphas=(1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625))


# ------------------------------------------------------------------ follower tangent
def follower_lowrank(rod, x, s, p, frame="interp", pt=None):
    """dF/dx of the contact forces on the free block as U V^T (nf x m each): one rank-1 term per contact (a pin's frame
    can only turn about one axis). Returns U, V and the largest ratio of second to first singular value over the
    contacts (round-off if the rank-1 structure holds)."""
    s = np.atleast_1d(np.asarray(s, float)); p = np.atleast_1d(np.asarray(p, float))
    m, nf = len(s), rod.nf
    U = np.zeros((nf, m)); V = np.zeros((nf, m)); worst = 0.0
    for k in range(m):
        rows, cols, vals = C.follower_entries(rod, x, s[k:k + 1], p[k:k + 1], None if pt is None else np.atleast_1d(pt)[k:k + 1], frame)
        r = rows - rod.f0; c = cols - rod.f0
        keep = (r >= 0) & (r < nf) & (c >= 0) & (c < nf)
        if not keep.any():
            continue
        r, c, v = r[keep], c[keep], vals[keep]
        ru, ri = np.unique(r, return_inverse=True); cu, ci = np.unique(c, return_inverse=True)
        Bk = np.zeros((len(ru), len(cu))); np.add.at(Bk, (ri, ci), v)
        u, sv, vt = np.linalg.svd(Bk, full_matrices=False)
        if sv[0] <= 0.0:
            continue
        if len(sv) > 1:
            worst = max(worst, float(sv[1] / sv[0]))
        U[ru, k] = sv[0] * u[:, 0]; V[cu, k] = vt[0]
    return U, V, worst


class Tangent:
    """K_tot = K - U V^T on the free dofs, from a banded Cholesky factor cb of K and the rank-m follower term.
    M = I - V^T K^{-1} U; det K_tot = det K det M, so K_tot is singular exactly when M is (K positive definite)."""

    def __init__(self, rod, cb, U, V):
        self.rod, self.cb, self.U, self.V = rod, cb, U, V
        self.m = U.shape[1]
        if self.m:
            self.ZU = rod.solve(cb, U); self.ZV = rod.solve(cb, V)
            self.M = np.eye(self.m) - V.T @ self.ZU
            self.sig_min = float(np.linalg.svd(self.M, compute_uv=False)[-1])
        else:
            self.M = np.zeros((0, 0)); self.sig_min = 1.0

    def solve(self, b):
        """K_tot^{-1} b  (b: (nf,) or (nf, k))."""
        z = self.rod.solve(self.cb, b)
        if self.m:
            z = z + self.ZU @ np.linalg.solve(self.M, self.V.T @ z)
        return z

    def solve_T(self, b):
        """K_tot^{-T} b."""
        z = self.rod.solve(self.cb, b)
        if self.m:
            z = z + self.ZV @ np.linalg.solve(self.M.T, self.U.T @ z)
        return z


def jacobian(arch, W, x, s, p, T, frame="interp", r=None):
    """J_theta = W H dx/dtheta and dx/dtheta, with tangent T. theta = (p, s) without friction (2m columns), or
    (p, r, s) with friction (3m columns: r = tangential / normal force ratio, so the tangential force is r p; the p
    column is taken at fixed r)."""
    rod = arch.rod
    if r is None:
        dp, _, ds = C.force_derivatives(rod, x, s, p, None, frame)
        D = np.concatenate([dp, ds], 0)[:, rod.f0:rod.f1].T
    else:
        r = np.asarray(r, float); p = np.asarray(p, float)
        dp, dpt, ds = C.force_derivatives(rod, x, s, p, r * p, frame)
        D = np.concatenate([dp + r[:, None] * dpt, p[:, None] * dpt, ds], 0)[:, rod.f0:rod.f1].T
    X = T.solve(D)
    return W @ X[arch.obs_free_cols()], X


# ------------------------------------------------------------------ helpers
def _rotation(x, x_ref):
    """Largest change of a unit edge tangent between x_ref and x (inf if there is no reference)."""
    if x_ref is None:
        return np.inf
    d1 = np.diff(x, axis=0); d0 = np.diff(x_ref, axis=0)
    t1 = d1 / np.linalg.norm(d1, axis=1)[:, None]; t0 = d0 / np.linalg.norm(d0, axis=1)[:, None]
    return float(np.max(np.linalg.norm(t1 - t0, axis=1)))


def _bounded_step(Jt, rhs, s, p, lo, hi, o, lam=0.0, q=None):
    """Column-scaled bounded least squares for dtheta = (dp, ds): p + dp >= 0, dp <= max(p, dp_floor),
    |ds| <= ds_max, s + ds in [lo, hi]. Columns with zero norm (the position of a contact with no force) stay 0."""
    m = len(s)
    lb = np.r_[-p, [] if q is None else -o["mu"] - q, np.maximum(lo - s, -o["ds_max"])]
    ub = np.r_[np.maximum(p, o["dp_floor"]), [] if q is None else o["mu"] - q, np.minimum(hi - s, o["ds_max"])]
    c = np.linalg.norm(Jt, axis=0)
    act = np.isfinite(c) & (c > 0) & (ub - lb > 1e-15)
    dth = np.zeros(len(lb))
    if act.any():
        A = Jt[:, act] / c[act]; b = rhs
        if lam > 0:                                          # Levenberg-Marquardt damping in the scaled variables
            A = np.vstack([A, np.sqrt(lam) * np.eye(A.shape[1])]); b = np.r_[rhs, np.zeros(A.shape[1])]
        res = lsq_linear(A, b, bounds=(lb[act] * c[act], ub[act] * c[act]), method="bvls")
        dth[act] = res.x / c[act]
    return dth


def _cold_start(rod, x, s, p, frame, n_inc=8, max_halvings=4, pt=None):
    """Equilibrium at the seed loads from x. Full load first; if that fails (seed loads beyond the limit load, or a
    step too large for one Newton solve), one load-continuation pass in n_inc increments that stops at the largest
    fraction that converged. Returns (x or None, loads used, backed_off)."""
    tol = 1e-10 * max(0.1, float(p.sum())) + 1e-12
    xn, ok, _, _ = solve.newton(rod, x, s, p, pt, tol, 60, 2.0, frame)
    if ok:
        return xn, p, False
    xc, a_ok = x, 0.0
    for k in range(1, n_inc + 1):
        xn, ok, _, _ = solve.newton(rod, xc, s, (k / n_inc) * p, None if pt is None else (k / n_inc) * pt, tol, 60, 2.0, frame)
        if not ok:
            break
        xc, a_ok = xn, k / n_inc
    if a_ok > 0.0:
        return xc, a_ok * p, a_ok < 1.0
    for j in range(1, max_halvings + 1):                     # even the first increment failed
        a = 1.0 / (n_inc * 2 ** j)
        xn, ok, _, _ = solve.newton(rod, x, s, a * p, None if pt is None else a * pt, tol, 60, 2.0, frame)
        if ok:
            return xn, a * p, True
    return None, p, True


def _load_prefit(arch, W, y, x, s, p, frame, o, pt=None):
    """One common factor c on the seed loads p, fitted with exact equilibrium solves: scan c upward from prefit_lo by
    factors of prefit_ratio (each solve warm-started from the previous equilibrium) until the misfit has risen twice in
    a row, equilibrium is lost (limit load) or c exceeds prefit_hi; then prefit_refine golden-section steps around the
    best c, warm-started from the nearest solved state. Returns (x, c p, c, number of solves) or (None, p, nan, n) if
    even the first load could not be solved."""
    rod = arch.rod

    def J_of(xv):
        r = W @ (y - arch.observe(xv).ravel()); return float(r @ r)

    def tol(c):
        return 1e-10 * max(0.1, float(c * np.sum(p))) + 1e-12
    cpt = lambda c: None if pt is None else c * pt
    c = o["prefit_lo"]; n = 1
    xc, ok, _ = solve.equilibrium(rod, x, s, c * p, cpt(c), frame=frame, max_substeps=8)
    if not ok:
        return None, p, float("nan"), n
    cs, Js, xs = [c], [J_of(xc)], [xc]; rises = 0
    while True:
        c = c * o["prefit_ratio"]
        if c > o["prefit_hi"]:
            break
        xn, ok, _, _ = solve.newton(rod, xs[-1], s, c * p, cpt(c), tol(c), 60, 2.0, frame); n += 1
        if not ok:
            break                                            # past the limit load
        cs.append(c); Js.append(J_of(xn)); xs.append(xn)
        rises = rises + 1 if Js[-1] > Js[-2] else 0
        if rises >= 2:
            break
    b = int(np.argmin(Js))
    lo_c = cs[b - 1] if b > 0 else cs[b]; hi_c = cs[b + 1] if b + 1 < len(cs) else cs[b]
    best_c, best_J, best_x = cs[b], Js[b], xs[b]
    g = (np.sqrt(5.0) - 1.0) / 2.0
    for _ in range(o["prefit_refine"] if hi_c > lo_c else 0):    # golden-section refinement inside [lo_c, hi_c]
        c1 = hi_c - g * (hi_c - lo_c); c2 = lo_c + g * (hi_c - lo_c)
        vals = []
        for cc in (c1, c2):
            xn, ok, _, _ = solve.newton(rod, best_x, s, cc * p, cpt(cc), tol(cc), 60, 2.0, frame); n += 1
            Jc = J_of(xn) if ok else np.inf
            vals.append(Jc)
            if Jc < best_J:
                best_c, best_J, best_x = cc, Jc, xn
        if vals[0] <= vals[1]:
            hi_c = c2
        else:
            lo_c = c1
    return best_x, best_c * p, float(best_c), n


def _drop_merge(s, p, o, q=None):
    """Drop contacts with no force; merge contacts closer than merge_mm (summed force at the force-weighted position,
    force-weighted friction ratio). Returns (s, p, changed, q)."""
    changed = False
    keep = p > o["p_drop"]
    if not keep.all():
        s, p = s[keep], p[keep]; changed = True
        q = None if q is None else q[keep]
    order = np.argsort(s); s, p = s[order], p[order]
    q = None if q is None else q[order]
    while len(s) > 1:
        gaps = np.diff(s); i = int(np.argmin(gaps))
        if gaps[i] >= o["merge_mm"]:
            break
        P = p[i] + p[i + 1]
        sm = (p[i] * s[i] + p[i + 1] * s[i + 1]) / P if P > 0 else 0.5 * (s[i] + s[i + 1])
        if q is not None:
            qm = (p[i] * q[i] + p[i + 1] * q[i + 1]) / P if P > 0 else 0.5 * (q[i] + q[i + 1])
            q = np.r_[q[:i], qm, q[i + 2:]]
        s = np.r_[s[:i], sm, s[i + 2:]]; p = np.r_[p[:i], P, p[i + 2:]]; changed = True
    return s, p, changed, q


# ------------------------------------------------------------------ SlideGN
def slide_gn(arch, W, y, s0, p0, x_start=None, frame="interp", r_init=None, **opts):
    """Fit the contacts (s0, p0) to the observed dots y. Returns dict(s, p, x, J, valid, converged, reason, sig_min,
    seconds, iterations, factorizations, init_backoff, history)."""
    unknown = sorted(set(opts) - set(DEFAULTS))
    if unknown:                                              # fail loudly: a misspelt or unsupported option is not ignored
        raise TypeError(f"slide_gn: unknown option(s) {unknown}; known: {sorted(DEFAULTS)}")
    o = {**DEFAULTS, **opts}
    rod = arch.rod; lo, hi = C.domain(rod); cols = arch.obs_free_cols()
    y = np.asarray(y, float).ravel(); t_start = time.perf_counter()
    info = dict(iterations=0, factorizations=0, init_backoff=0, prefit_scale=float("nan"), prefit_solves=0, near_limit=False, history=[])
    q = None                                                 # friction ratios r = p_t / p (mu > 0), else None
    ptf = lambda p_, q_: None if q_ is None else q_ * p_

    def robs(x):
        return W @ (y - arch.observe(x).ravel())

    def result(x, s, p, valid, converged, reason, sig_min=None):
        res_ = robs(x); qq = np.zeros(len(s)) if (q is None or len(q) != len(s)) else np.asarray(q, float)
        return dict(s=np.asarray(s, float), p=np.asarray(p, float), r=qq, x=x, J=float(res_ @ res_), valid=bool(valid),
                    converged=bool(converged), reason=reason, sig_min=sig_min, seconds=time.perf_counter() - t_start, **info)

    s = np.clip(np.atleast_1d(np.asarray(s0, float)), lo, hi); p = np.maximum(np.atleast_1d(np.asarray(p0, float)), 0.0)
    p = o["seed_scale"] * p                                  # fixed scaling of the seed loads (ablation; default 1)
    order = np.argsort(s); s, p = s[order], p[order]
    if o["mu"] > 0:
        ri = np.zeros(len(order)) if r_init is None else np.atleast_1d(np.asarray(r_init, float))
        q = np.clip(ri if len(ri) == len(order) else np.zeros(len(order)), -o["mu"], o["mu"])[order]
    x = arch.x0.copy() if x_start is None else np.array(x_start, float)
    if len(s) == 0:
        x, ok, _ = solve.equilibrium(rod, x, frame=frame)
        return result(x, s, p, ok, ok, "no contacts")
    xe = None
    if o["prefit"]:                                          # load-level pre-fit: one common factor on the seed loads
        xe, p_fit, c_fit, n_solves = _load_prefit(arch, W, y, x, s, p, frame, o, pt=ptf(p, q))
        info.update(prefit_scale=c_fit, prefit_solves=n_solves)
        if xe is not None:
            p = p_fit
    if xe is None:                                           # no pre-fit, or it could not start: plain cold start
        xe, p, backed = _cold_start(rod, x, s, p, frame, pt=ptf(p, q))     # (seed loads backed off if beyond the limit load)
        info["init_backoff"] = int(backed)
    if xe is None:
        return result(x, s, p, False, False, "no equilibrium for the seed loads")
    x = xe
    r0 = robs(x); J = float(r0 @ r0)
    cb = None; x_fac = None; need_fac = True; R_prev = None; sig = None
    lam = o["lm_lambda0"] if o["lm"] else 0.0
    for it in range(o["max_iter"]):
        info["iterations"] = it + 1
        m = len(s)
        if m == 0:
            x, ok, _ = solve.equilibrium(rod, x, frame=frame)
            return result(x, s, p, ok, ok, "all contacts dropped")
        R = solve.residual(rod, x, s, p, ptf(p, q), frame); rn = float(np.linalg.norm(R))
        eq_tol = o["eq_tol_rel"] * max(0.1, float(p.sum())) + 1e-12
        fresh = False
        if (o["refactor"] == "always" or need_fac or cb is None or _rotation(x, x_fac) > o["dphi_max"]
                or (R_prev is not None and rn > o["rho_max"] * R_prev and rn > eq_tol)):
            _, ab = rod.grad_band(x); cb = rod.factor(ab); info["factorizations"] += 1
            if cb is None:
                return result(x, s, p, False, False, "elastic stiffness not positive definite")
            x_fac = x.copy(); need_fac = False; fresh = True
        U, V, _ = follower_lowrank(rod, x, s, p, frame, pt=ptf(p, q))
        T = Tangent(rod, cb, U, V); sig = T.sig_min
        if sig < o["eta_hard"]:                              # truly singular: stop (no reliable step or Jacobian)
            return result(x, s, p, False, False, "follower tangent singular (limit point)", sig)
        if sig < o["eta_tan"]:                               # near a limit point: keep going, flag the result
            info["near_limit"] = True
        if o["line_search"] == "corrector" and rn > eq_tol:   # equilibrate the current state first, so the line search
            xf_c = rod.free(x); moved = False                    # compares misfits of equilibrium states only
            for _ in range(o["n_equil"]):
                xf_n = xf_c + T.solve(-R); x_n = rod.full(xf_n)
                R_n = solve.residual(rod, x_n, s, p, ptf(p, q), frame); rn_n = float(np.linalg.norm(R_n))
                if not np.isfinite(rn_n) or rn_n >= rn:
                    break
                xf_c, x, R, rn, moved = xf_n, x_n, R_n, rn_n, True
                if rn < eq_tol:
                    break
            if rn > eq_tol and not fresh:                        # the cached factor cannot contract it: refactor
                need_fac = True
                continue
            if moved:
                r0 = robs(x); J = float(r0 @ r0)
                U, V, _ = follower_lowrank(rod, x, s, p, frame, pt=ptf(p, q))  # the follower term of the equilibrated state
                T = Tangent(rod, cb, U, V); sig = T.sig_min
        dx_eq = T.solve(-R)
        Jt, X = jacobian(arch, W, x, s, p, T, frame, r=q)
        rr = robs(x); rhs = rr - W @ dx_eq[cols]
        is_small = lambda d: (np.max(np.abs(d[-m:])) < o["s_tol"]) and bool(np.all(np.abs(d[:m]) < o["p_tol"] + 1e-8 * p))
        dth = _bounded_step(Jt, rhs, s, p, lo, hi, o, lam, q)
        res_lin = rhs - Jt @ dth; pred = J - float(res_lin @ res_lin)          # decrease the linear model promises
        if o["stop"] == "fisher":                            # Fisher-metric stop: the undamped Gauss-Newton step's
            small = False                                    # predicted decrease |J_theta d_GN|^2 (J_theta is whitened, so
            if rn < eq_tol:                                  # this is the step's squared length in the Fisher metric)
                d0 = dth if lam == 0 else _bounded_step(Jt, rhs, s, p, lo, hi, o, 0.0, q)
                small = float(np.sum((Jt @ d0) ** 2)) < o["eps_J"]
        else:                                                # stop="step": small steps in s and p (ablation)
            small = is_small(dth)
            if small and lam > 0:                            # damping can make a step small: test the undamped one
                dth0 = _bounded_step(Jt, rhs, s, p, lo, hi, o, 0.0, q)
                if not is_small(dth0):
                    small = False; lam = max(lam / 10.0, 1e-12)
        info["history"].append(dict(it=it, m=m, J=J, R=rn, fresh=fresh, sig_min=sig, step=float(np.max(np.abs(dth))), pred=pred, lam=lam))
        if small and rn < eq_tol:
            if fresh:
                return result(x, s, p, True, True, "converged", sig)
            need_fac = True                                  # confirm with an exact (fresh) tangent
            continue
        accepted = False
        for a in o["alphas"]:
            p_tr = np.maximum(p + a * dth[:m], 0.0); s_tr = np.clip(s + a * dth[-m:], lo, hi)
            q_tr = None if q is None else np.clip(q + a * dth[m:2 * m], -o["mu"], o["mu"])
            xf = rod.free(x) + a * (dx_eq + X @ dth); x_tr = rod.full(xf)
            Rt = solve.residual(rod, x_tr, s_tr, p_tr, ptf(p_tr, q_tr), frame); n0 = float(np.linalg.norm(Rt))
            if o["line_search"] == "corrector":
                bad = not np.isfinite(n0)
                for _ in range(o["n_corrector"]):
                    if bad or n0 < eq_tol:                   # already in equilibrium: nothing to correct
                        break
                    xf = xf + T.solve(-Rt); x_tr = rod.full(xf)
                    Rt = solve.residual(rod, x_tr, s_tr, p_tr, ptf(p_tr, q_tr), frame); n1 = float(np.linalg.norm(Rt))
                    bad = (not np.isfinite(n1)) or (n1 > n0 and n1 > eq_tol)   # growth below eq_tol is round-off
                    n0 = n1
                if bad:
                    continue
                rt = robs(x_tr); J_tr = float(rt @ rt)
                if J_tr < J or (n0 < rn and J_tr <= J * (1 + 1e-9) + 1e-12):
                    accepted = True
                    break
            else:
                rt = robs(x_tr); J_tr = float(rt @ rt)
                if np.isfinite(n0) and J_tr + o["merit_mu"] * n0 ** 2 < J + o["merit_mu"] * rn ** 2:
                    accepted = True
                    break
        if not accepted:
            if not fresh:
                need_fac = True                              # retry once with a fresh tangent at the same point
                continue
            if o["lm"] and lam < o["lm_max"]:                # more damping: shorter step, turned toward steepest descent
                lam = max(10.0 * lam, 1e-6)
                continue
            d0 = _bounded_step(Jt, rhs, s, p, lo, hi, o, 0.0, q); r_0 = rhs - Jt @ d0
            if J - float(r_0 @ r_0) <= 1e-10 * max(J, 1.0) and rn < 10 * eq_tol:
                return result(x, s, p, True, True, "converged (no further decrease possible)", sig)
            return result(x, s, p, False, False, "line search failed", sig)
        if o["lm"]:                                          # gain ratio: actual vs predicted decrease
            gain = (J - J_tr) / max(pred, 1e-300)
            lam = min(4.0 * lam, o["lm_max"]) if gain < 0.25 else (max(lam / 3.0, 1e-12) if gain > 0.75 else lam)
        R_prev = rn
        x, s, p, J, q = x_tr, s_tr, p_tr, J_tr, q_tr
        s, p, _, q = _drop_merge(s, p, o, q)
    return result(x, s, p, False, False, "iteration limit", sig)


# ------------------------------------------------------------------ reference
def fit_reference(arch, W, y, s0, p0, frame="interp", max_nfev=300):
    """Plain bounded least squares over theta = (p, s): an exact equilibrium solve at every evaluation (warm-started)
    and an exact Jacobian (fresh factorization). Slow; for checking SlideGN. Returns dict(s, p, x, J, success, nfev,
    seconds)."""
    rod = arch.rod; lo, hi = C.domain(rod); y = np.asarray(y, float).ravel(); t0 = time.perf_counter()
    s0 = np.clip(np.atleast_1d(np.asarray(s0, float)), lo, hi); p0 = np.maximum(np.atleast_1d(np.asarray(p0, float)), 1e-6)
    m = len(s0)
    cache = dict(key=None, ok=True, x=arch.x0.copy(), th=None)

    def state(th):
        key = th.tobytes()
        if cache["key"] == key:
            return cache["x"], cache["ok"]
        p, s = th[:m], th[m:]
        p_start = cache["th"][:m] if cache["th"] is not None else None
        x, ok, _ = solve.equilibrium(rod, cache["x"], s, p, p_start=p_start, frame=frame, max_substeps=16)
        if not ok:
            x, ok, _ = solve.equilibrium(rod, arch.x0, s, p, frame=frame, max_substeps=32)
        if ok:
            cache.update(key=key, ok=True, x=x, th=th.copy())
        else:
            cache.update(key=key, ok=False)                  # keep the last good state for warm starts
        return cache["x"], ok

    def fun(th):
        x, ok = state(th)
        return W @ (y - arch.observe(x).ravel()) if ok else np.full(len(y), 1e3)

    def jac(th):
        x, ok = state(th)
        if not ok:
            return np.zeros((len(y), 2 * m))
        _, ab = rod.grad_band(x); cb = rod.factor(ab)
        if cb is None:
            return np.zeros((len(y), 2 * m))
        U, V, _ = follower_lowrank(rod, x, th[m:], th[:m], frame)
        Jt, _ = jacobian(arch, W, x, th[m:], th[:m], Tangent(rod, cb, U, V), frame)
        return -Jt
    res = least_squares(fun, np.r_[p0, s0], jac=jac, x_scale="jac", xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=max_nfev,
                        bounds=(np.r_[np.zeros(m), np.full(m, lo)], np.r_[np.full(m, np.inf), np.full(m, hi)]))
    th = res.x; x, ok = state(th); r = W @ (y - arch.observe(x).ravel())
    return dict(s=th[m:], p=th[:m], x=x, J=float(r @ r), success=bool(res.success and ok), nfev=int(res.nfev),
                seconds=time.perf_counter() - t0)
