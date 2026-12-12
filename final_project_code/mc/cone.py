"""Sequential tracking with a linear friction-cone parametrization (prototype of Directions 1 + 2).

Contact force (cone rays):  f_k = a_k+ (n_k + mu t_k) + a_k- (n_k - mu t_k),  a_k+, a_k- >= 0
  -> normal p_n = a+ + a-, tangential p_t = mu (a+ - a-) in [-mu p_n, mu p_n]; linear in (a+, a-), no p_n = 0 singularity.
  The force rotates with the continuous contact frame, so its stiffness stays rank 1 per contact (slide.follower_lowrank).

Per frame t (tracking is the formulation, not a fallback):
  1. warm Stage 3 from (contacts, x) of frame t-1: bounded Gauss-Newton in (a+, a-, s), equilibrium-corrected line
     search, Fisher stop (plain GN; LM only if asked);
  2. death: Wald drop score of each contact from J_theta (no solves); if the weakest is below 2 tau_cone, a warm drop
     refit, accepted if the misfit rises by less than tau_cone;
  3. birth: one bent-state adjoint solve gives g_j = [b_jn^T psi, b_jt^T psi] at every fine node; with the rest-state
     2x2 Gram G_j of the node (projected off Q0 = [a_n, a_t, a'_f] of the active contacts) the linearized cone score
     max_{a >= 0} 2 g_a^T a - a^T G_a a is closed form (interior or one ray); if max > tau_cone the winner is seeded from
     its exact bent columns (cone fit against the residual projected off J_theta) and added (or split, by distance),
     kept if the misfit drops by more than tau_cone;
  4. loss of lock only (fit not valid, or a residual spike): sub-step between frames t-1 and t, then a cone cold start.
tau_cone: the 1% quantile of the maximum cone score over the strip under noise alone (simulated, 2 force DOF).
"""
import time
import numpy as np
from scipy.optimize import lsq_linear, nnls

from . import contacts as C
from . import solve
from . import slide as SL

DEF = dict(max_iter=150, eq_substeps=4, eq_backoffs=3, eq_tol_rel=1e-9, eps_J=1e-4, n_equil=6, n_corrector=4, merge_mm=1.5, a_drop=1e-10,
           ds_max=10.0, da_floor=0.02, eta_hard=1e-4, lm=False, lm_lambda0=1e-3, lm_max=1e6, dphi_max=0.05, rho_max=0.5,
           alphas=(1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625))


def pn_pt(a, mu):
    a = np.asarray(a, float).reshape(-1, 2)
    return a[:, 0] + a[:, 1], mu * (a[:, 0] - a[:, 1])


# ------------------------------------------------------------------ Stage 3 in cone coordinates
def jacobian(arch, W, x, s, a, mu, T, frame="interp"):
    """J_theta (n_obs x 3m) for theta = (a+_1..m, a-_1..m, s_1..m), and dx/dtheta."""
    rod = arch.rod; pn, pt = pn_pt(a, mu)
    dp, dpt, ds = C.force_derivatives(rod, x, s, pn, pt, frame)
    D = np.concatenate([dp + mu * dpt, dp - mu * dpt, ds], 0)[:, rod.f0:rod.f1].T
    X = T.solve(D)
    return W @ X[arch.obs_free_cols()], X


def _step(Jt, rhs, lb, ub, lam=0.0):
    c = np.linalg.norm(Jt, axis=0); act = np.isfinite(c) & (c > 0) & (ub - lb > 1e-15)
    d = np.zeros(Jt.shape[1])
    if act.any():
        A = Jt[:, act] / c[act]; b = rhs
        if lam > 0:
            A = np.vstack([A, np.sqrt(lam) * np.eye(A.shape[1])]); b = np.r_[rhs, np.zeros(A.shape[1])]
        d[act] = lsq_linear(A, b, bounds=(lb[act] * c[act], ub[act] * c[act]), method="bvls").x / c[act]
    return d


def _clean(s, a, o):
    """Drop contacts without force; merge contacts closer than merge_mm."""
    keep = a.sum(1) > o["a_drop"]; s, a = s[keep], a[keep]
    order = np.argsort(s); s, a = s[order], a[order]
    while len(s) > 1:
        g = np.diff(s); i = int(np.argmin(g))
        if g[i] >= o["merge_mm"]:
            break
        w = a[i].sum() + a[i + 1].sum()
        sm = (a[i].sum() * s[i] + a[i + 1].sum() * s[i + 1]) / w if w > 0 else 0.5 * (s[i] + s[i + 1])
        s = np.r_[s[:i], sm, s[i + 2:]]; a = np.vstack([a[:i], a[i] + a[i + 1], a[i + 2:]])
    return s, a


def fit(arch, W, y, s0, a0, mu, x_start=None, frame="interp", **opts):
    """Stage 3 in (a+, a-, s). Returns dict(s, a (m, 2), pn, pt, x, J, valid, converged, reason, iterations, factorizations)."""
    o = {**DEF, **opts}
    rod = arch.rod; lo, hi = C.domain(rod); cols = arch.obs_free_cols(); y = np.asarray(y, float).ravel()
    robs = lambda x_: W @ (y - arch.observe(x_).ravel())
    s = np.clip(np.atleast_1d(np.asarray(s0, float)), lo, hi); a = np.maximum(np.asarray(a0, float).reshape(-1, 2), 0.0)
    s, a = _clean(s, a, o)
    x = arch.x0.copy() if x_start is None else np.array(x_start, float)
    info = dict(iterations=0, factorizations=0)

    def out(x_, valid, conv, reason):
        r_ = robs(x_); pn, pt = pn_pt(a, mu)
        return dict(s=s.copy(), a=a.copy(), pn=pn, pt=pt, x=x_, J=float(r_ @ r_), valid=bool(valid), converged=bool(conv), reason=reason, **info)
    pn, pt = pn_pt(a, mu)
    if len(s) == 0:
        x, ok, _ = solve.equilibrium(rod, x, frame=frame)
        return out(x, ok, ok, "no contacts")
    for _ in range(o["eq_backoffs"]):                        # equilibrium at the seed loads (backed off past a limit load)
        xe, ok, _ = solve.equilibrium(rod, x, s, pn, pt, frame=frame, max_substeps=o["eq_substeps"])
        if ok:
            break
        a = 0.6 * a; pn, pt = pn_pt(a, mu)
    if not ok:
        return out(x, False, False, "no equilibrium for the seed loads")
    x = xe; J = float(robs(x) @ robs(x)); cb = None; x_fac = None; need = True; R_prev = None; lam = o["lm_lambda0"] if o["lm"] else 0.0
    Jhist = [J]
    for it in range(o["max_iter"]):
        info["iterations"] = it + 1; m = len(s)
        if m == 0:
            x, ok, _ = solve.equilibrium(rod, x, frame=frame)
            return out(x, ok, ok, "all contacts dropped")
        pn, pt = pn_pt(a, mu)
        R = solve.residual(rod, x, s, pn, pt, frame); rn = float(np.linalg.norm(R))
        eq_tol = o["eq_tol_rel"] * max(0.1, float(pn.sum())) + 1e-12; fresh = False
        if need or cb is None or SL._rotation(x, x_fac) > o["dphi_max"] or (R_prev is not None and rn > o["rho_max"] * R_prev and rn > eq_tol):
            _, ab = rod.grad_band(x); cb = rod.factor(ab); info["factorizations"] += 1
            if cb is None:
                return out(x, False, False, "elastic stiffness not positive definite")
            x_fac = x.copy(); need = False; fresh = True
        U, V, _ = SL.follower_lowrank(rod, x, s, pn, frame, pt=pt); T = SL.Tangent(rod, cb, U, V)
        if T.sig_min < o["eta_hard"]:
            return out(x, False, False, "follower tangent singular (limit point)")
        if rn > eq_tol:                                      # equilibrate the current state first
            xf = rod.free(x); moved = False
            for _ in range(o["n_equil"]):
                xn = rod.full(xf + T.solve(-R)); Rn = solve.residual(rod, xn, s, pn, pt, frame); rnn = float(np.linalg.norm(Rn))
                if not np.isfinite(rnn) or rnn >= rn:
                    break
                xf, x, R, rn, moved = rod.free(xn), xn, Rn, rnn, True
                if rn < eq_tol:
                    break
            if rn > eq_tol and not fresh:
                need = True
                continue
            if moved:
                J = float(robs(x) @ robs(x)); U, V, _ = SL.follower_lowrank(rod, x, s, pn, frame, pt=pt); T = SL.Tangent(rod, cb, U, V)
        dx_eq = T.solve(-R); Jt, X = jacobian(arch, W, x, s, a, mu, T, frame)
        rhs = robs(x) - W @ dx_eq[cols]
        lb = np.r_[-a[:, 0], -a[:, 1], np.maximum(lo - s, -o["ds_max"])]
        ub = np.r_[np.maximum(a[:, 0], o["da_floor"]), np.maximum(a[:, 1], o["da_floor"]), np.minimum(hi - s, o["ds_max"])]
        d = _step(Jt, rhs, lb, ub, lam)
        if rn < eq_tol:                                      # Fisher stop on the undamped step, at a fresh factorization
            d0 = d if lam == 0 else _step(Jt, rhs, lb, ub, 0.0)
            if float(np.sum((Jt @ d0) ** 2)) < o["eps_J"]:
                if fresh:
                    return out(x, True, True, "converged")
                need = True
                continue
        pred = J - float(np.sum((rhs - Jt @ d) ** 2)); acc = False
        for al in o["alphas"]:
            a_tr = np.maximum(a + al * np.c_[d[:m], d[m:2 * m]], 0.0); s_tr = np.clip(s + al * d[2 * m:], lo, hi)
            pn_t, pt_t = pn_pt(a_tr, mu)
            xf = rod.free(x) + al * (dx_eq + X @ d); x_tr = rod.full(xf)
            Rt = solve.residual(rod, x_tr, s_tr, pn_t, pt_t, frame); n0 = float(np.linalg.norm(Rt)); bad = not np.isfinite(n0)
            for _ in range(o["n_corrector"]):
                if bad or n0 < eq_tol:
                    break
                xf = xf + T.solve(-Rt); x_tr = rod.full(xf)
                Rt = solve.residual(rod, x_tr, s_tr, pn_t, pt_t, frame); n1 = float(np.linalg.norm(Rt))
                bad = (not np.isfinite(n1)) or (n1 > n0 and n1 > eq_tol); n0 = n1
            if bad:
                continue
            J_tr = float(robs(x_tr) @ robs(x_tr))
            if J_tr < J or (n0 < rn and J_tr <= J * (1 + 1e-9) + 1e-12):
                acc = True
                break
        if not acc:
            if not fresh:
                need = True
                continue
            if lam < o["lm_max"]:                            # no step decreases J at a fresh tangent: switch damping on (or
                lam = o["lm_lambda0"] if lam == 0 else 10 * lam   # raise it); damped steps shorten and turn toward steepest
                continue                                     # descent, which decreases J unless the point is stationary
            if rn < eq_tol:                                  # even the maximum damping cannot decrease J, in equilibrium:
                return out(x, True, True, "stationary")      # stationary to first order (e.g. a large-residual optimum)
            return out(x, False, False, "line search failed")
        if lam > 0:                                          # damping on (by option or after a failed line search): adapt it
            gain = (J - J_tr) / max(pred, 1e-300)
            lam = min(4 * lam, o["lm_max"]) if gain < 0.25 else (max(lam / 3, 1e-12) if gain > 0.75 else lam)
        R_prev = rn; x, s, a, J = x_tr, s_tr, a_tr, J_tr
        s, a = _clean(s, a, o)
        Jhist.append(J)                                      # relative stagnation: < 1e-6 of J gained over 5 accepted steps
        if len(Jhist) >= 6 and Jhist[-6] - Jhist[-1] < 1e-6 * Jhist[-1] and n0 < eq_tol:
            return out(x, True, True, "stationary")
    return out(x, False, False, "iteration limit")


# ------------------------------------------------------------------ columns, cone score, threshold
def node_columns(arch, W, x, s_cur, a_cur, mu, s_eval, frame="interp"):
    """Whitened responses at state x to unit normal and tangential pushes at s_eval (adjoint form), and the tangent."""
    rod = arch.rod
    _, ab = rod.grad_band(x); cb = rod.factor(ab)
    if cb is None:
        return None, None, None
    pn, pt = pn_pt(a_cur, mu) if len(s_cur) else (np.zeros(0), np.zeros(0))
    U, V, _ = SL.follower_lowrank(rod, x, np.asarray(s_cur, float), pn, frame, pt=pt); T = SL.Tangent(rod, cb, U, V)
    G = np.zeros((rod.nf, W.shape[0])); G[arch.obs_free_cols()] = W.T
    Y = T.solve_T(G); n = len(s_eval)
    dp, dpt, _ = C.force_derivatives(rod, x, np.asarray(s_eval, float), np.ones(n), np.zeros(n), frame)
    return (dp[:, rod.f0:rod.f1] @ Y).T, (dpt[:, rod.f0:rod.f1] @ Y).T, T


def cone_score(gn, gt, G11, G12, G22, mu):
    """Vectorized max_{a >= 0} 2 g_a^T a - a^T G_a a in ray coordinates (rays n +- mu t); returns (score, a+ , a-)."""
    g1, g2 = gn + mu * gt, gn - mu * gt                     # g_a = R^T g
    A11 = G11 + 2 * mu * G12 + mu * mu * G22; A22 = G11 - 2 * mu * G12 + mu * mu * G22; A12 = G11 - mu * mu * G22
    det = A11 * A22 - A12 * A12
    with np.errstate(divide="ignore", invalid="ignore"):
        ip = (A22 * g1 - A12 * g2) / det; im = (A11 * g2 - A12 * g1) / det
        v_int = np.where((ip >= 0) & (im >= 0) & (det > 0), g1 * ip + g2 * im, -np.inf)
        rp = np.where(A11 > 0, np.maximum(g1, 0) / A11, 0.0); rm = np.where(A22 > 0, np.maximum(g2, 0) / A22, 0.0)
    v_p, v_m = g1 * rp, g2 * rm
    best = np.maximum(np.maximum(v_int, v_p), v_m)
    ap = np.where(v_int >= np.maximum(v_p, v_m), ip, np.where(v_p >= v_m, rp, 0.0))
    am = np.where(v_int >= np.maximum(v_p, v_m), im, np.where(v_p >= v_m, 0.0, rm))
    return np.maximum(best, 0.0), np.nan_to_num(ap), np.nan_to_num(am)


def cone_threshold(arch, W, mu, alpha=0.01, draws=20000, points=1000, seed=0):
    """tau_cone: the (1 - alpha) quantile of the maximum cone score over the strip under noise alone (whitened data
    N(0, I)), by simulation. Returns (tau_cone, the 1-DOF normal-only quantile for comparison)."""
    lo, hi = C.domain(arch.rod); s = np.linspace(lo + 1e-6, hi - 1e-6, points)
    An, At, _ = node_columns(arch, W, arch.x0, [], np.zeros((0, 2)), mu, s)
    G11 = np.sum(An * An, 0); G12 = np.sum(An * At, 0); G22 = np.sum(At * At, 0)
    keep = G11 > 1e-12 * G11.max()
    rng = np.random.default_rng(seed); mx_cone, mx_n = [], []
    for k in range(0, draws, 1000):
        d = rng.standard_normal((W.shape[0], min(1000, draws - k)))
        gn = An[:, keep].T @ d; gt = At[:, keep].T @ d
        sc, _, _ = cone_score(gn, gt, G11[keep, None], G12[keep, None], G22[keep, None], mu)
        mx_cone.append(sc.max(0)); mx_n.append((np.maximum(gn, 0) ** 2 / G11[keep, None]).max(0))
    return float(np.quantile(np.concatenate(mx_cone), 1 - alpha)), float(np.quantile(np.concatenate(mx_n), 1 - alpha))


class RestColumns:
    """Rest-state whitened normal / tangential columns of the fine nodes (for the birth scan's Gram matrices)."""

    def __init__(self, arch, W, fine_s, mu, frame="interp"):
        self.s = np.asarray(fine_s, float)
        self.An, self.At, _ = node_columns(arch, W, arch.x0, [], np.zeros((0, 2)), mu, self.s, frame)
        self.arch, self.W, self.mu, self.frame = arch, W, mu, frame

    def at(self, s):
        An, At, _ = node_columns(self.arch, self.W, self.arch.x0, [], np.zeros((0, 2)), self.mu, np.atleast_1d(s), self.frame)
        return An, At


def birth(arch, W, y, cur, rest, mu, tau, split_radius=30.0, frame="interp", **fit_opts):
    """One birth attempt: scan, seed the winner, add or split (by distance, the other as fallback). Returns (fit, info)."""
    y = np.asarray(y, float).ravel(); s, a, x = cur["s"], cur["a"], cur["x"]
    r = W @ (y - arch.observe(x).ravel())
    An_b, At_b, T = node_columns(arch, W, x, s, a, mu, rest.s, frame)
    if T is None:
        return cur, dict(stop="stiffness")
    gn, gt = An_b.T @ r, At_b.T @ r                           # = b_j^T psi (adjoint)
    An0, At0 = rest.An.copy(), rest.At.copy()
    if len(s):                                               # project off Q0 = [a_n, a_t, a'_f] of the active contacts
        pn, pt = pn_pt(a, mu); h = 0.01
        an, at = rest.at(s); anp, atp = rest.at(s + h); anm, atm = rest.at(s - h)
        af = ((anp - anm) * pn + (atp - atm) * pt) / (2 * h)
        Q, _ = np.linalg.qr(np.column_stack([an, at, af]))
        An0 = An0 - Q @ (Q.T @ An0); At0 = At0 - Q @ (Q.T @ At0)
    G11 = np.sum(An0 * An0, 0); G12 = np.sum(An0 * At0, 0); G22 = np.sum(At0 * At0, 0)
    full = np.sum(rest.An * rest.An, 0) + np.sum(rest.At * rest.At, 0)
    sc, _, _ = cone_score(gn, gt, G11, G12, G22, mu)
    sc = np.where((G11 + G22) > 1e-3 * full, sc, 0.0)
    if len(s):
        sc = np.where(np.min(np.abs(rest.s[:, None] - s[None, :]), 1) > 1.0, sc, 0.0)
    j = int(np.argmax(sc)); S = float(sc[j])
    if S <= tau:
        return cur, dict(stop="no birth", S_max=S)
    # seed: exact bent columns of the winner, projected off J_theta, cone fit against the residual
    an_w, at_w = An_b[:, j], At_b[:, j]
    if len(s):
        Jt, _ = jacobian(arch, W, x, s, a, mu, T, frame); Q, _ = np.linalg.qr(Jt)
        an_w = an_w - Q @ (Q.T @ an_w); at_w = at_w - Q @ (Q.T @ at_w)
    _, ap, am = cone_score(np.array([an_w @ r]), np.array([at_w @ r]), np.array([an_w @ an_w]), np.array([an_w @ at_w]), np.array([at_w @ at_w]), mu)
    a_new = np.array([max(ap[0], 1e-4), max(am[0], 1e-4)]); sj = float(rest.s[j])
    cands = []
    if len(s):
        k = int(np.argmin(np.abs(s - sj)))
        tot = a[k].sum(); delta = float(np.clip(abs(sj - s[k]) * np.sqrt(a_new.sum() / max(tot, 1e-12)), 2.5, 15.0))
        split = (np.r_[np.delete(s, k), s[k] - delta, s[k] + delta], np.vstack([np.delete(a, k, 0), a[k] / 2, a[k] / 2]))
        add = (np.r_[s, sj], np.vstack([a, a_new]))
        cands = [split, add] if abs(sj - s[k]) <= split_radius else [add, split]
    else:
        cands = [(np.array([sj]), a_new[None, :])]
    for s_c, a_c in cands:
        new = fit(arch, W, y, s_c, a_c, mu, x_start=x, frame=frame, **fit_opts)
        if new["valid"] and len(new["s"]) > len(s) and cur["J"] - new["J"] > tau * (len(new["s"]) - len(s)):
            return new, dict(S_max=S, s_birth=sj, accepted=True, iterations=new["iterations"])
    return cur, dict(S_max=S, s_birth=sj, accepted=False)


def death(arch, W, y, cur, mu, tau, frame="interp", **fit_opts):
    """Wald drop scores (no solves beyond the tangent); a warm drop refit only if the weakest is below 2 tau."""
    s, a, x = cur["s"], cur["a"], cur["x"]; m = len(s)
    if m == 0:
        return cur, dict()
    rod = arch.rod; _, ab = rod.grad_band(x); cb = rod.factor(ab)
    if cb is None:
        return cur, dict(stop="stiffness")
    pn, pt = pn_pt(a, mu); U, V, _ = SL.follower_lowrank(rod, x, s, pn, frame, pt=pt)
    Jt, _ = jacobian(arch, W, x, s, a, mu, SL.Tangent(rod, cb, U, V), frame)
    wald = np.zeros(m)
    for k in range(m):
        ck = [k, m + k]; other = [i for i in range(3 * m) if i not in (k, m + k, 2 * m + k)]
        Ak = Jt[:, ck]
        if other:
            Q, _ = np.linalg.qr(Jt[:, other]); Ak = Ak - Q @ (Q.T @ Ak)
        wald[k] = float(np.sum((Ak @ a[k]) ** 2))
    k = int(np.argmin(wald))
    if wald[k] >= 2 * tau:
        return cur, dict(wald_min=float(wald[k]))
    new = fit(arch, W, y, np.delete(s, k), np.delete(a, k, 0), mu, x_start=x, frame=frame, **fit_opts)
    if new["valid"] and new["J"] - cur["J"] < tau:
        return new, dict(wald_min=float(wald[k]), removed=float(s[k]))
    return cur, dict(wald_min=float(wald[k]), kept=True)


def cold(arch, W, y, rest, mu, tau, coarse_every=10, frame="interp", **fit_opts):
    """Loss-of-lock cold start: cone-ray NNLS on coarse nodes (rest state), islands -> contacts, then Stage 3."""
    y = np.asarray(y, float).ravel(); d = W @ (y - arch.observe(arch.x0).ravel())
    idx = np.arange(0, len(rest.s), coarse_every); An, At = rest.An[:, idx], rest.At[:, idx]
    coef, _ = nnls(np.hstack([An + mu * At, An - mu * At]), d)
    n = len(idx); ap, am = coef[:n], coef[n:]; tot = ap + am
    s0, a0, run = [], [], []
    for i in range(n + 1):
        if i < n and tot[i] > 1e-9 * max(tot.max(), 1e-300):
            run.append(i)
        elif run:
            w = tot[run]; s0.append(float(np.average(rest.s[idx[run]], weights=w))); a0.append([ap[run].sum(), am[run].sum()]); run = []
    if not s0:
        return fit(arch, W, y, [], np.zeros((0, 2)), mu, frame=frame, **fit_opts)
    return fit(arch, W, y, s0, a0, mu, frame=frame, **fit_opts)


def zero_state(arch, W, y):
    r = W @ (np.asarray(y, float).ravel() - arch.observe(arch.x0).ravel())
    return dict(s=np.zeros(0), a=np.zeros((0, 2)), pn=np.zeros(0), pt=np.zeros(0), x=arch.x0.copy(), J=float(r @ r), valid=True,
                converged=True, reason="no contacts", iterations=0, factorizations=0)


def track_frame(arch, W, y, rest, mu, tau, prev=None, y_prev=None, count_cap=None, spike=10.0, max_births=2,
                substeps=(0.25, 0.5, 0.75, 1.0), budget_s=5.0, frame="interp", **fit_opts):
    """One frame of the sequential tracker. prev: the previous frame's result (or None: start from rest)."""
    t0 = time.perf_counter(); it = 0; events = []; mode = "warm"
    over = lambda: time.perf_counter() - t0 > budget_s       # per-frame time budget: no further remedies once used
    y = np.asarray(y, float).ravel()
    if prev is None or len(prev["s"]) == 0:
        cur = zero_state(arch, W, y)
    else:
        cur = fit(arch, W, y, prev["s"], prev["a"], mu, x_start=prev["x"], frame=frame, **fit_opts); it += cur["iterations"]
        warm_first = cur
        if not cur["valid"] and not fit_opts.get("lm") and not over():   # loss of lock, first remedy: LM damping
            c_lm = fit(arch, W, y, prev["s"], prev["a"], mu, x_start=prev["x"], frame=frame, **{**fit_opts, "lm": True}); it += c_lm["iterations"]
            if c_lm["valid"]:
                cur = c_lm; mode = "warm-lm"
        if not cur["valid"] and y_prev is not None and not over():   # loss of lock: sub-step between the two shapes
            st = prev; ok = True
            for lam in substeps:
                y_l = np.asarray(y_prev, float) + lam * (y - np.asarray(y_prev, float))
                st = fit(arch, W, y_l, st["s"], st["a"], mu, x_start=st["x"], frame=frame, **fit_opts); it += st["iterations"]
                if not st["valid"] or over():
                    ok = ok and st["valid"]
                    break
            cur = st if ok else cur; mode = "substep" if ok else mode
        if not cur["valid"] and over():                      # budget used: keep the best attempt so far, flagged
            cur = dict(min((c_ for c_ in (warm_first, cur) if c_ is not None), key=lambda c_: c_["J"]), valid=True); mode = "budget"
        if not cur["valid"]:
            warm_try = cur
            c2 = cold(arch, W, y, rest, mu, tau, frame=frame, **fit_opts); it += c2["iterations"]
            if c2["valid"] and c2["J"] < warm_try["J"]:
                cur = c2; mode = "cold"
            else:                                            # never trade a near miss for a worse cold fit
                cur = dict(warm_try, valid=True); mode = "warm-unconverged"
    cur, dinfo = death(arch, W, y, cur, mu, tau, frame=frame, **fit_opts) if not over() else (cur, dict(skipped="budget"))
    events.append(("death", dinfo))
    for _ in range(max_births):
        if over():
            events.append(("birth", dict(skipped="budget"))); break
        if count_cap is not None and len(cur["s"]) >= count_cap:
            break
        cur, binfo = birth(arch, W, y, cur, rest, mu, tau, frame=frame, **fit_opts); events.append(("birth", binfo))
        if not binfo.get("accepted"):
            break
    if len(cur["s"]) and cur["J"] > spike * len(y) * 100 and mode != "cold" and not over():   # gross residual spike
        c2 = cold(arch, W, y, rest, mu, tau, frame=frame, **fit_opts)
        if c2["valid"] and c2["J"] < cur["J"]:
            cur = c2; mode = "cold"
    cur = dict(cur); cur["mode"] = mode; cur["gn_iterations"] = it; cur["events"] = events; cur["seconds"] = time.perf_counter() - t0
    return cur