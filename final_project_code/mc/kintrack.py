"""Sequential tracking with kinematic contacts (mc/kin.py): the probes impose positions, the forces are reactions.

Per frame:
  1. warm fit: the previous contacts' material points s, their positions c re-seeded at the OBSERVED strip position at s,
     the previous shape and reactions as the start (Gauss-Newton with the friction cone, mc/kin.fit);
  2. death: Wald test of each contact's reaction, W_k = lambda_k^T Cov(lambda_k)^-1 lambda_k with Cov from the
     Gauss-Newton covariance (J^T J)^-1 mapped through dlambda/dtheta (no extra solves); if the weakest is below 2 tau, a
     warm refit without it, kept if the misfit rises by less than tau;
  3. birth: one adjoint solve through the (symmetric) KKT system at the fitted state gives g_j = (b_jn, b_jt)^T psi at every
     fine node; with the rest-state 2x2 Gram of each node projected off the current Jacobian, the linearized cone score
     (mc/cone.cone_score); if its maximum exceeds tau, the new contact is pinned at the observed strip position there and
     the fit is redone, kept if the misfit drops by more than tau;
  4. loss of lock only (the warm fit fails): cone-NNLS seeds on the rest-state model (mc/cone.cold's dictionary), then
     the kinematic fit from the observed shape.
"""
import time
import numpy as np
from scipy.optimize import nnls

from . import contacts as C
from . import cone as CN
from . import kin as K


def zero_state(arch, W, y):
    r = W @ (np.asarray(y, float).ravel() - arch.observe(arch.x0).ravel())
    return dict(s=np.zeros(0), c=np.zeros((0, 2)), lam=np.zeros((0, 2)), pn=np.zeros(0), pt=np.zeros(0), x=arch.x0.copy(),
                J=float(r @ r), ok=True, chol=True, iterations=0, reason="no contacts", rho=None)


_REST = {}


def s_range(arch, x, max_angle_deg=60.0, n=400):
    if REGION == "aperture":
        return (float(arch.s_dot[1]), float(arch.s_dot[-2]))
    if REGION == "observable" and _REST.get("rest") is not None:
        rest = _REST["rest"]; ok = observable(arch, rest, rest.s)
        if ok.any():
            idx = np.flatnonzero(ok); return (float(rest.s[idx[0]]), float(rest.s[idx[-1]]))
    return _s_range_vertical(arch, x, max_angle_deg, n)


def _s_range_vertical(arch, x, max_angle_deg=60.0, n=400):
    """Admissible material interval at shape x: the contiguous stretch around the apex where a probe from above can push
    (push direction within max_angle of straight down); every contact is kept inside it in every fit."""
    lo, hi = C.domain(arch.rod); ss = np.linspace(lo, hi, n); ok = admissible(arch, x, ss, max_angle_deg)
    if not ok.any():
        return (lo, hi)
    top = int(np.argmax(np.where(ok, x[np.clip(np.searchsorted(arch.rod.s, ss), 0, arch.rod.N - 1), 1], -np.inf)))
    i0 = top; i1 = top
    while i0 > 0 and ok[i0 - 1]:
        i0 -= 1
    while i1 < n - 1 and ok[i1 + 1]:
        i1 += 1
    return (float(ss[i0]), float(ss[i1]))


def _fit(arch, W, y, s, x0, lam0, mu, **kw):
    if len(s) == 0:
        return zero_state(arch, W, y)
    rng = s_range(arch, arch.x0 if x0 is None else x0)
    s = np.clip(np.asarray(s, float), rng[0], rng[1])
    c0 = K.observed_at(arch, y, s)
    return K.fit(arch, W, y, s, c0, x0=x0, lam0=lam0, mu=mu, s_range=rng, **kw)


def _psi(arch, W, cur, y):
    """Adjoint psi = KKT^-1 (H^T W^T r, 0) on the free dofs (the KKT matrix is symmetric: lab-frame reactions)."""
    rod = arch.rod; x = cur["x"]; r = W @ (np.asarray(y, float).ravel() - arch.observe(x).ravel())
    G = np.zeros(rod.nf); G[arch.obs_free_cols()] = W.T @ r
    _, ab = rod.grad_band(x)
    if len(cur["s"]) == 0:
        cb = rod.factor(ab); return rod.solve(cb, G), r
    Cm, _, _ = K.cmat(rod, cur["s"]); rho = cur.get("rho") or float(np.max(ab[0]))
    cb = rod.factor(K._add_band(ab, Cm, rho)); KiCt = rod.solve(cb, Cm.T); KiG = rod.solve(cb, G)
    S = Cm @ KiCt; dl = np.linalg.solve(S, -Cm @ KiG)           # K_rho px - C^T pl = G, C px = 0
    return KiG + KiCt @ dl, r


def scale_of(arch, cur):
    """Model-error scale of the current fit: misfit per degree of freedom, at least 1 (camera noise alone gives 1)."""
    dof = max(1, 2 * arch.n_obs - 3 * len(cur["s"]))
    return max(1.0, float(cur["J"]) / dof)


def node_columns(arch, W, cur):
    """Exact bent-state whitened responses of unit normal / tangential pushes at every fine node, the current contacts
    held (KKT), from n_obs adjoint solves (O(n_obs n_sim)); projected off the current Jacobian when there are contacts."""
    rod = arch.rod; x = cur["x"]; _, ab = rod.grad_band(x)
    G = np.zeros((rod.nf, W.shape[0])); G[arch.obs_free_cols()] = W.T
    if len(cur["s"]) == 0:
        Yx = rod.solve(rod.factor(ab), G)
    else:
        Cm, _, _ = K.cmat(rod, cur["s"]); rho = cur.get("rho") or float(np.max(ab[0]))
        cb = rod.factor(K._add_band(ab, Cm, rho)); KiCt = rod.solve(cb, Cm.T); KiG = rod.solve(cb, G)
        Yx = KiG + KiCt @ np.linalg.lstsq(Cm @ KiCt, -Cm @ KiG, rcond=None)[0]
    return Yx


REGION = "aperture"      # candidate region: "vertical" (push direction within 60 deg of down), "aperture" (between the outermost
                         # tracked interior dots: the sensor's instrumented span, no parameter) or "observable" (sensitivity floor)
OBS_FLOOR = 0.05         # observable: rest-state sensitivity of a node >= this fraction of the strip's maximum


def observable(arch, rest, s_eval):
    """Nodes whose rest-state whitened response (normal and tangential) is at least OBS_FLOOR of the strip's maximum: a
    mechanics-only mask (near the clamps a dot-scale model error would need an absurd force); frame-invariant."""
    full = np.sqrt(np.sum(rest.An ** 2, 0) + np.sum(rest.At ** 2, 0)); ok = full >= OBS_FLOOR * full.max()
    return np.interp(np.asarray(s_eval, float), rest.s, ok.astype(float)) > 0.5


def admissible(arch, x, s_eval, max_angle_deg=60.0):
    """Points a probe from above can push: the push direction (inward normal) within max_angle of straight down."""
    n, _ = K.frames(arch.rod, x, s_eval)
    return -n[:, 1] >= np.cos(np.radians(max_angle_deg))


def score(arch, W, y, cur, rest, mu, min_sep=3.0, max_angle_deg=60.0, cache=None):
    """Largest exact linearized cone score of one more contact (bent-state Gram through the KKT system, projected off the
    current contacts' Jacobian), over the admissible points; returns (score, index into rest.s)."""
    rod = arch.rod; x = cur["x"]; n = len(rest.s); r = W @ (np.asarray(y, float).ravel() - arch.observe(x).ravel())
    Yx = node_columns(arch, W, cur)
    dp, dpt, _ = C.force_derivatives(rod, x, rest.s, np.ones(n), np.zeros(n))
    An = (dp[:, rod.f0:rod.f1] @ Yx).T; At = (dpt[:, rod.f0:rod.f1] @ Yx).T
    if len(cur["s"]):
        Jo, _, _ = K.jacobian(arch, W, x, cur["lam"], cur["s"], cur.get("rho") or 1.0)
        Q, _ = np.linalg.qr(Jo); An -= Q @ (Q.T @ An); At -= Q @ (Q.T @ At)
    gn, gt = An.T @ r, At.T @ r
    G11 = np.sum(An * An, 0); G12 = np.sum(An * At, 0); G22 = np.sum(At * At, 0)
    sc, _, _ = CN.cone_score(gn, gt, G11, G12, G22, mu)
    full = np.sum(rest.An ** 2, 0) + np.sum(rest.At ** 2, 0)
    region = (admissible(arch, x, rest.s, max_angle_deg) if REGION == "vertical" else
              ((rest.s >= arch.s_dot[1]) & (rest.s <= arch.s_dot[-2])) if REGION == "aperture" else observable(arch, rest, rest.s))
    sc = np.where(((G11 + G22) > 1e-6 * full) & region, sc, 0.0)
    if len(cur["s"]):
        sc = np.where(np.min(np.abs(rest.s[:, None] - cur["s"][None, :]), 1) > min_sep, sc, 0.0)
    j = int(np.argmax(sc))
    if cache is not None:
        cache.update(Yx=Yx, Q=(Q if len(cur["s"]) else None), r=r)
    return float(sc[j]), j


def projected_residual2(arch, W, y, cur):
    """|r~|^2, the residual projected off the current contacts' Jacobian: an exact upper bound on every node's birth score
    and on the split screen (both are squared projections of r~ onto a subspace)."""
    r = W @ (np.asarray(y, float).ravel() - arch.observe(cur["x"]).ravel())
    if len(cur["s"]):
        Jo, _, _ = K.jacobian(arch, W, cur["x"], cur["lam"], cur["s"], cur.get("rho") or 1.0)
        Q, _ = np.linalg.qr(Jo); r = r - Q @ (Q.T @ r)
    return float(r @ r)


def birth(arch, W, y, cur, rest, mu, tau, min_sep=3.0, early=True, mu_birth=None):
    """One birth attempt: screen with the linearized score, refit, keep if the misfit gain exceeds tau as well.
    tau: the threshold for this frame (noise level, or the calibrated tau(D), see track_frame)."""
    thr = tau
    if early and projected_residual2(arch, W, y, cur) <= thr:           # no node can pass: exact early exit
        return cur, dict(S_max=None, thr=thr, accepted=False, skipped="bound")
    cache = {}
    S, j = score(arch, W, y, cur, rest, mu if mu_birth is None else mu_birth, min_sep, cache=cache)
    if S <= thr:
        return cur, dict(S_max=S, thr=thr, s_cand=float(rest.s[j]), accepted=False, cache=cache)
    s_new = np.r_[cur["s"], rest.s[j]]; lam0 = np.vstack([cur["lam"], np.zeros((1, 2))])
    mus = mu if mu_birth is None else np.r_[np.full(len(cur["s"]), mu), mu_birth]
    new = _fit(arch, W, y, s_new, cur["x"], lam0, mus)
    ok = np.isfinite(new["J"]) and len(new["s"]) == len(s_new) and cur["J"] - new["J"] > thr and np.all(new["pn"] > 0)
    if ok:
        new = dict(new); new["origin"] = list(cur.get("origin") or ["birth"] * len(cur["s"])) + ["birth"]
    return (new if ok else cur), dict(S_max=S, s_birth=float(rest.s[j]), accepted=bool(ok))


def split(arch, W, y, cur, mu, tau, s_cand=None, cache=None, d_min=2.5, d_max=15.0, memory=None, mu_birth=None, tau_far=None):
    """Split move (merged-contact recovery): the strongest contact k becomes two contacts at s_k -+ delta, each with half
    its reaction (total force and moment preserved, so the refit starts at the current equilibrium); delta is the distance
    to the birth scan's best candidate when that lies within 2 d_max, clipped to [d_min, d_max], else d_max / 2.
    Screened first by its linearized gain: the response to the force pattern (-lambda at s_k, +lambda/2 at s_k -+ delta)
    from the birth scan's adjoint responses (cache), projected off the current Jacobian, best amplitude >= 0; the refit is
    tried only if that exceeds tau, and kept, like a birth, only if the misfit drops by more than tau."""
    if len(cur["s"]) == 0:
        return cur, dict(accepted=False)
    rod = arch.rod; lo, hi = C.domain(rod); k = int(np.argmax(cur["pn"])); sk = float(cur["s"][k])
    d = abs(s_cand - sk) if (s_cand is not None and abs(s_cand - sk) <= 2 * d_max) else 0.5 * d_max
    d = float(np.clip(d, d_min, d_max))
    pair = np.clip([sk - d, sk + d], lo + 1e-6, hi - 1e-6)
    if cache and cache.get("Yx") is not None:
        x = cur["x"]; n, t = K.frames(rod, x, [sk]); lam = cur["lam"][k]; pn, pt = float(n[0] @ lam), float(t[0] @ lam)
        F = (C.forces(rod, x, pair, np.full(2, 0.5 * pn), np.full(2, 0.5 * pt)) - C.forces(rod, x, [sk], [pn], [pt])).ravel()[rod.f0:rod.f1]
        w = F @ cache["Yx"]
        if cache.get("Q") is not None:
            w = w - cache["Q"] @ (cache["Q"].T @ w)
        g = float(w @ cache["r"]); lin = g * g / max(float(w @ w), 1e-300) if g > 0 else 0.0
        if lin <= tau:
            return cur, dict(split_of=sk, delta=d, lin=lin, accepted=False)
        if memory and memory.get("age", 0) < 15 and abs(memory["s"] - sk) < 1.0 and lin < 2.0 * memory["lin"]:   # (expires)
            return cur, dict(split_of=sk, delta=d, lin=lin, accepted=False, skipped="memory")   # screen score has doubled
    else:
        lin = None
    s_new = np.r_[np.delete(cur["s"], k), pair]
    lam0 = np.vstack([np.delete(cur["lam"], k, 0), 0.5 * cur["lam"][k], 0.5 * cur["lam"][k]])
    mus = mu if mu_birth is None else np.r_[np.full(len(cur["s"]) - 1, mu), mu_birth, mu_birth]
    new = _fit(arch, W, y, s_new, cur["x"], lam0, mus)
    ok = (np.isfinite(new["J"]) and len(new["s"]) == len(cur["s"]) + 1 and np.all(new["pn"] > 0))
    local = bool(ok and np.max(np.abs(np.asarray(new["s"])[-2:] - sk)) <= d_max)    # the pair stayed in the split neighbourhood
    gain = float(cur["J"] - new["J"]) if ok else -np.inf
    # tau_split is the statistic of a LOCAL split; a refit that carried a contact beyond d_max is a birth in disguise and is
    # judged by the birth threshold (tau_far); with tau = -inf (calibration recording) a non-local split counts as no split
    ok = ok and gain > tau                                   # (locality is recorded, not enforced: see method notes)
    if ok:
        org = list(cur.get("origin") or ["birth"] * len(cur["s"])); gone = org.pop(k)
        if gone.startswith("split"):                             # splitting one sibling leaves the other alone
            org = ["birth" if o == gone else o for o in org]
        tag = f"split:{np.random.randint(1 << 30)}"
        new = dict(new); new["origin"] = org + [tag, tag]
    info = dict(split_of=sk, delta=d, accepted=bool(ok), local=local)
    if not ok and lin is not None:
        info["memory"] = dict(s=sk, lin=lin)
    return (new if ok else cur), info


def wald(arch, W, cur):
    """Wald statistic of every contact's reaction (zero reaction = no contact), from the Gauss-Newton covariance."""
    m = len(cur["s"])
    if m == 0:
        return np.zeros(0)
    Jo, dL, _ = K.jacobian(arch, W, cur["x"], cur["lam"], cur["s"], cur.get("rho") or 1.0)
    cov = np.linalg.pinv(Jo.T @ Jo); out = np.zeros(m)
    for k in range(m):
        L = dL[2 * k:2 * k + 2]; Ck = L @ cov @ L.T
        out[k] = float(cur["lam"][k] @ np.linalg.pinv(Ck) @ cur["lam"][k])
    return out


def death(arch, W, y, cur, mu, tau, tau_pair=None, pair_dist=30.0):
    """Wald test of the weakest contact; its removal is kept if the misfit rises by less than the threshold. A contact with
    a neighbour within pair_dist is tested as the reverse of a split (tau_pair, the split threshold), any other as the
    reverse of a birth (tau), so a contact is never judged by a stricter test than the one that created it."""
    if len(cur["s"]) == 0:
        return cur, dict()
    w = wald(arch, W, cur); k = int(np.argmin(w))
    origin = list(cur.get("origin") or ["birth"] * len(cur["s"]))
    if tau_pair is not None and origin[k].startswith("split") and origin.count(origin[k]) == 2:
        tau = min(tau, tau_pair)                                 # un-splitting a live pair: the inverse of the split test
    if w[k] >= 2 * tau and cur["pn"][k] > 0:
        return cur, dict(wald_min=float(w[k]))
    keep = np.arange(len(cur["s"])) != k
    new = _fit(arch, W, y, cur["s"][keep], cur["x"], cur["lam"][keep], mu)
    ok = np.isfinite(new["J"]) and new["J"] - cur["J"] < tau       # never accept a removal that worsens the fit beyond tau
    if ok:
        org = [o for i, o in enumerate(origin) if keep[i]]
        org = ["birth" if (o.startswith("split") and org.count(o) == 1) else o for o in org]   # lone survivor: an ordinary contact
        new = dict(new); new["origin"] = org
    return (new if ok else cur), dict(wald_min=float(w[k]), removed=float(cur["s"][k]) if ok else None)


def cold(arch, W, y, rest, mu, coarse_every=10):
    """Cone-NNLS seeds on the rest-state model (islands -> material points), then the kinematic fit from the observed shape."""
    y = np.asarray(y, float).ravel(); d = W @ (y - arch.observe(arch.x0).ravel())
    idx = np.arange(0, len(rest.s), coarse_every)
    rng = s_range(arch, arch.x0); idx = idx[(rest.s[idx] >= rng[0]) & (rest.s[idx] <= rng[1])] if REGION != "vertical" else idx[admissible(arch, arch.x0, rest.s[idx])]
    An, At = rest.An[:, idx], rest.At[:, idx]
    coef, _ = nnls(np.hstack([An + mu * At, An - mu * At]), d); n = len(idx); tot = coef[:n] + coef[n:]
    s0, run = [], []
    for i in range(n + 1):
        if i < n and tot[i] > 1e-9 * max(tot.max(), 1e-300):
            run.append(i)
        elif run:
            s0.append(float(np.average(rest.s[idx[run]], weights=tot[run]))); run = []
    if not s0:
        return zero_state(arch, W, y)
    return _fit(arch, W, y, np.array(s0), None, None, mu)


def deformation(arch, W, y):
    """D: the measured shape's departure from rest, whitened, per coordinate (no fit; independent of the contacts)."""
    r = W @ (np.asarray(y, float).ravel() - arch.observe(arch.x0).ravel())
    return float(r @ r) / len(r)


def track_frame(arch, W, y, rest, mu, tau, prev=None, count_cap=None, max_births=2, tau_fn=None, record=False, try_split=True,
                tau_split_fn=None, mu_birth=None, record_split=False):
    """tau: noise-level threshold (tau_cone). tau_fn (calibrated on real data, calibrate_kin.py): births and deaths use
    max(tau, tau_fn(D)), D the deformation magnitude (model error grows with it, independently of how many contacts the
    current fit has). record: also return S_next (the next birth's score, no fit) and D, for calibration."""
    t0 = time.perf_counter(); mode = "warm"; events = []; y = np.asarray(y, float).ravel(); it = 0
    if prev is None or len(prev["s"]) == 0:
        cur = zero_state(arch, W, y)
    else:
        cur = _fit(arch, W, y, prev["s"], prev["x"], prev["lam"], mu); it += cur["iterations"]
        cur = dict(cur); cur["origin"] = list(prev.get("origin") or ["birth"] * len(prev["s"]))
        if not np.isfinite(cur["J"]):
            cur = zero_state(arch, W, y); mode = "reset"         # loss of lock: restart from zero contacts; the birth and
                                                                  # split moves below rebuild the configuration in this frame
            cur = dict(cur); cur["origin"] = ["birth"] * len(cur["s"])
    _REST["rest"] = rest
    D = deformation(arch, W, y); thr = tau if tau_fn is None else max(tau, float(tau_fn(D)))
    def tsplit(m_):                                           # split threshold for a split in an m-contact state
        if tau_split_fn is None:
            return thr
        f = tau_split_fn.get(min(m_, 2), tau_split_fn.get(1)) if isinstance(tau_split_fn, dict) else tau_split_fn
        return thr if f is None else max(tau, float(f(D)))
    thr_split = tsplit(1)
    memory = (prev or {}).get("split_memory")
    if memory:
        memory = dict(memory, age=memory.get("age", 0) + 1)       # a rejected split is retried at the latest after 15 frames
    cur, di = death(arch, W, y, cur, mu, thr, tau_pair=tsplit(max(1, len(cur["s"]) - 1)) if tau_split_fn is not None else None)
    events.append(("death", di))
    for _ in range(max_births):
        if count_cap is not None and len(cur["s"]) >= count_cap:
            break
        cur, bi = birth(arch, W, y, cur, rest, mu, thr, early=not record, mu_birth=mu_birth); events.append(("birth", bi))
        if not bi.get("accepted"):
            thr_split = tsplit(len(cur["s"]))
            split_possible = bi.get("skipped") != "bound" or (thr_split < thr and projected_residual2(arch, W, y, cur) > thr_split)
            if try_split and len(cur["s"]) and split_possible:   # add failed: maybe a merged pair
                cache = bi.pop("cache", None)
                if cache is None:                                # the birth scan was skipped by its own bound
                    cache = {}; score(arch, W, y, cur, rest, mu if mu_birth is None else mu_birth, cache=cache); s_c = None
                else:
                    s_c = bi.get("s_cand")
                cur, si = split(arch, W, y, cur, mu, thr_split, s_c, cache, memory=memory, mu_birth=mu_birth, tau_far=thr); events.append(("split", si))
                if si.get("memory"):
                    memory = si["memory"]
                if si.get("accepted"):
                    memory = None; continue
            break
    for _, e in events:                                  # the cached solver arrays are not part of the log
        e.pop("cache", None)
    extra = {}
    if record:
        cache = {}
        extra = dict(S_next=score(arch, W, y, cur, rest, mu, cache=cache)[0], scale=scale_of(arch, cur))
        if record_split and len(cur["s"]):                # actual misfit gain of splitting the strongest contact, accepted or not
            new, si = split(arch, W, y, cur, mu, -np.inf, None, cache, mu_birth=mu_birth)
            extra.update(split_gain=float(cur["J"] - new["J"]) if si.get("accepted") else 0.0, split_lin=si.get("lin"))
    cur = dict(cur); cur.update(split_memory=memory, D=D, thr=thr, mode=mode, events=events, gn_iterations=it, seconds=time.perf_counter() - t0, **extra)
    return cur