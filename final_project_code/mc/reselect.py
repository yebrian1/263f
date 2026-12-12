"""Bent-state re-selection: the original multi-contact search (forward_tests/glrt_multi.py, local mode), made part of
the pipeline.

At a fitted state x* (contacts s, p and friction ratios r):
  1. linearize at x*: whitened responses of a unit NORMAL push and a unit TANGENTIAL push at every fine node, through
     the exact follower tangent of the current contacts (columns An, At); the current contacts' own columns give the
     linearized data  d = W (y - h(x*)) + A_cur f_cur  (the shape that the contact forces explain, to first order);
  2. search positions on that linear model by single-contact replacement: start from the current set (or the current
     set plus the best added node, for one more contact), then repeat: move any one contact anywhere on the strip with the
     others fixed, until no improvement (k * n_sim exact fits per round; no joint (2w+1)^k moves). Every candidate set's forces
     are fitted EXACTLY: least squares with pn >= 0 and pt free (with friction), by enumerating which contacts are
     active (a contact without normal force has no tangential force);
  3. load-transfer refit: from the current equilibrium, keep the current contacts and add the selected new positions at
     a small force (r = 0); Stage 3 moves the load, the friction signs follow from the local Jacobian, and contacts left
     without force drop out (the removal chain trims to the target count). Kept if the nonlinear misfit improves (same
     count) or improves by more than tau per added contact. Cost: linear in n_sim, polynomial in the number of contacts.
Positions JUMP to wherever the bent-state model puts them and friction is solved directly, which a continuous slide
from r = 0 cannot do when the true friction ratio is large (both25: about 1.2) and the path passes near limit points.
"""
import itertools
import numpy as np

from . import contacts as C
from . import slide as SL


def bent_columns(arch, W, x, s_cur, p_cur, q_cur, s_eval, fr, frame="interp"):
    """Whitened responses at state x to unit normal (and, if fr, tangential) pushes at s_eval: (An, At or None).
    Adjoint form: Y = K_tot^-T H^T W^T (n_obs solves), then A^T = D Y with D the push patterns; O(n_obs n_sim), the
    same numbers as one solve per column. The tangent includes the current contacts' follower terms."""
    rod = arch.rod
    _, ab = rod.grad_band(x); cb = rod.factor(ab)
    if cb is None:
        return None, None
    s_cur = np.asarray(s_cur, float); p_cur = np.asarray(p_cur, float)
    pt_cur = None if (q_cur is None or len(s_cur) == 0) else np.asarray(q_cur, float) * p_cur
    U, V, _ = SL.follower_lowrank(rod, x, s_cur, p_cur, frame, pt=pt_cur)
    T = SL.Tangent(rod, cb, U, V)
    G = np.zeros((rod.nf, W.shape[0])); G[arch.obs_free_cols()] = W.T          # H^T W^T on the free dofs
    Y = T.solve_T(G)                                                            # (nf, n_obs)
    n = len(s_eval)
    dp, dpt, _ = C.force_derivatives(rod, x, np.asarray(s_eval, float), np.ones(n), np.zeros(n), frame)
    D = np.concatenate([dp, dpt], 0) if fr else dp
    A = (D[:, rod.f0:rod.f1] @ Y).T
    return A[:, :n], (A[:, n:] if fr else None)


def fit_sets(An, At, d, sets):
    """Exact fit of every node set (M, k): minimize |d - A x|^2 over x = (pn_1..pn_k[, pt_1..pt_k]), pn >= 0, pt free,
    a contact with pn = 0 having pt = 0. Returns (value = misfit change, <= 0; x (M, k or 2k))."""
    sets = np.asarray(sets, int); M, k = sets.shape
    cols = [An[:, sets[:, i]] for i in range(k)] + ([At[:, sets[:, i]] for i in range(k)] if At is not None else [])
    A = np.stack(cols, axis=2)                                     # (n_obs, M, u)
    G = np.einsum("omi,omj->mij", A, A); b = np.einsum("omi,o->mi", A, d)
    u = A.shape[2]; best_v = np.zeros(M); best_x = np.zeros((M, u))
    for mask in range(1, 1 << k):                                  # which contacts carry a normal force
        act = [i for i in range(k) if mask >> i & 1]
        keep = act + ([k + i for i in act] if At is not None else [])
        Gk = G[:, keep][:, :, keep]
        Gk = Gk + 1e-12 * np.maximum(np.trace(Gk, axis1=1, axis2=2), 1e-30)[:, None, None] * np.eye(len(keep))
        try:
            xk = np.linalg.solve(Gk, b[:, keep][..., None])[..., 0]
        except np.linalg.LinAlgError:
            continue
        feas = np.all(xk[:, :len(act)] > 0, axis=1)
        v = -np.einsum("mi,mi->m", b[:, keep], xk)
        upd = feas & (v < best_v)
        if upd.any():
            xb = np.zeros((int(upd.sum()), u)); xb[:, keep] = xk[upd]; best_v[upd] = v[upd]; best_x[upd] = xb
    return best_v, best_x


def search(An, At, d, start, k, add=False, window=3, gap=3, anchors=3, max_rounds=5):
    """Local search over node sets of size k (indices into the fine nodes). start: the current set (size k), or of size
    k - 1 with add=True (the best `anchors` added nodes start the search). Returns (value, set, x) or (0, None, None)."""
    n = An.shape[1]
    ok = lambda S: len(set(S)) == len(S) and all(b - a > gap for a, b in zip(S[:-1], S[1:]))
    n_fit = [0]

    def best_of(cands):
        cs = sorted({tuple(sorted(S)) for S in cands})
        cs = [S for S in cs if ok(S)]
        if not cs:
            return (0.0, None, None)
        n_fit[0] += len(cs)
        v, x = fit_sets(An, At, d, cs); i = int(np.argmin(v))
        return (float(v[i]), cs[i], x[i])
    if add:
        S0 = list(start)
        cand = [tuple(sorted(S0 + [j])) for j in range(n) if j not in S0]
        cand = [S for S in cand if ok(S)]
        if not cand:
            return 0.0, None, None, n_fit[0]
        v, _ = fit_sets(An, At, d, cand); n_fit[0] += len(cand)
        starts = [cand[i] for i in np.argsort(v)[:anchors]]
    else:
        starts = [tuple(sorted(start))]
    cur = best_of(starts)
    for _ in range(max_rounds):
        if cur[1] is None:
            break
        S = list(cur[1]); cands = []
        for i in range(k):                                         # move one contact anywhere, the others fixed:
            for j in range(n):                                     # k * n_sim sets per round, no joint (2w+1)^k grid
                T = S.copy(); T[i] = j; cands.append(T)
        new = best_of(cands)
        if new[1] is None or new[0] >= cur[0] - 1e-12:
            break
        cur = new
    return cur[0], cur[1], cur[2], n_fit[0]


def reselect(arch, W, y, fine, fit, k=None, tau=None, passes=3, window=3, gap=3, anchors=3, frame="interp", **slide_opts):
    """Re-select the contacts of `fit` (dict s, p, r, x, J, valid) at the bent state. k = len(fit s) (same count: kept
    if the misfit improves) or len + 1 (one more contact: kept if the misfit improves by more than tau).
    Returns (fit, history)."""
    fr = slide_opts.get("mu", 0.0) > 0; mu = float(slide_opts.get("mu", 0.0))
    y = np.asarray(y, float).ravel()
    cur = dict(s=np.asarray(fit["s"], float), p=np.asarray(fit["p"], float),
               r=np.asarray(fit.get("r", np.zeros(len(fit["s"]))), float), x=fit["x"], J=float(fit["J"]), valid=bool(fit.get("valid", True)))
    m0 = len(cur["s"]); k = m0 if k is None else k
    add = k == m0 + 1
    if k <= 0 or (not add and k != m0):
        return cur, []
    hist = []
    for it in range(passes):
        s, p, x = cur["s"], cur["p"], cur["x"]
        q = cur["r"] if fr else None
        An, At = bent_columns(arch, W, x, s, p, q, fine.s, fr, frame)
        if An is None:
            hist.append(dict(stop="stiffness not positive definite")); break
        d = W @ (y - arch.observe(x).ravel())
        if len(s):
            Acn, Act = bent_columns(arch, W, x, s, p, q, s, fr, frame)
            d = d + Acn @ p + (Act @ (q * p) if fr else 0.0)
        start = [int(np.argmin(np.abs(fine.s - si))) for si in s]
        v, S, xs, nfit = search(An, At, d, start, k if not add else len(s) + 1, add=add, window=window, gap=gap, anchors=anchors)
        if S is None:
            hist.append(dict(stop="no admissible set")); break
        kk = len(S); pn = xs[:kk]; pt = xs[kk:] if fr else np.zeros(kk)
        on = pn > 0
        if not on.any():
            hist.append(dict(stop="no contact carries force")); break
        s_new = fine.s[np.array(S)][on]; p_new = pn[on]
        # load transfer from the current equilibrium: keep the current contacts at their forces, add the selected
        # positions that are not already contacts at a small force with r = 0, and let Stage 3 move the load; friction
        # signs follow from the local Jacobian along the way (no sign guessing); contacts that end without force drop
        far = [i_ for i_ in range(len(s_new)) if len(s) == 0 or np.min(np.abs(s - s_new[i_])) > 1.5]
        s_u = np.r_[s, s_new[far]]; p_u = np.r_[p, np.maximum(0.1 * p_new[far], 1e-3)]
        r_u = np.r_[cur["r"], np.zeros(len(far))] if fr else None
        target = k if not add else len(s) + 1
        new = SL.slide_gn(arch, W, y, s_u, p_u, x_start=x, r_init=r_u, frame=frame, **{**slide_opts, "prefit": False})
        if new["valid"] and len(new["s"]) > target:              # trim to the target count (removal chain)
            from . import count as CT
            lv = CT.removal_chain(arch, W, y, dict(s=new["s"], p=new["p"], r=new["r"], x=new["x"], J=new["J"], valid=True),
                                  frame=frame, **slide_opts)
            kk_ = max([c_ for c_ in lv if c_ <= target], default=0)
            new = dict(lv[kk_], reason=new["reason"])
        added = len(new["s"]) - len(s)
        gain = cur["J"] - new["J"]
        accept = new["valid"] and (gain > (tau if (add and tau is not None) else 1e-9) * max(added, 1) if add else gain > 1e-9)
        if add:
            accept = accept and added >= 1
        hist.append(dict(pass_=it, mode="add" if add else "same", set_s=[float(v_) for v_ in fine.s[np.array(S)]],
                         lin_value=v, n_fitted=nfit, refit=new["reason"], gain=float(gain), added=int(added), accepted=bool(accept)))
        if not accept:
            break
        same_set = (not add) and len(new["s"]) == len(cur["s"]) and np.allclose(np.sort(new["s"]), np.sort(cur["s"]), atol=0.5)
        cur = dict(s=new["s"], p=new["p"], r=new["r"], x=new["x"], J=float(new["J"]), valid=bool(new["valid"]))
        add = False; k = len(cur["s"])
        if same_set:
            break
    return cur, hist
