"""Contact-count decision after Stage 3 (method document Section 3.3, Algorithm 1).

Removal chain: from the Stage 3 fit with m contacts, remove the weakest contact (smallest whitened signal
p_k |dh/dp_k|) and refit the rest (SlideGN, warm-started from the previous state), down to zero contacts. Every level
k of the chain is a fitted model with k contacts and misfit J_k.

Rules (both read the same chain):
  topdown   plain top-down pruning: from the top, remove while the misfit rises by less than tau per removed contact.
  verify    prune-then-verify (default): from zero contacts upward, accept the next level while its misfit drop exceeds
            tau per added contact, but never above the top-down count. Backward pruning alone keeps noise contacts that
            prop each other up (5-6% false contacts on noise-only frames in step 3, mostly 2-5 contacts); requiring each
            step up from zero to pass its own test removes those.
"""
import numpy as np

from . import slide as SL


def zero_fit(arch, W, y):
    """The model with no contact: the rest shape."""
    r = W @ (np.asarray(y, float).ravel() - arch.observe(arch.x0).ravel())
    return dict(s=np.zeros(0), p=np.zeros(0), r=np.zeros(0), x=arch.x0.copy(), J=float(r @ r), valid=True)


def contact_signal(arch, W, x, s, p, frame="interp", r=None):
    """Whitened signal of each contact at state x: p_k |W H dx/dp_k| (falls back to p if K is not positive definite)."""
    rod = arch.rod
    _, ab = rod.grad_band(x); cb = rod.factor(ab)
    if cb is None:
        return np.asarray(p, float)
    U, V, _ = SL.follower_lowrank(rod, x, s, p, frame, pt=None if r is None else np.asarray(r) * np.asarray(p))
    Jt, _ = SL.jacobian(arch, W, x, s, p, SL.Tangent(rod, cb, U, V), frame, r=r)
    m = len(s)
    return np.asarray(p, float) * np.linalg.norm(Jt[:, :m], axis=0)


def removal_chain(arch, W, y, fit, frame="interp", **slide_opts):
    """Levels {count: dict(s, p, x, J, valid)} from the fit's count down to 0, removing the weakest contact each time.
    A refit can drop or merge further contacts, so a count can be skipped; the best fit seen for each count is kept."""
    fr = slide_opts.get("mu", 0.0) > 0
    cur = dict(s=np.asarray(fit["s"], float), p=np.asarray(fit["p"], float), r=np.asarray(fit.get("r", np.zeros(len(fit["s"]))), float),
               x=fit["x"], J=float(fit["J"]), valid=bool(fit["valid"]))
    levels = {len(cur["s"]): cur}
    while len(cur["s"]) > 0:
        k = int(np.argmin(contact_signal(arch, W, cur["x"], cur["s"], cur["p"], frame, r=cur["r"] if fr else None)))
        s2, p2, r2 = np.delete(cur["s"], k), np.delete(cur["p"], k), np.delete(cur["r"], k)
        if len(s2) == 0:
            nxt = zero_fit(arch, W, y)
        else:
            r = SL.slide_gn(arch, W, y, s2, p2, x_start=cur["x"], frame=frame, r_init=r2, **{**slide_opts, "prefit": False})   # warm start: no pre-fit
            nxt = dict(s=r["s"], p=r["p"], r=r["r"], x=r["x"], J=r["J"], valid=r["valid"])
        m = len(nxt["s"])
        if m >= len(cur["s"]):                               # no progress (should not happen): stop the chain
            break
        if m not in levels or nxt["J"] < levels[m]["J"]:
            levels[m] = nxt
        cur = nxt
    if 0 not in levels:
        levels[0] = zero_fit(arch, W, y)
    return levels


def decide(levels, tau):
    """Counts chosen by the two rules: dict(topdown=k, verify=k)."""
    ks = sorted(levels); J = {k: levels[k]["J"] for k in ks}
    k_top = ks[-1]; i = len(ks) - 1
    while i > 0:                                             # plain top-down pruning
        a, b = ks[i - 1], ks[i]
        if J[a] - J[b] < tau * (b - a):
            k_top = a; i -= 1
        else:
            break
    k_ver = 0
    for a, b in zip(ks[:-1], ks[1:]):                        # verify upward from zero, up to the top-down count
        if b > k_top:
            break
        if J[a] - J[b] > tau * (b - a):
            k_ver = b
        else:
            break
    return dict(topdown=int(k_top), verify=int(k_ver))
