"""Stage 4: bent-state adjoint scan for missed or merged contacts (method document Section 3.4, Appendix A.3).

At a fitted state x* with residual r = W (y - h(x*)):
  psi = K_tot(x*)^{-T} H^T W^T r                 one exact-tangent adjoint solve (Woodbury: follower terms included)
  num_j = b_j^T psi = a_j(x*)^T r               for every fine node j (b_j: unit inward push at node j, bent frame);
                                                 a positive value means a push at j would lower the misfit
  d0_j^2 = |a_j(x0)|^2 - |Q0^T a_j(x0)|^2        rest-consistent projected norm (variant "projected", default); Q0 spans
                                                 q0="exact" (default, method eq. 20): {a(s_k; x0), a'(s_k; x0)} of the
                                                 active contacts, from the exact continuous-frame evaluator (no solves);
                                                 q0="edges" (ablation): the rest columns of the active edges' endpoints;
                                                 variant "unprojected": |a_j(x0)|^2 (ablation, method doc variant D)
  rho_j = d0_j^2 / |a_j(x0)|^2,  S_j = max(0, num_j)^2 / d0_j^2  for rho_j >= eps_proj (nodes on active edges skipped)
If max S_j > tau_pre (0.5 tau): one exact bent column a_j*(x*) gives p_lin = num_j* / |P_perp a_j*(x*)|^2 (P_perp
removes the active contacts' Jacobian columns); then
  split (peak within split_radius of the nearest contact k): (s_k, p_k) -> (s_k -+ delta, p_k / 2),
        delta = clip(|s_j* - s_k| sqrt(p_lin / p_k), delta_merge + h_sim, delta_max): keeps the pair's total load,
        centroid and spread;
  add   otherwise: (s_j*, p_lin).
branch="distance" (default) decides by distance along the strip (split_radius: 3 coarse spacings, where Stage 1 merges
pairs). branch="rho" uses the method document's overlap rule rho_j* < 0.5, which on this arch almost always says
"split": push responses are globally correlated, so a node 47 mm from a contact still has rho = 0.012. If the first
choice is rejected, the other one is tried once. The candidate is refitted (SlideGN, warm start) and kept only if the
misfit drops by more than tau per added contact.
"""
import numpy as np

from . import contacts as C
from . import slide as SL


class FineDictionary:
    """Rest-state whitened responses of every free node (the fine dictionary A_sim) and their squared norms."""

    def __init__(self, sens):
        rod = sens.arch.rod; self.sens = sens
        self.nodes = rod.free_nodes.copy(); self.s = rod.s[self.nodes]
        self.A0 = sens.a(self.s)                            # (n_sim, 66)
        self.n2 = np.einsum("ij,ij->i", self.A0, self.A0)


def scores(arch, W, y, fit, fine, variant="projected", eps_proj=1e-3, frame="interp", q0="exact", fr=False):
    """Scan scores at the fit's state. Returns dict(S, num, d2, rho, T, Bf, r) or None if K is not positive definite."""
    rod = arch.rod; x = fit["x"]; s = np.asarray(fit["s"], float); p = np.asarray(fit["p"], float)
    y = np.asarray(y, float).ravel(); cols = arch.obs_free_cols()
    r = W @ (y - arch.observe(x).ravel())
    _, ab = rod.grad_band(x); cb = rod.factor(ab)
    if cb is None:
        return None
    qr_ = np.asarray(fit.get("r", np.zeros(len(s))), float) if fr else None
    U, V, _ = SL.follower_lowrank(rod, x, s, p, frame, pt=None if qr_ is None else qr_ * p)
    T = SL.Tangent(rod, cb, U, V)
    g = np.zeros(rod.nf); g[cols] = W.T @ r                   # H^T W^T r on the free dofs
    psi = T.solve_T(g)
    Bt, _, _ = C.force_derivatives(rod, x, fine.s, np.ones(len(fine.s)), None, frame)
    Bf = Bt[:, rod.f0:rod.f1]                                 # unit pushes at the bent state, (n_sim, nf)
    num = Bf @ psi
    d2 = fine.n2.copy()
    if variant == "projected" and len(s) and q0 == "exact":
        a_s, da_s = fine.sens.a_da(s)                        # exact rest a(s_k), a'(s_k): span {a, a'} per contact
        Q, _ = np.linalg.qr(np.vstack([a_s, da_s]).T)
        d2 = fine.n2 - np.sum((fine.A0 @ Q) ** 2, axis=1)
    elif variant == "projected" and len(s):
        e, _ = C.locate(rod, s); idx = []
        for node in np.r_[e, e + 1]:
            i = int(node - fine.nodes[0])
            if 0 <= i < len(fine.nodes):
                idx.append(i)
        if idx:
            Q, _ = np.linalg.qr(fine.A0[sorted(set(idx))].T)
            d2 = fine.n2 - np.sum((fine.A0 @ Q) ** 2, axis=1)
    d2 = np.maximum(d2, 0.0)
    rho = np.where(fine.n2 > 0, d2 / np.maximum(fine.n2, 1e-300), 0.0)
    ok = (rho >= eps_proj) & (fine.n2 > 0) & (d2 > 0)
    S = np.zeros_like(num); S[ok] = np.maximum(num[ok], 0.0) ** 2 / d2[ok]
    return dict(S=S, num=num, d2=d2, rho=rho, T=T, Bf=Bf, r=r)


def stage4(arch, W, y, fit, fine, tau, tau_pre=None, variant="projected", eps_proj=1e-3, delta_merge=1.5,
           delta_max=15.0, max_add=4, branch="distance", split_radius=30.0, q0="exact", frame="interp", **slide_opts):
    """Scan, seed, refit and test until no candidate passes. Returns (fit, history)."""
    rod = arch.rod; h_sim = float(rod.lbar[rod.n_clamp]); cols = arch.obs_free_cols()
    tau_pre = 0.5 * tau if tau_pre is None else tau_pre
    fr = slide_opts.get("mu", 0.0) > 0
    cur = dict(s=np.asarray(fit["s"], float), p=np.asarray(fit["p"], float), r=np.asarray(fit.get("r", np.zeros(len(fit["s"]))), float),
               x=fit["x"], J=float(fit["J"]), valid=bool(fit.get("valid", True)))
    hist = []
    for _ in range(max_add):
        sc = scores(arch, W, y, cur, fine, variant, eps_proj, frame, q0, fr)
        if sc is None:
            hist.append(dict(stop="stiffness not positive definite")); break
        j = int(np.argmax(sc["S"])); Sj = float(sc["S"][j])
        if Sj <= tau_pre:
            hist.append(dict(stop="no candidate above tau_pre", S_max=Sj)); break
        s, p, x, qq = cur["s"], cur["p"], cur["x"], cur["r"]
        a_bent = W @ sc["T"].solve(sc["Bf"][j])[cols]          # exact bent column of the winning node
        if len(s):
            Jt, _ = SL.jacobian(arch, W, x, s, p, sc["T"], frame, r=qq if fr else None)
            Q, _ = np.linalg.qr(Jt)
            a_perp = a_bent - Q @ (Q.T @ a_bent)
        else:
            a_perp = a_bent
        p_lin = max(float(sc["num"][j]), 0.0) / max(float(a_perp @ a_perp), 1e-300)
        sj = float(fine.s[j])
        k = int(np.argmin(np.abs(s - sj))) if len(s) else -1
        if branch == "rho":
            first = "split" if (len(s) and sc["rho"][j] < 0.5) else "add"
        else:
            first = "split" if (len(s) and abs(sj - s[k]) <= split_radius) else "add"
        modes = [first] + ([("add" if first == "split" else "split")] if len(s) else [])
        accepted = None
        for mode in modes:
            if mode == "split":                             # moment-preserving split of the nearest contact
                delta = float(np.clip(abs(sj - s[k]) * np.sqrt(p_lin / max(p[k], 1e-300)), delta_merge + h_sim, delta_max))
                s_c = np.r_[np.delete(s, k), s[k] - delta, s[k] + delta]; p_c = np.r_[np.delete(p, k), p[k] / 2, p[k] / 2]
                r_c = np.r_[np.delete(qq, k), 0.0, 0.0]
            else:                                           # add a missed contact
                s_c = np.r_[s, sj]; p_c = np.r_[p, p_lin]; r_c = np.r_[qq, 0.0]
            new = SL.slide_gn(arch, W, y, s_c, p_c, x_start=x, frame=frame, r_init=r_c, **{**slide_opts, "prefit": False})   # warm start: no pre-fit
            if not new["valid"]:                            # retry with the load pre-fit (seed loads can be far off)
                new = SL.slide_gn(arch, W, y, s_c, p_c, x_start=x, frame=frame, r_init=r_c, **{**slide_opts, "prefit": True})
            added = len(new["s"]) - len(s); gain = cur["J"] - new["J"]
            ok = new["valid"] and added >= 1 and gain > tau * added
            hist.append(dict(mode=mode, s_candidate=sj, distance=abs(sj - s[k]) if len(s) else None, S=Sj, rho=float(sc["rho"][j]),
                             p_lin=p_lin, gain=gain, added=added, accepted=bool(ok), refit=new["reason"]))
            if ok:
                accepted = new
                break
        if accepted is None:
            break
        cur = dict(s=accepted["s"], p=accepted["p"], r=accepted["r"], x=accepted["x"], J=accepted["J"], valid=accepted["valid"])
    return cur, hist
