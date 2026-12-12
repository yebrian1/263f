"""Identifiability bounds (method document, Section 2), computed on the simulated arch.

Linearized at the rest shape x0, a unit inward push at material position s moves the whitened observed dots by
    a(s) = W H0 K0^{-1} b(s)            (66 coordinates, units 1/N; b(s) = dF/dp of a pin at s),
where K0 is the stiffness at rest and H0 selects the observed dot coordinates. From a(s):
    force floor               p_min(s) = gamma / |a(s)|
    two-contact resolution    dS_min(sbar; P) = sqrt(2 gamma P / (p1 p2 |a''_perp(sbar)|)),
                              a''_perp = part of a'' orthogonal to span{a, a'}; equal loads: P dS^2 >= 8 gamma / |a''_perp|
    detection margin          gamma = sqrt(tau) + Phi^-1(1 - beta), with tau the threshold for a contact anywhere on the
                              strip: from Rice's formula for continuous positions (rice_margin, default), or Bonferroni
                              over c candidate nodes, tau = [Phi^-1(1 - alpha / c)]^2 (margin, conservative baseline)
    coarse grid               h_coarse <= min_sbar dS_min(sbar; P_max) / 3
All solves reuse one banded Cholesky factor of K0: Y = K0^{-1} H0^T W^T (66 back-substitutions), then a(s) = Y^T b(s).
Derivatives along s are central differences of a(s) over one rod edge (the response varies on a 10 mm scale, the edge
is 1 mm), checked against two-edge differences in the bounds script.

The stiffness margin (for P_max) is traced by load continuation with the exact forward solver (solve.py): at every
converged load the ratio of the Cholesky pivots of K(x) to those at rest (the method's validity flag) and the smallest
eigenvalue of K(x) and smallest singular value of the exact tangent K - dF/dx, each relative to rest.
"""
import numpy as np
from scipy.stats import norm

from . import contacts as C
from . import solve
from .solve import general_band


# ------------------------------------------------------------------ noise models and thresholds
def noise_covariance(n_obs, sigma, shared=0.0):
    """Covariance (2 n_obs x 2 n_obs, mm^2) of the observed coordinates (x0, y0, x1, y1, ...).
    sigma: total standard deviation per coordinate and frame (mm); shared: the part of it common to all dots on each axis
    (a frame-to-frame shift of the whole picture), so the independent part is sqrt(sigma^2 - shared^2)."""
    if shared > sigma:
        raise ValueError("the shared part cannot exceed the total per-coordinate noise")
    n = 2 * n_obs; ax = np.arange(n) % 2
    S = (sigma ** 2 - shared ** 2) * np.eye(n)
    for a in (0, 1):
        m = ax == a; S[np.ix_(m, m)] += shared ** 2
    return S


def whitener(Sigma):
    """W = L^{-1} with Sigma = L L^T, so that W e has unit covariance."""
    L = np.linalg.cholesky(Sigma)
    return np.linalg.solve(L, np.eye(len(Sigma)))


def rice_margin(sens, alpha=0.01, power=0.8, n_grid=4001):
    """(tau, gamma, L, c_eff) for a contact at a CONTINUOUS position. The one-contact statistic is the maximum over s of
    Z(s) = a(s)^T r / |a(s)|, a smooth Gaussian process with unit variance under noise. Rice's formula bounds its
    exceedance: P(max Z > u) <= (1 - Phi(u)) + L / (2 pi) exp(-u^2 / 2), where L is the length of the curve a(s)/|a(s)|
    on the unit sphere as s runs over the strip. Solving for P = alpha gives the threshold u = sqrt(tau); c_eff = alpha /
    (1 - Phi(u)) is the equivalent number of independent positions (what Bonferroni's c would have to be)."""
    from scipy.optimize import brentq
    lo, hi = C.domain(sens.arch.rod)
    s = np.linspace(lo, hi, n_grid); a = sens.a(s); n = np.linalg.norm(a, axis=1)
    keep = n > 1e-9 * n.max(); u = a[keep] / n[keep, None]
    L = float(np.sum(np.linalg.norm(np.diff(u, axis=0), axis=1)))
    z = brentq(lambda z: norm.sf(z) + L / (2 * np.pi) * np.exp(-0.5 * z * z) - alpha, 0.5, 12.0)
    return float(z * z), float(z + norm.isf(1.0 - power)), L, float(alpha / norm.sf(z))


def margin(alpha=0.01, c=169, power=0.8):
    """(tau, gamma): squared-misfit threshold for a contact with Bonferroni over c candidate positions, and the
    amplitude margin a contact's signal needs to be detected with the given probability."""
    z = norm.isf(alpha / c)
    return float(z * z), float(z + norm.isf(1.0 - power))


# ------------------------------------------------------------------ sensitivities
class Sensitivity:
    """Whitened linear responses a(s) at the rest shape, for any positions s."""

    def __init__(self, arch, W, frame="interp"):
        self.arch, self.W, self.frame = arch, np.asarray(W, float), frame
        rod = arch.rod
        _, ab = rod.grad_band(arch.x0)
        self.cb = rod.factor(ab)
        if self.cb is None:
            raise RuntimeError("the rest stiffness is not positive definite")
        cols = arch.obs_free_cols()                                  # observed coordinates as free-block columns
        HtWt = np.zeros((rod.nf, len(cols))); HtWt[cols, :] = self.W.T
        self.Y = rod.solve(self.cb, HtWt)                            # (nf, 66): K0^{-1} H0^T W^T

    def b(self, s):
        """Unit inward push at each position s, as free-dof vectors (m, nf)."""
        rod = self.arch.rod; s = np.atleast_1d(s)
        dp, _, _ = C.force_derivatives(rod, self.arch.x0, s, np.ones(s.size), None, self.frame)
        return dp[:, rod.f0:rod.f1]

    def a(self, s):
        """Whitened responses (m, 66) [1/N]."""
        return self.b(s) @ self.Y

    def a_da(self, s):
        """Whitened responses a(s) and their exact derivatives along s, da/ds (both (m, 66)). The force is linear in p, so
        db/ds is the pins' position derivative at unit force (the dipole plus the frame turning, contacts.py)."""
        rod = self.arch.rod; s = np.atleast_1d(s)
        dp, _, ds = C.force_derivatives(rod, self.arch.x0, s, np.ones(s.size), None, self.frame)
        return dp[:, rod.f0:rod.f1] @ self.Y, ds[:, rod.f0:rod.f1] @ self.Y

    def derivatives(self, s, ds):
        """a, a' and a'' at positions s by central differences with step ds (mm)."""
        s = np.atleast_1d(s)
        am, a0, ap = self.a(s - ds), self.a(s), self.a(s + ds)
        return a0, (ap - am) / (2 * ds), (ap - 2 * a0 + am) / ds ** 2


def perp_norm(v, basis):
    """|part of v orthogonal to span(basis columns)| for each row of v with its own basis (m, n, k)."""
    out = np.empty(len(v))
    for i in range(len(v)):
        Q, _ = np.linalg.qr(basis[i]); w = v[i] - Q @ (Q.T @ v[i]); out[i] = np.linalg.norm(w)
    return out


def profile(sens, s, ds):
    """Along positions s: |a|, |a'|, |a''| and |a''_perp| (the part of a'' that one adjustable contact cannot absorb)."""
    a, a1, a2 = sens.derivatives(s, ds)
    k = perp_norm(a2, np.stack([a, a1], -1))
    return dict(s=np.asarray(s), a_norm=np.linalg.norm(a, axis=1), a1_norm=np.linalg.norm(a1, axis=1),
                a2_norm=np.linalg.norm(a2, axis=1), a2_perp=k)


def p_min(a_norm, gamma):
    return gamma / a_norm


def ds_min(a2_perp, gamma, P, split=0.5):
    """Two-contact resolution (mm) for total load P (N) split p1 = split P, p2 = (1 - split) P."""
    p1, p2 = split * P, (1 - split) * P
    return np.sqrt(2 * gamma * P / (p1 * p2 * a2_perp))


def single_contact_residual(sens, d, s_grid):
    """Smallest misfit |p a(s) - d| over positions s_grid (p >= 0 fitted at each s): how well ONE contact explains d."""
    A = sens.a(s_grid); den = np.einsum("ij,ij->i", A, A)
    ok = den > 1e-12 * den.max()                                         # the feet: the push lands on a clamped node
    A, sg, den = A[ok], np.asarray(s_grid)[ok], den[ok]
    p = np.maximum((A @ d) / den, 0.0)
    r = np.linalg.norm(p[:, None] * A - d[None, :], axis=1)
    i = int(np.argmin(r))
    return float(r[i]), float(sg[i]), float(p[i])


# ------------------------------------------------------------------ stiffness margin and limit load
def stiffness_state(rod, x, s, p, pt=None, pivots0=None, lam0=None, sig0=None, frame="interp"):
    """Pivot ratio min_i L_ii / L0_ii of K(x), smallest eigenvalue of K(x) and smallest singular value of the exact
    tangent K(x) - dF/dx, the last two relative to rest when the rest values are given."""
    _, ab = rod.grad_band(x)
    cb = rod.factor(ab)
    piv = None if cb is None else rod.pivots(cb)
    K = rod.band_to_dense(ab)
    lam = float(np.linalg.eigvalsh(K)[0])
    rows, cols, vals = C.follower_entries(rod, x, s, p, pt, frame)
    G = general_band(rod, ab, rows, cols, -vals)
    Keff = np.zeros((rod.nf, rod.nf)); n = rod.nf; KL = (G.shape[0] - 1) // 2
    for k in range(-KL, KL + 1):                                     # general band -> dense
        idx = np.arange(max(0, -k), min(n, n - k)); Keff[idx, idx + k] = G[KL - k, idx + k]
    sig = float(np.linalg.svd(Keff, compute_uv=False)[-1])
    out = dict(pd=cb is not None, lam_min=lam, sig_min=sig)
    if pivots0 is not None:
        out["pivot_ratio"] = float(np.min(piv / pivots0)) if piv is not None else 0.0
    if lam0 is not None:
        out["lam_ratio"] = lam / lam0
    if sig0 is not None:
        out["sig_ratio"] = sig / sig0
    return out


def load_path(arch, s, split, p_start=0.002, growth=1.15, p_cap=2.0, refine=4, frame="interp"):
    """Increase the total load P (N), shared over the pins at positions s in proportions `split`, from p_start by factors
    of `growth`, warm-starting each equilibrium from the previous one, until the forward solve fails (no equilibrium
    beyond the limit load under force control) or P exceeds p_cap; then bisect the last interval `refine` times.
    Returns a list of states (P, stiffness measures, largest displacement, displacement of each pin's point)."""
    rod = arch.rod; s = np.atleast_1d(s).astype(float); split = np.atleast_1d(split).astype(float)
    _, ab0 = rod.grad_band(arch.x0); piv0 = rod.pivots(rod.factor(ab0))
    lam0 = float(np.linalg.eigvalsh(rod.band_to_dense(ab0))[0])
    st0 = stiffness_state(rod, arch.x0, s, 0 * split, None, frame=frame); sig0 = st0["sig_min"]
    e0, xi0 = C.locate(rod, s); pt0 = (1 - xi0)[:, None] * arch.x0[e0] + xi0[:, None] * arch.x0[e0 + 1]

    def state(P, x):
        st = stiffness_state(rod, x, s, P * split, None, piv0, lam0, sig0, frame)
        e, xi = C.locate(rod, s); pts = (1 - xi)[:, None] * x[e] + xi[:, None] * x[e + 1]
        st.update(P=float(P), max_disp=float(np.max(np.linalg.norm(x - arch.x0, axis=1))),
                  pin_disp=np.linalg.norm(pts - pt0, axis=1).tolist(), pin_drop=(pt0[:, 1] - pts[:, 1]).tolist())
        return st

    path = []; x = arch.x0.copy(); P_prev = 0.0; P = p_start
    while P <= p_cap:
        xn, ok, _ = solve.equilibrium(rod, x, s, P * split, None, p_start=P_prev * split, frame=frame, max_substeps=16)
        if not ok:
            break
        path.append(state(P, xn)); x, P_prev = xn, P; P *= growth
    lo, hi, x_lo = P_prev, P, x
    for _ in range(refine):                                          # narrow down the limit load
        mid = 0.5 * (lo + hi)
        xm, ok, _ = solve.equilibrium(rod, x_lo, s, mid * split, None, p_start=lo * split, frame=frame, max_substeps=16)
        if ok:
            path.append(state(mid, xm)); lo, x_lo = mid, xm
        else:
            hi = mid
    path.sort(key=lambda d: d["P"])
    return path, dict(limit_load=lo, first_failure=hi, reached_cap=P > p_cap)