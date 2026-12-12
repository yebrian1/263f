"""Real recordings: load a unified recording (combine_recording.py format, see the dataset README.md), calibrate the
model from the recording's own unloaded frames (dataset CALIBRATION.md), and turn tracked frames into observations.

Calibration, from the frames before the first stage move:
  1. registration (register="feet", default): each frame is translated so the midpoint of its two clamp-foot dots
     (0 and 34) matches the average; register="none" leaves frames as tracked (the shared-shift term of the noise model
     then absorbs camera shake; registering on two dots also injects their own tracking jitter into every dot);
  2. rest model: the averaged rest dots z_bar are fitted by the rod's contact-free equilibrium under its own weight
     (feet fixed at the measured foot dots; fitted: the two clamp angles and the 34 natural lengths between dots;
     Gauss-Newton with the implicitly differentiated Jacobian, as the original Module 1; reproduces it on both25 to
     0.0003 deg and 0.1 um);
  3. dot offsets: o_i = z_bar_i - q0_i split along / across the rest centreline (a_i, b_i), fixed in the material; every
     frame is corrected by rotating them into that frame's own local frame (z_i - a_i t_i(z) - b_i n_i(z));
  4. noise: per-coordinate variance plus one shared shift per axis (diagonal + rank 2), from the corrected unloaded
     frames, inflated by 1 + 1/M for the reference built from the same M frames.
The result is an Arch (same interface as the simulated one) plus the whitener W, so the estimator runs unchanged.
"""
import gzip, json
import numpy as np

from .rod import Rod
from . import solve
from .arch import Arch, DEFAULTS, stiffness


def load_json(path):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def local_frames(z):
    """Unit tangent and normal (tangent turned +90 deg) at every dot of a (n, 2) shape."""
    d = np.gradient(z, axis=0); t = d / np.linalg.norm(d, axis=1)[:, None]
    return t, np.column_stack([-t[:, 1], t[:, 0]])


class Recording:
    """The parts of a recording the estimator needs, as arrays (missing values are NaN)."""

    def __init__(self, path):
        rec = load_json(path); self.path = str(path); self.rec = rec
        self.name = (rec.get("summary") or {}).get("name") or rec["recording"]["name"]
        fr = rec["frames"]
        self.frame = np.asarray(fr["frame"]); self.t = np.asarray(fr["t_s"], float)
        self.dots = np.stack([np.asarray(fr["strip"]["x_mm"], float), np.asarray(fr["strip"]["y_mm"], float)], -1)
        self.probe_ids = [p["id"] for p in rec["probes"]]
        self.links = {p["id"]: p.get("load_cell") for p in rec["probes"]}
        self.probes = {pid: np.stack([np.asarray(fr["probes"][pid]["x_mm"], float), np.asarray(fr["probes"][pid]["y_mm"], float)], -1)
                       for pid in self.probe_ids}
        lc = rec["streams"]["load_cells"]; tc = np.asarray(lc["t_video_s"], float); self.cells = {}
        for k, v in lc.items():
            if k.startswith("cell_") and k.endswith("_N"):
                f = np.asarray(v, float); ok = np.isfinite(f) & np.isfinite(tc) & (np.abs(f) < 2.0)   # drop logger glitches
                self.cells[k[:-2]] = (tc[ok], f[ok])
        st = rec["streams"]["stage"]; ph = st.get("phase") or []; ts = np.asarray(st["t_video_s"], float)
        moving = [i for i, q in enumerate(ph) if q not in ("BASELINE", None)]
        self.t_move = float(ts[moving[0]]) if moving else None
        ok_rows = np.all(np.isfinite(self.dots.reshape(len(self.t), -1)), axis=1)
        self.ok = ok_rows
        before = (self.t < self.t_move - 0.2) if self.t_move is not None else (np.arange(len(self.t)) < 40)
        self.unloaded = np.flatnonzero(before & ok_rows)
        self.holds = rec.get("holds") or []

    def cell_force(self, cell, t):
        if cell not in self.cells:
            return np.full(np.shape(t), np.nan)
        tt, f = self.cells[cell]
        return np.interp(t, tt, f)

    def probe_force(self, pid, t):
        return self.cell_force(self.links.get(pid), t)


class Calibration:
    """The calibrated model of one recording: arch, offsets, registration reference, noise covariance and whitener."""

    def __init__(self, arch, ref_mid, a, b, register="feet"):
        self.arch, self.ref_mid, self.a, self.b, self.register = arch, ref_mid, a, b, register
        self.Sigma = self.W = None; self.info = {}

    def shift(self, dots):
        """Registration translation of one frame (35, 2): its feet midpoint minus the reference."""
        if self.register == "none":
            return np.zeros(2)
        return dots[[0, -1]].mean(0) - self.ref_mid

    def correct(self, dots):
        """Registered and offset-corrected dots (35, 2): estimates of the centreline at the dots."""
        z = dots - self.shift(dots)
        t, n = local_frames(z)
        return z - (self.a[:, None] * t + self.b[:, None] * n)

    def observe(self, dots):
        """Observation vector (66,) of one frame, in the order of Arch.observe(x).ravel()."""
        return self.correct(dots)[1:-1].ravel()


def _rest(feet, th, Ld, cfg, x_guess, attempts=((5.0, 200), (1.0, 1000), (0.2, 4000))):
    r, g = cfg["refine"], cfg["ghost"]
    lbar = np.r_[g, np.repeat(Ld / r, r), g]
    e = np.c_[np.cos(th), np.sin(th)]; fL, fR = feet
    x_cl = np.array([fL - g * e[0], fL, fR, fR - g * e[1]])
    EA, EI = stiffness(cfg)
    rod = Rod(lbar, EA, EI, x_cl, n_clamp=2, weight_per_mm=cfg["weight_per_mm"])
    x_start = rod.full(rod.free(x_guess))
    for max_step, max_iter in attempts:                     # the first solve from the dot polyline can be
        x0, ok, _ = solve.equilibrium(rod, x_start, max_step=max_step, max_iter=max_iter)   # marginal: smaller steps
        if ok:
            break
    return rod, x0, ok


def _build_rod(feet, th, Ld, cfg):
    """The naturally straight rod for clamp angles th (2) and marker-interval natural lengths Ld (34), feet fixed."""
    r, g = cfg["refine"], cfg["ghost"]
    lbar = np.r_[g, np.repeat(np.asarray(Ld, float) / r, r), g]
    e = np.c_[np.cos(th), np.sin(th)]; fL, fR = feet
    x_cl = np.array([fL - g * e[0], fL, fR, fR - g * e[1]])
    EA, EI = stiffness(cfg)
    return Rod(lbar, EA, EI, x_cl, n_clamp=2, weight_per_mm=cfg["weight_per_mm"])


def _rest_jacobian(feet, prm, cfg, x, rows, h=1e-6):
    """d(observed dot positions)/d(parameters) at the equilibrium x, by implicit differentiation of g_F(x; p) = 0:
    K_FF dx_F = -dg_F/dp, with dg_F/dp from central differences of the elastic gradient at FIXED positions (exact
    to O(h^2), no equilibrium solves) and one back-substitution with the factored stiffness per parameter."""
    rod = _build_rod(feet, prm[:2], prm[2:], cfg)
    _, ab = rod.grad_band(x); cb = rod.factor(ab)
    if cb is None:
        raise RuntimeError("rest fit: stiffness not positive definite")
    xf = rod.free(x); cols = []
    for j in range(len(prm)):
        g2 = []
        for sg in (1.0, -1.0):
            pj = prm.copy(); pj[j] += sg * h
            rj = _build_rod(feet, pj[:2], pj[2:], cfg)
            g2.append(rj.gradient(rj.full(xf)).ravel()[rod.f0:rod.f1])
        cols.append(-rod.solve(cb, (g2[0] - g2[1]) / (2 * h)))
    return np.array(cols).T[rows]


def fit_rest(zbar, cfg, max_iter=50, verbose=False, tol=1e-7, starts_deg=((0, 0),)):
    """Fit the contact-free equilibrium to the rest dots zbar (35, 2): the two clamp angles and the 34 natural lengths
    (feet fixed at the measured foot dots), as the original Module 1 does: Gauss-Newton with step halving from the
    clamp directions through the end markers and the chord lengths, with the exact (implicitly differentiated)
    Jacobian; converged when the fitted shape moves by less than tol [mm] in one iteration."""
    n, r = len(zbar), cfg["refine"]; N = (n - 1) * r + 3
    feet = (zbar[0].copy(), zbar[-1].copy())
    dot_nodes = 1 + r * np.arange(n); obs = dot_nodes[1:-1]
    rows = np.ravel(np.column_stack([2 * obs - 4, 2 * obs + 1 - 4]))     # free-dof rows of the observed dots (f0 = 4)
    th0 = np.array([np.arctan2(*(zbar[1] - zbar[0])[::-1]), np.arctan2(*(zbar[-2] - zbar[-1])[::-1])])
    Ld0 = np.linalg.norm(np.diff(zbar, axis=0), axis=1)
    x_guess = np.zeros((N, 2))
    for j_ in range(n - 1):
        for k in range(r):
            x_guess[1 + r * j_ + k] = zbar[j_] + (k / r) * (zbar[j_ + 1] - zbar[j_])
    x_guess[N - 2] = zbar[-1]
    tried = []; best = None
    for d0 in starts_deg:
        prm = np.r_[th0 + np.radians(d0), Ld0]
        e = np.c_[np.cos(prm[:2]), np.sin(prm[:2])]
        xg = x_guess.copy(); xg[0] = feet[0] - cfg["ghost"] * e[0]; xg[-1] = feet[1] - cfg["ghost"] * e[1]
        rod, x, ok = _rest(feet, prm[:2], prm[2:], cfg, xg)
        if not ok:
            tried.append(dict(start_offset_deg=list(d0), failed=True)); continue
        res = (x[obs] - zbar[1:-1]).ravel(); it = 0; converged = False
        for it in range(1, max_iter + 1):
            Jm = _rest_jacobian(feet, prm, cfg, x, rows)
            step = np.linalg.lstsq(Jm, -res, rcond=None)[0]
            a = 1.0
            while True:
                rod_n, x_n, ok_n = _rest(feet, prm[:2] + a * step[:2], prm[2:] + a * step[2:], cfg, x)
                if ok_n:
                    res_n = (x_n[obs] - zbar[1:-1]).ravel()
                    if res_n @ res_n <= res @ res or a < 1e-3:
                        break
                elif a < 1e-3:
                    break
                a *= 0.5
            if not ok_n:
                break
            change = float(np.abs(x_n - x).max())
            prm, rod, x, res = prm + a * step, rod_n, x_n, res_n
            if verbose:
                print(f"    rest fit iteration {it}: residual {1e3 * np.sqrt(np.mean(res ** 2)):.2f} um per coordinate, "
                      f"step {a:g}, shape change {1e3 * change:.3f} um", flush=True)
            if change < tol:
                converged = True
                break
        rms = float(1e3 * np.sqrt(np.mean(res ** 2)))
        tried.append(dict(start_offset_deg=list(d0), clamp_deg=np.degrees(prm[:2]).tolist(), residual_rms_um=rms,
                          iterations=it, converged=converged))
        if best is None or rms < best[0]:
            best = (rms, prm.copy(), rod, x, it, converged)
    if best is None:
        raise RuntimeError("rest fit: no start reached an equilibrium")
    rms, prm, rod, x0, it, converged = best
    arch = Arch(rod=rod, x0=x0, dot_nodes=dot_nodes, obs_nodes=obs, s_dot=rod.s[dot_nodes],
                cfg={**cfg, "clamp_deg": tuple(np.degrees(prm[:2])), "length": float(np.sum(prm[2:])),
                     "feet": (tuple(feet[0]), tuple(feet[1]))})
    return arch, dict(residual_rms_um=rms, clamp_deg=np.degrees(prm[:2]).tolist(), length_mm=float(np.sum(prm[2:])),
                      natural_lengths_mm=[float(prm[2:].min()), float(prm[2:].max())], iterations=it, converged=converged,
                      starts=tried)


def noise_model(R, axis):
    """Per-coordinate variance plus one shared shift per axis (CALIBRATION.md section 3). R: residuals (T, n)."""
    R = R - R.mean(0)
    v = np.maximum(R.var(0, ddof=1), 1e-10); n = R.shape[1]
    Sig = np.zeros((n, n)); shared = {}
    for ax in (0, 1):
        m = axis == ax
        s = R[:, m].mean(1)
        vs = max(s.var(ddof=1) - v[m].mean() / m.sum(), 0.0)
        shared[ax] = vs; Sig[np.ix_(m, m)] += vs
    D = np.maximum(v - np.where(axis == 0, shared[0], shared[1]), 0.05 * v)
    return Sig + np.diag(D), shared, v


WEIGHT_PER_MM = 0.0189 / 0.220 * 9.81e-3     # the strip's own weight [N/mm]: 18.9 g over 220 mm (as the original pipeline)


def calibrate(recd, cfg=None, M=None, verbose=False, register="feet"):
    """Calibrate one recording from its unloaded frames (all of them, or the first M). The model includes the strip's
    own weight (WEIGHT_PER_MM, about 145 mN over the span, as large as the probe forces) unless cfg overrides it."""
    cfg = {**DEFAULTS, "weight_per_mm": WEIGHT_PER_MM, **(cfg or {})}
    U = recd.unloaded if M is None else recd.unloaded[:M]
    if len(U) < 5:
        raise RuntimeError(f"{recd.name}: only {len(U)} unloaded frames; cannot calibrate")
    D = recd.dots[U]
    mids = D[:, [0, -1]].mean(1); ref_mid = mids.mean(0)
    shifts = (mids - ref_mid) if register == "feet" else np.zeros_like(mids)
    zbar = (D - shifts[:, None, :]).mean(0)
    arch, fit = fit_rest(zbar, cfg, verbose=verbose)
    q0 = arch.x0[arch.dot_nodes]; t0, n0 = local_frames(q0); o = zbar - q0
    cal = Calibration(arch, ref_mid, (o * t0).sum(1), (o * n0).sum(1), register)
    Y = np.array([cal.observe(d) for d in D])
    axis = np.tile([0, 1], arch.n_obs)
    Sig, shared, v = noise_model(Y - Y.mean(0), axis)
    Sig = Sig * (1.0 + 1.0 / len(U))
    L = np.linalg.cholesky(Sig); cal.Sigma = Sig; cal.W = np.linalg.inv(L)
    rest_res = cal.observe(zbar) - arch.observe(arch.x0).ravel()
    cal.info = dict(unloaded_frames=int(len(U)), register=register, rest_fit=fit,
                    rest_fit_residual_um=float(1e3 * np.sqrt(np.mean((zbar[1:-1] - q0[1:-1]) ** 2))),
                    dot_offset_across_rms_um=float(1e3 * np.sqrt(np.mean(cal.b ** 2))),
                    dot_offset_along_rms_um=float(1e3 * np.sqrt(np.mean(cal.a ** 2))),
                    corrected_rest_residual_um=float(1e3 * np.sqrt(np.mean(rest_res ** 2))),
                    noise_per_coordinate_um_median=float(1e3 * np.median(np.sqrt(v))),
                    shared_shift_um=[float(1e3 * np.sqrt(shared[0])), float(1e3 * np.sqrt(shared[1]))])
    return cal