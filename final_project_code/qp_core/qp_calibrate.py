"""Single-curve empirical-null calibration u(D) for Full-Space Cone-SQP.

Unlike KinGN (which needs 3 curves: tau_birth, tau_split_1, tau_split_2), Cone-SQP has NO discrete split moves,
so at most ONE scalar curve u(D) is needed (and u_cone alone already gives an exact 1% unloaded guarantee).

How u(D) is calibrated from count-only recordings (zero force labels):
  On each calibration frame with known probe position(s) (or unloaded frame):
    - Solve Cone-SQP at the noise floor (or measure the KKT dual score outside the true contact region / on unloaded frames):
      specifically, given a known-count fit shape x_ref (or the Cone-SQP shape masked to the true probe neighborhoods),
      the residual r = W (y - h(x_ref)) gives exact normalized KKT dual scores
          g_i = max_{sigma=+-} (a_{i,sigma}^T r / s_i)
      at every non-contact aperture node i.
    - Taking the (1 - alpha) quantile of max_i g_i per equal-count bin in D = ||W(y - h(x0))||^2 / (2 n_obs),
      enforcing monotonicity, interpolating in log D, and flooring at u_cone gives u(D) with LOO validation.
"""
import json
import os
import numpy as np


def deformation(arch, W, y):
    """Count-independent whitened deformation magnitude D = ||W(y - h(x0))||^2 / (2 n_obs)."""
    r = W @ (np.asarray(y, float).ravel() - arch.observe(arch.x0).ravel())
    return float(r @ r) / len(r)


def fit_u_curve(D, U, alpha=0.01, bins=10):
    """Fit monotone quantile curve u(D) from paired (D, false_u_max) samples."""
    D = np.asarray(D, float)
    U = np.asarray(U, float)
    order = np.argsort(D)
    D, U = D[order], U[order]
    edges = np.unique(np.quantile(D, np.linspace(0.0, 1.0, bins + 1)))
    Dc, uc = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (D >= lo) & (D <= hi)
        if m.sum() >= 20:
            Dc.append(float(np.exp(np.mean(np.log(np.maximum(D[m], 1e-30))))))
            uc.append(float(np.quantile(U[m], 1.0 - alpha)))
    if not Dc:
        Dc = [float(np.exp(np.mean(np.log(np.maximum(D, 1e-30)))))]
        uc = [float(np.quantile(U, 1.0 - alpha))]
    return np.array(Dc), np.maximum.accumulate(np.array(uc))


def make_u_fn(D_bins, u_vals, u_floor=0.0):
    """Interpolate u(D) in log D, flat outside range, floored at u_floor."""
    lD = np.log(np.maximum(np.asarray(D_bins, float), 1e-30))
    uv = np.asarray(u_vals, float)
    return lambda D_, lD=lD, uv=uv, uf=float(u_floor): max(uf, float(np.interp(np.log(max(float(D_), 1e-30)), lD, uv)))


def load_recorded_folders(folders):
    """Load recorded per-recording (D, u_false, u_cone) arrays from qp_run_real --record outputs."""
    data = {}
    for folder in (folders if isinstance(folders, (list, tuple)) else [folders]):
        if not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            f = os.path.join(folder, name, "estimates.json")
            if not os.path.exists(f):
                continue
            d = json.load(open(f, encoding="utf-8"))
            D, U = [], []
            for fr in d.get("frames", []):
                if fr.get("D") is None or fr.get("u_false") is None:
                    continue
                D.append(float(fr["D"]))
                U.append(float(fr["u_false"]))
            if D:
                data[name] = dict(D=np.array(D), U=np.array(U), u_cone=float(d["settings"]["u_cone"]))
    return data


def loo_u_fn(data, exclude=(), alpha=0.01, bins=10, scale=1.0):
    """Build leave-one-out u(D) callable from all recordings in data except `exclude`."""
    keep = [k for k in data if k not in set(exclude)]
    if not keep:
        return None
    D = np.concatenate([data[k]["D"] for k in keep])
    U = np.concatenate([data[k]["U"] for k in keep])
    Dc, uc = fit_u_curve(D, U, alpha=alpha, bins=bins)
    fn = make_u_fn(Dc, uc * scale, u_floor=0.0)
    return fn


def false_dual_score_outside(cache, x_ref, y, probe_xs_live, margin_mm=12.0):
    """Compute max normalized KKT dual score at non-contact aperture nodes outside all live probes.

    Used during calibration recording (zero force labels: only knows whether a probe is touching and where).
    On unloaded frames (no live probes), returns max dual score over the entire aperture.
    """
    arch, W = cache.arch, cache.W
    rod = arch.rod
    i0, i1 = rod.f0 // 2, rod.f1 // 2
    r = W @ (np.asarray(y, float).ravel() - arch.observe(x_ref).ravel())
    # Bent-state or rest-state normalized score: use rest-state A_i (exact match to QP's lambda_i = u * s_i)
    gp = (cache.Ap_ap @ r) / np.maximum(cache.sens_ap, 1e-30)
    gm = (cache.Am_ap @ r) / np.maximum(cache.sens_ap, 1e-30)
    sc = np.maximum(np.maximum(gp, gm), 0.0)
    if len(probe_xs_live):
        xn_ap = x_ref[i0:i1][cache.ap_mask, 0]
        d = np.min(np.abs(xn_ap[:, None] - np.asarray(probe_xs_live, float)[None, :]), axis=1)
        far = d > margin_mm
        if not far.any():
            return 0.0
        return float(np.max(sc[far]))
    return float(np.max(sc))
