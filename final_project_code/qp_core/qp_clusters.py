"""Dual evaluation & clustering for Cone-SQP nodal force fields.

Supports BOTH:
  1. Continuous / dense patch metrics (force_ratio, spurious_frac, peak_err_mm, cop_err_mm),
     evaluated strictly over aperture nodes with physical-length peak smoothing.
  2. Connected-island clustering (extract_contacts) so Cone-SQP outputs can be scored with KinGN's exact
     run_real.evaluate() and run_kin_track.plate_eval() metrics (holds count correct, |dx|, force ratio)
     AND visualized with make_viewer.py.
"""
import numpy as np


def extract_contacts(arch, x, f_nodes, pn=None, pt=None, f_min_node=5e-4, f_min_cluster=5e-3,
                     merge_gap_mm=8.0):
    """Group nonzero aperture nodal forces into connected contact islands.

    Adjacent active nodes separated by <= merge_gap_mm along material arc length s are merged into one
    contact island, returning:
      - contacts: list of (s_centroid, p_normal_sum) compatible with run_real.evaluate()
      - r: list of tangential/normal ratios (p_t / p_n) per island
      - clusters: detailed dicts with s_center, x_center, width_mm, F_vec (lab), F_vert_down, p_n, p_t, n_nodes
    """
    rod = arch.rod
    i0, i1 = rod.f0 // 2, rod.f1 // 2
    sn = rod.s[i0:i1]
    vor = np.zeros(rod.N)
    vor[:-1] += 0.5 * rod.lbar
    vor[1:] += 0.5 * rod.lbar
    lstar = vor[i0:i1]
    xn = x[i0:i1]
    f_nodes = np.asarray(f_nodes, float).reshape(-1, 2)
    fmag = np.hypot(f_nodes[:, 0], f_nodes[:, 1])
    idx = np.flatnonzero(fmag > f_min_node * lstar)
    if len(idx) == 0:
        return [], [], []

    # Group indices separated by <= merge_gap_mm in material arc length (and same normal sign if bilateral)
    groups = [[idx[0]]]
    for k in idx[1:]:
        prev_k = groups[-1][-1]
        same_side = True if pn is None else ((pn[k] >= 0.0) == (pn[prev_k] >= 0.0))
        if same_side and (sn[k] - sn[prev_k] <= merge_gap_mm):
            groups[-1].append(k)
        else:
            groups.append([k])

    contacts, ratios, clusters = [], [], []
    for g in groups:
        g = np.asarray(g, int)
        fv = f_nodes[g].sum(axis=0)
        f_tot = float(np.hypot(fv[0], fv[1]))
        if f_tot < f_min_cluster:
            continue
        w = fmag[g]
        wsum = max(float(w.sum()), 1e-30)
        s_c = float(np.dot(w, sn[g]) / wsum)
        x_c = (w[:, None] * xn[g]).sum(axis=0) / wsum
        width = float(sn[g[-1]] - sn[g[0]])
        # Normal / tangential resultant in the local frame at the island centroid
        if pn is not None and pt is not None:
            pn_c = float(np.sum(pn[g]))
            pt_c = float(np.sum(pt[g]))
        else:
            pn_c, pt_c = f_tot, 0.0
        r_c = pt_c / max(pn_c, 1e-12)
        contacts.append((s_c, max(pn_c, 0.0)))
        ratios.append(float(r_c))
        clusters.append(dict(
            s_center=s_c, xy_center=x_c.tolist(), width_mm=width,
            F_vec=fv.tolist(), F_vert_down=float(-fv[1]),
            pn=pn_c, pt=pt_c, r=float(r_c), n_nodes=int(len(g)),
        ))
    return contacts, ratios, clusters


def score_field(arch, x, f_nodes, xs_true, F_true, hw_true, spurious_mm=10.0, peak_smooth_mm=5.0):
    """Score a continuous nodal force field over aperture nodes against truth (points or patches)."""
    rod = arch.rod
    i0, i1 = rod.f0 // 2, rod.f1 // 2
    sn = rod.s[i0:i1]
    ap = (sn >= arch.s_dot[1] - 1e-9) & (sn <= arch.s_dot[-2] + 1e-9)
    xn = x[i0:i1][ap, 0]
    sn_ap = sn[ap]
    fn = np.asarray(f_nodes, float).reshape(-1, 2)[ap]
    fy_down = -fn[:, 1]
    fabs = np.hypot(fn[:, 0], fn[:, 1])

    xs_true = np.atleast_1d(np.asarray(xs_true, float))
    F_true = np.atleast_1d(np.asarray(F_true, float))
    hw_true = np.atleast_1d(np.asarray(hw_true, float))
    live = F_true > 0.005
    F_sum = float(F_true[live].sum()) if live.any() else 0.0

    out = dict(
        force_ratio=float(fy_down.sum() / F_sum) if F_sum > 0.005 else np.nan,
        total_vert_N=float(fy_down.sum()),
        n_active_nodes=int((fabs > 5e-4).sum()),
    )
    if not live.any():
        out.update(peak_err_mm=np.nan, cop_err_mm=np.nan, spurious_frac=float(fabs.sum() > 5e-3), n_peaks=0)
        return out

    d = np.min(np.abs(xn[:, None] - xs_true[live][None, :]) - hw_true[live][None, :], axis=1)
    out["spurious_frac"] = float(fabs[d > spurious_mm].sum() / max(float(fabs.sum()), 1e-12))
    w = np.clip(fy_down, 0.0, None)
    if w.sum() > 1e-9:
        cop_est = float(np.dot(xn, w) / w.sum())
        cop_true = float(np.dot(xs_true[live], F_true[live]) / F_sum)
        out["cop_err_mm"] = abs(cop_est - cop_true)
    else:
        out["cop_err_mm"] = np.nan

    # Physical-width smoothing for peak detection (independent of mesh spacing)
    ds = float(np.median(np.diff(sn_ap))) if len(sn_ap) > 1 else 1.0
    win = max(3, int(round(peak_smooth_mm / max(ds, 1e-6))) | 1)
    ws = np.convolve(w, np.ones(win) / win, mode="same")
    pk = [i for i in range(1, len(ws) - 1) if ws[i] >= ws[i - 1] and ws[i] > ws[i + 1] and ws[i] > 0.15 * ws.max()] if ws.max() > 1e-9 else []
    errs = [float(max(0.0, np.min(np.abs(xs_true[live] - xn[i]) - hw_true[live]))) for i in pk]
    out["peak_err_mm"] = float(np.median(errs)) if errs else np.nan
    out["n_peaks"] = int(len(pk))
    return out
