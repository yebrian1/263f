"""Sequential warm-started video-rate tracker for Full-Space Cone-SQP."""
import time
import numpy as np

from . import qp_solver as QS
from . import qp_clusters as QC
from . import qp_calibrate as QCAL


def track_frame(cache, y, prev=None, u_fn=None, u_fixed=None, lam_l1=None, debias=True,
                rho_tilde=None, max_sqp_warm=3, max_sqp_cold=6, admm_warm=80, admm_cold=200,
                f_min_node=5e-4, f_min_cluster=5e-3, merge_gap_mm=8.0, dilate_support=0,
                beta_l2=0.0, beta_h1=0.0):
    """Track one frame with Full-Space Cone-SQP.

    Warm-starts x, z, and dual u from `prev` when available (and falls back to cold observed_shape if
    the previous frame was unloaded or diverged).
    """
    t0 = time.perf_counter()
    arch, W = cache.arch, cache.W
    y = np.asarray(y, float).ravel()
    D = QCAL.deformation(arch, W, y)
    if u_fixed is not None:
        u_val = float(u_fixed)
    elif u_fn is not None:
        u_val = max(cache.u_cone, float(u_fn(D)))
    else:
        u_val = cache.u_cone
    lam_eff = (0.05 * u_val * cache.sens_med) if lam_l1 is None else float(lam_l1)

    c2 = cache.compliance_med ** 2
    gl2_t = float(beta_l2) * c2 * 1e-3
    gh1_t = float(beta_h1) * c2 * 1e-2

    warm = prev is not None and (not prev.get("unloaded_fast", False)) and np.isfinite(prev.get("J", np.inf))
    if warm:
        mode = "warm"
        u_w = prev.get("u_state")
        r_prev = prev.get("rho_state")
        r_now = QS._auto_rho_tilde(cache, lam_eff, gl2_t, gh1_t) if rho_tilde is None else float(rho_tilde)
        if u_w is not None and r_prev is not None and r_prev > 0:
            u_w = u_w * (r_prev / r_now)
        res = QS.solve_qp(
            cache, y, x_init=prev["x"], u_val=u_val, lam_l1=lam_eff, debias=debias, rho_tilde=rho_tilde,
            max_sqp=max_sqp_warm, admm_iter=admm_warm,
            z_warm=prev.get("z_state"), u_warm=u_w,
            f_support_min=f_min_node, dilate_support=dilate_support,
            beta_l2=beta_l2, beta_h1=beta_h1,
        )
    else:
        mode = "cold" if prev is None else "warm"
        res = QS.solve_qp(
            cache, y, x_init=None, u_val=u_val, lam_l1=lam_eff, debias=debias, rho_tilde=rho_tilde,
            max_sqp=max_sqp_cold, admm_iter=admm_cold,
            f_support_min=f_min_node, dilate_support=dilate_support,
            beta_l2=beta_l2, beta_h1=beta_h1,
        )

    contacts, ratios, clusters = QC.extract_contacts(
        arch, res["x"], res["f"], pn=res["pn"], pt=res["pt"],
        f_min_node=f_min_node, f_min_cluster=f_min_cluster, merge_gap_mm=merge_gap_mm,
    )
    res["contacts"] = contacts
    res["r"] = ratios
    res["clusters"] = clusters
    res["D"] = D
    res["mode"] = mode
    res["seconds"] = time.perf_counter() - t0
    return res
