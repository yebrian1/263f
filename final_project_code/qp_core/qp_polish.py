"""Optional KinGN L0 sparse-pin polish add-on for Full-Space Cone-SQP.

Architecture:
  - Main general method: Full-Space Cone-SQP handles 0..m sparse contacts, 1->2 plate edges, AND dense patches
    with zero discrete search and O(n_sim) / O(m^0) scaling.
  - Optional L0 polish (polish_sparse): when Cone-SQP identifies narrow point-like contact clusters
    (all widths <= patch_width_mm), warm-starts KinGN's exact constrained Gauss-Newton (K.fit) from Cone-SQP's
    shape x (already on the physical post-fold branch!) and prunes any spurious low-evidence flank contact via
    KinGN's zero-solve Wald test + exact misfit-increase check (using the same single sqrt(D) noise/mismatch scale).
    Wide continuous patches bypass point-pin collapse automatically.
"""
import time
import numpy as np

from mc import kin as K, kintrack as KT
from . import qp_clusters as QC


def consolidate_clusters(clusters, merge_mm=14.0, abs_min=5e-3):
    """Merge sub-resolution adjacent clusters (within merge_mm) into single candidate centroids."""
    cl = [dict(c) for c in clusters if np.hypot(c["F_vec"][0], c["F_vec"][1]) >= abs_min]
    if not cl:
        return []
    cl.sort(key=lambda c: c["s_center"])
    while len(cl) > 1:
        dists = [cl[i + 1]["s_center"] - cl[i]["s_center"] for i in range(len(cl) - 1)]
        k = int(np.argmin(dists))
        if dists[k] > merge_mm:
            break
        a, b = cl[k], cl[k + 1]
        fa = float(np.hypot(a["F_vec"][0], a["F_vec"][1]))
        fb = float(np.hypot(b["F_vec"][0], b["F_vec"][1]))
        w = max(fa + fb, 1e-30)
        s_lo = min(a["s_center"] - 0.5 * a.get("width_mm", 0.0), b["s_center"] - 0.5 * b.get("width_mm", 0.0))
        s_hi = max(a["s_center"] + 0.5 * a.get("width_mm", 0.0), b["s_center"] + 0.5 * b.get("width_mm", 0.0))
        cl = cl[:k] + [dict(
            s_center=(fa * a["s_center"] + fb * b["s_center"]) / w,
            xy_center=[(fa * a["xy_center"][0] + fb * b["xy_center"][0]) / w,
                       (fa * a["xy_center"][1] + fb * b["xy_center"][1]) / w],
            width_mm=float(s_hi - s_lo),
            F_vec=[a["F_vec"][0] + b["F_vec"][0], a["F_vec"][1] + b["F_vec"][1]],
            F_vert_down=float(a["F_vert_down"] + b["F_vert_down"]),
            pn=float(a.get("pn", 0.0) + b.get("pn", 0.0)),
            pt=float(a.get("pt", 0.0) + b.get("pt", 0.0)),
            n_nodes=int(a.get("n_nodes", 1) + b.get("n_nodes", 1)),
        )] + cl[k + 2:]
    return cl


def polish_sparse(cache, y, qp_out, merge_mm=14.0, patch_width_mm=16.0, c_drop=0.25,
                  rel_drop_floor=0.08, max_iter=15):
    """Optional KinGN L0 pin polish + Wald pruning on top of Cone-SQP output.

    Returns a dict with polished `x`, `contacts`, `r`, `clusters`, `J`, `polished` (bool), `polish_ms`.
    If Cone-SQP returned 0 contacts or a wide continuous patch (> patch_width_mm), returns qp_out unchanged.
    """
    t0 = time.perf_counter()
    arch, W, mu = cache.arch, cache.W, cache.mu
    y = np.asarray(y, float).ravel()
    raw_cl = qp_out.get("clusters", [])
    if not raw_cl:
        return dict(qp_out, polished=False, polish_ms=0.0)

    # Gate: do not collapse a genuine broad continuous patch into discrete point pins
    if any(c.get("width_mm", 0.0) > patch_width_mm for c in raw_cl):
        return dict(qp_out, polished=False, polish_ms=1e3 * (time.perf_counter() - t0))

    cl = consolidate_clusters(raw_cl, merge_mm=merge_mm, abs_min=5e-3)
    if not cl:
        return dict(qp_out, polished=False, polish_ms=1e3 * (time.perf_counter() - t0))

    # Drop obvious tiny negative-vertical or < rel_drop_floor flank dust before pin refit
    tot_f = sum(float(np.hypot(c["F_vec"][0], c["F_vec"][1])) for c in cl)
    cl_keep = [c for c in cl if np.hypot(c["F_vec"][0], c["F_vec"][1]) >= rel_drop_floor * tot_f]
    if cl_keep:
        cl = cl_keep

    s_seed = np.array([c["s_center"] for c in cl], float)
    lam_seed = np.array([c["F_vec"] for c in cl], float)
    s_rng = (float(arch.s_dot[1]), float(arch.s_dot[-2]))
    s_seed = np.clip(s_seed, s_rng[0] + 1e-4, s_rng[1] - 1e-4)

    fit = K.fit(arch, W, y, s_seed, K.observed_at(arch, y, s_seed),
                x0=qp_out["x"], lam0=lam_seed, mu=mu, max_iter=max_iter, s_range=s_rng)
    if not fit.get("ok") or not np.isfinite(fit.get("J", np.inf)):
        return dict(qp_out, polished=False, polish_ms=1e3 * (time.perf_counter() - t0))

    # Zero-training-data Wald death pruning for any remaining spurious shoulder contact
    D = float(qp_out.get("D", 0.0))
    tau_drop = max(cache.u_cone ** 2, (c_drop * np.sqrt(max(D, 0.0))) ** 2)
    while len(fit["s"]) > 1:
        w = KT.wald(arch, W, fit)
        k = int(np.argmin(w))
        # Check either weak Wald statistic OR very small force fraction (< 8% of total)
        f_mags = np.hypot(fit["lam"][:, 0], fit["lam"][:, 1])
        weak_force = f_mags[k] < rel_drop_floor * float(f_mags.sum())
        if w[k] >= 2.0 * tau_drop and fit["pn"][k] > 0.0 and not weak_force:
            break
        keep = np.arange(len(fit["s"])) != k
        cand = K.fit(arch, W, y, fit["s"][keep], K.observed_at(arch, y, fit["s"][keep]),
                     x0=fit["x"], lam0=fit["lam"][keep], mu=mu, max_iter=max_iter, s_range=s_rng)
        if cand.get("ok") and np.isfinite(cand.get("J", np.inf)) and (cand["J"] - fit["J"] < tau_drop):
            fit = cand
        else:
            break

    # Build exact polished contacts, ratios, clusters, and nodal force array
    s_fin, pn_fin, pt_fin, lam_fin = fit["s"], fit["pn"], fit["pt"], fit["lam"]
    r_fin = (pt_fin / np.maximum(pn_fin, 1e-12)).tolist()
    contacts = list(zip(s_fin.tolist(), pn_fin.tolist()))
    pts = K.interp(arch.rod, fit["x"], s_fin)
    clusters = [
        dict(s_center=float(s_fin[k]), xy_center=pts[k].tolist(), width_mm=0.0,
             F_vec=lam_fin[k].tolist(), F_vert_down=float(-lam_fin[k, 1]),
             pn=float(pn_fin[k]), pt=float(pt_fin[k]), r=float(r_fin[k]), n_nodes=1)
        for k in range(len(s_fin))
    ]
    rod = arch.rod
    f_nodes = rod.gradient(fit["x"]).ravel()[rod.f0:rod.f1].reshape(-1, 2)
    out = dict(qp_out)
    out.update(
        x=fit["x"], f=f_nodes, J=float(fit["J"]),
        contacts=contacts, r=r_fin, clusters=clusters,
        polished=True, polish_ms=1e3 * (time.perf_counter() - t0),
    )
    return out
