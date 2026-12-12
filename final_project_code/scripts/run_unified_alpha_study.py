"""Unified 3-Paradigm Study (Linearized alpha=1 vs. Nonlinear Smooth alpha=0 vs. Ours Sparse alpha=1)
under IDENTICAL DER mechanics, noise whitening W, friction cone mu=1.2, exact Rest Gate, and O(N) banded solver.

Evaluates ALL 25 real recordings (487 holds + pre-contact unloaded frames + 32 post-split plate holds),
and reports BOTH:
  - Full 25-recording (487-hold) 3-row table + per-group breakdown (Single / Dual / Plate)
  - Representative 4-recording (80-hold: center, right20, both25, 30mm_t1) 3-row table + per-recording breakdown

Writes strictly to a brand-new folder:
  qp_testing/results/real/unified_alpha_study/
Zero existing result folders or core solver files are modified.
"""
import json
import os
import sys
import time
import traceback

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
QP_ROOT = os.path.abspath(os.path.join(HERE, ".."))
REPO_ROOT = os.path.abspath(os.path.join(QP_ROOT, ".."))
MC_ROOT = os.path.join(REPO_ROOT, "multi-contact_testing")
sys.path.insert(0, QP_ROOT)
sys.path.insert(0, MC_ROOT)
sys.path.insert(0, os.path.join(MC_ROOT, "scripts"))

from mc import real as RL, kin as K
from run_real import DEFAULT_DATA, find, evaluate, CONTACT_N
from run_kin_track import plate_truth, plate_eval
from qp_core import qp_solver as QS, qp_clusters as QC, qp_calibrate as QCAL, qp_track as QT
import b4_linear_ifem as B4

DEFAULT_PLATE_DATA = os.path.join(MC_ROOT, "results", "plate_data")
OUT_DIR = os.path.join(QP_ROOT, "results", "real", "unified_alpha_study")
SUBSET4 = {"center", "right20", "both25", "30mm_t1"}


def solve_nl_smooth_l2_closedform(cache, y, u_val, beta_l2=0.5, x_init=None, z_warm=None, u_warm=None,
                                  max_sqp=2, admm_iter=40, tol_dx=2e-3, tol_eq=1e-3):
    """Exact Nonlinear DER + Rotating Friction Cones + Rest Gate + Pure L2 smooth prior (alpha=0).

    Uses the EXACT 1-step closed-form L2-cone prox (zero inner FISTA loop!):
        min_{z_i in C_mu^+} (rho_tilde/2)||z_i - b_i||^2 + (g_l2_tilde/(2 lstar_i))||z_i||^2
        => z_i^* = Pi_{C_mu^+}( s_i * b_i ),   s_i = rho_tilde / (rho_tilde + g_l2_tilde / lstar_i).
    Runs in the exact same O(N) banded KKT + ADMM + exact-l2 merit loop as Cone-SQP!
    """
    t0 = time.perf_counter()
    arch, W, mu = cache.arch, cache.W, cache.mu
    rod = arch.rod
    sl = slice(rod.f0, rod.f1)
    nf = rod.nf
    y = np.asarray(y, float).ravel()

    # Exact same Rest Gate as Cone-SQP and Lin-Cone
    if u_val > 0.0 and cache.max_unloaded_kkt_score(y) <= u_val:
        r0 = W @ (y - arch.observe(arch.x0).ravel())
        nf2 = cache.n_free
        return dict(
            x=arch.x0.copy(), f=np.zeros((nf2, 2)), f_raw=np.zeros((nf2, 2)),
            pn=np.zeros(nf2), pt=np.zeros(nf2), active=np.zeros(nf2, bool),
            J=float(r0 @ r0), eq_res=0.0, sqp_iters=0, admm_iters=0,
            unloaded_fast=True, z_state=np.zeros(nf), u_state=np.zeros(nf),
            seconds=time.perf_counter() - t0,
        )

    c2 = cache.compliance_med ** 2
    g_l2_tilde = float(beta_l2) * c2 * 1e-3
    g_l2_eff = g_l2_tilde * cache.scale_W
    rho_t = QS._auto_rho_tilde(cache, 0.0, g_l2_tilde, 0.0)
    rho_eff = rho_t * cache.scale_W
    mask = cache.ap_mask
    idx = np.flatnonzero(mask)
    inv_ls = 1.0 / np.maximum(cache.lstar[idx], 1e-12)
    shrink = rho_t / (rho_t + g_l2_tilde * inv_ls)  # exact closed-form L2 shrinkage per node

    x = arch.x0.copy() if x_init is None else np.asarray(x_init, float).copy()
    g0 = rod.gradient(x).ravel()[sl]
    n0, t0_ = K.frames(rod, x, cache.sn)
    if z_warm is None:
        z2 = np.zeros((cache.n_free, 2))
        z2[idx] = QS.proj_cone_2d(g0.reshape(-1, 2)[idx], n0[idx], t0_[idx], mu)
        z = z2.ravel()
    else:
        z = z_warm.copy()
    u_dual = np.zeros(nf) if u_warm is None else u_warm.copy()

    tot_admm = 0
    sqp_it = 0
    inv_rho_t = 1.0 / rho_t
    rhs_kkt = np.empty(2 * nf, dtype=float)

    for sqp_it in range(1, max_sqp + 1):
        g_full, ab = rod.grad_band(x)
        f0 = g_full.ravel()[sl]
        r = y - arch.observe(x).ravel()
        n, t = K.frames(rod, x, cache.sn)
        na, ta = n[idx], t[idx]

        fac = cache.obs_op.factor_kkt(ab, cache.scale_W, rho_t, eps_dx=1e-9)
        rhs_data = np.zeros(nf)
        rhs_data[cache.obs_op.oc] = (cache.obs_op.WtW @ r) / cache.scale_W
        rhs_scale = max(float(np.max(np.abs(rhs_data))), 1e-12)
        rhs_kkt[0::2] = rhs_data

        dx = np.zeros(nf)
        it = 0
        for it in range(1, admm_iter + 1):
            rhs_kkt[1::2] = z - f0 - u_dual
            q = cache.obs_op.solve_kkt(fac, rhs_kkt)
            dx = q[0::2]
            w = z - u_dual + inv_rho_t * q[1::2]
            w_hat = 1.6 * w - 0.6 * z
            b_a = (w_hat + u_dual).reshape(-1, 2)[idx]
            z_a = QS.proj_cone_2d(b_a * shrink[:, None], na, ta, mu)
            z_new2 = np.zeros((cache.n_free, 2))
            z_new2[idx] = z_a
            z_new = z_new2.ravel()
            u_dual = u_dual + (w_hat - z_new)
            if (it % 10 == 0 or it == admm_iter) and it >= 10:
                r_p = float(np.max(np.abs(w - z_new)))
                r_d = float(rho_t * np.max(np.abs(QS.banded_sym_matvec(ab, z_new - z))))
                p_lim = 2e-4 + 5e-3 * max(float(np.max(np.abs(w))), float(np.max(np.abs(z_new))), 1e-3)
                d_lim = 2e-4 + 5e-3 * max(rhs_scale, float(rho_t * np.max(np.abs(QS.banded_sym_matvec(ab, u_dual)))))
                z = z_new
                if r_p <= p_lim and r_d <= d_lim:
                    break
            else:
                z = z_new
        tot_admm += it

        sig_l2 = 1.2 * rho_eff * float(np.linalg.norm(u_dual))
        m0_q, _, _, f0_n = QS._merit(
            arch, W, y, x, mask, 0.0, mu, rho_eff,
            bilateral=False, g_l2=g_l2_eff, g_h1=0.0, lstar=cache.lstar, h_edge=cache.h_edge)
        m0 = m0_q + sig_l2 * f0_n
        step_norm = float(np.max(np.abs(dx)))
        acc = False
        for al in (1.0, 0.5, 0.25, 0.125):
            xt = x.copy()
            xt.ravel()[sl] += al * dx
            mt_q, _, _, ft_n = QS._merit(
                arch, W, y, xt, mask, 0.0, mu, rho_eff,
                bilateral=False, g_l2=g_l2_eff, g_h1=0.0, lstar=cache.lstar, h_edge=cache.h_edge)
            mt = mt_q + sig_l2 * ft_n
            if np.isfinite(mt) and (mt <= m0 + 1e-5 * abs(m0) or al == 0.125):
                x = xt
                acc = True
                break
        if not acc:
            break
        g_cur = rod.gradient(x).ravel()[sl]
        if step_norm < tol_dx and float(np.linalg.norm(g_cur - z)) < tol_eq:
            break

    z2 = z.reshape(-1, 2)
    n, t = K.frames(rod, x, cache.sn)
    f_raw = rod.gradient(x).ravel()[sl].reshape(-1, 2)
    pn = np.einsum("ij,ij->i", z2, n)
    pt = np.einsum("ij,ij->i", z2, t)
    r_fin = W @ (y - arch.observe(x).ravel())
    return dict(
        x=x, f=z2, f_raw=f_raw, pn=pn, pt=pt,
        active=mask & (np.hypot(z2[:, 0], z2[:, 1]) > 5e-4 * cache.lstar),
        J=float(r_fin @ r_fin), eq_res=float(np.linalg.norm(f_raw - z2)),
        sqp_iters=sqp_it, admm_iters=tot_admm, unloaded_fast=False,
        z_state=z, u_state=u_dual, seconds=time.perf_counter() - t0,
    )


def score_plate_split(arch, ap_mask, x, f2, pn, pt, plate_x, half_w, F_true_N):
    """Exact same post-split check as hemostasis_plate_diagnostic.py."""
    rod = arch.rod
    i0, i1 = rod.f0 // 2, rod.f1 // 2
    xn = x[i0:i1, 0]
    dx = xn - plate_x
    ap = ap_mask
    pn_ap, pt_ap, dx_ap = pn[ap], pt[ap], dx[ap]
    fabs = np.hypot(pn_ap, pt_ap)
    f_sum = float(fabs.sum())
    f_vert_N = float(-f2[ap, 1].sum())
    f_ratio = f_vert_N / max(F_true_N, 1e-6) if F_true_N > 1e-4 else np.nan
    pull_frac = float(fabs[pn_ap < -1e-4].sum() / max(f_sum, 1e-12))
    pos_pn = np.maximum(pn_ap, 0.0)
    pos_sum = float(pos_pn.sum())
    in_center = np.abs(dx_ap) <= 7.5
    in_left = (dx_ap >= -(half_w + 3.0)) & (dx_ap < -7.5)
    in_right = (dx_ap > 7.5) & (dx_ap <= (half_w + 3.0))
    out_plate = np.abs(dx_ap) > (half_w + 3.0)
    center_frac = float(pos_pn[in_center].sum() / max(pos_sum, 1e-12))
    center_mN = float(pos_pn[in_center].sum() * 1e3)
    left_frac = float(pos_pn[in_left].sum() / max(pos_sum, 1e-12))
    right_frac = float(pos_pn[in_right].sum() / max(pos_sum, 1e-12))
    spur_out = float(fabs[out_plate].sum() / max(f_sum, 1e-12))
    split_topo_ok = (left_frac >= 0.20) and (right_frac >= 0.20) and (center_frac < 0.05) and (spur_out < 0.10) and (pull_frac < 0.05)
    split_strict_ok = (left_frac >= 0.20) and (right_frac >= 0.20) and (center_frac < 0.05) and (spur_out < 0.05) and (pull_frac < 0.05)
    force_ok = (0.65 <= f_ratio <= 1.35) if np.isfinite(f_ratio) else False
    return dict(
        center_frac=center_frac, center_mN=center_mN, spur_out=spur_out,
        split_topo_ok=bool(split_topo_ok), split_strict_ok=bool(split_strict_ok),
        hemostasis_ok=bool(split_topo_ok and force_ok),
    )


def aggregate_records(records, rec_filter=None):
    """Aggregate exact paper metrics over a list of per-recording dicts."""
    recs = [r for r in records if (rec_filter is None or r["name"] in rec_filter)]
    all_holds = [h for r in recs for h in r["holds"]]
    det_holds = [h for h in all_holds if h["detected"]]
    unl_frames = [u for r in recs for u in r["unloaded"]]
    split_holds = [h for r in recs if r["group"] == "plate" for h in r["holds"] if h["hold_idx"] >= 12]

    frs = [h["force_ratio"] for h in det_holds if np.isfinite(h["force_ratio"]) and h["force_ratio"] > 0]
    abs_rel = [abs(fr - 1.0) for fr in frs]
    abs_log = [abs(np.log(fr)) for fr in frs]
    spurs = [h["spurious_frac"] for h in det_holds if np.isfinite(h["spurious_frac"])]
    cops = [h["cop_err_mm"] for h in det_holds if np.isfinite(h["cop_err_mm"])]
    reqs = [h["r_eq"] for h in det_holds if np.isfinite(h["r_eq"])]
    ms_all = [h["ms"] for h in det_holds if np.isfinite(h["ms"])]

    rec_cnt_acc = [float(np.mean([1.0 if h["count_correct"] else 0.0 for h in r["holds"]])) for r in recs if r["holds"]]
    rec_ms = [float(np.median([h["ms"] for h in r["holds"] if h["detected"]])) for r in recs if any(h["detected"] for h in r["holds"])]
    rec_dx = []
    for r in recs:
        dxs = [d for h in r["holds"] if h["detected"] for d in h["dx_list"]]
        if dxs:
            rec_dx.append(float(np.median(dxs)))

    unl_false = sum(1 for u in unl_frames if u["alarm"])
    return dict(
        n_recs=len(recs),
        n_holds=len(all_holds),
        n_det=len(det_holds),
        n_miss=len(all_holds) - len(det_holds),
        med_fr=float(np.median(frs)) if frs else np.nan,
        mean_abs_rel_pct=float(100.0 * np.mean(abs_rel)) if abs_rel else np.nan,
        med_abs_rel_pct=float(100.0 * np.median(abs_rel)) if abs_rel else np.nan,
        mean_abs_log=float(np.mean(abs_log)) if abs_log else np.nan,
        mean_spur_pct=float(100.0 * np.mean(spurs)) if spurs else np.nan,
        med_spur_pct=float(100.0 * np.median(spurs)) if spurs else np.nan,
        med_cop_mm=float(np.median(cops)) if cops else np.nan,
        rec_med_dx_mm=float(np.median(rec_dx)) if rec_dx else np.nan,
        mean_cnt_acc_pct=float(100.0 * np.mean(rec_cnt_acc)) if rec_cnt_acc else np.nan,
        rest_alarm_pct=float(100.0 * unl_false / max(len(unl_frames), 1)),
        rest_alarm_str=f"{unl_false}/{len(unl_frames)}",
        med_req_pct=float(100.0 * np.median(reqs)) if reqs else np.nan,
        hz_hold_pooled=float(1000.0 / np.median(ms_all)) if ms_all else np.nan,
        hz_rec_med=float(1000.0 / np.median(rec_ms)) if rec_ms else np.nan,
        n_split=len(split_holds),
        split_topo_pass=sum(1 for h in split_holds if h["split"] and h["split"]["split_topo_ok"]),
        split_strict_pass=sum(1 for h in split_holds if h["split"] and h["split"]["split_strict_ok"]),
        split_hemo_pass=sum(1 for h in split_holds if h["split"] and h["split"]["hemostasis_ok"]),
        split_med_gap_mN=float(np.median([h["split"]["center_mN"] for h in split_holds if h["split"]])) if split_holds else np.nan,
        split_med_gap_pct=float(100.0 * np.median([h["split"]["center_frac"] for h in split_holds if h["split"]])) if split_holds else np.nan,
        split_med_spur_out_pct=float(100.0 * np.median([h["split"]["spur_out"] for h in split_holds if h["split"]])) if split_holds else np.nan,
    )


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    probe_recs = find(DEFAULT_DATA, "all", None)
    plate_recs = find(DEFAULT_PLATE_DATA, "plate", None)
    all_recs = plate_recs + probe_recs
    print(f"Found {len(probe_recs)} probe + {len(plate_recs)} plate = {len(all_recs)} total candidates", flush=True)

    methods = [
        ("Lin-Cone (K0, alpha=1)",         "lin",    dict(debias=True, admm_iter=200)),
        ("NL-Smooth (alpha=0, b=0.05)",    "smooth", dict(beta_l2=0.05)),
        ("NL-Smooth (alpha=0, b=0.5)",     "smooth", dict(beta_l2=0.5)),
        ("NL-Smooth (alpha=0, b=5.0)",     "smooth", dict(beta_l2=5.0)),
        ("Cone-SQP (Ours, alpha=1)",       "ours",   dict(debias=True)),
    ]
    results = {m[0]: [] for m in methods}

    t_global = time.time()
    per_rec_dir = os.path.join(OUT_DIR, "per_rec")
    os.makedirs(per_rec_dir, exist_ok=True)
    for g, name, path in all_recs:
        ckpt = os.path.join(per_rec_dir, f"{name}.json")
        if os.path.exists(ckpt):
            saved = json.load(open(ckpt, encoding="utf-8"))
            for m_name, _, _ in methods:
                results[m_name].append(saved[m_name])
            print(f"[{name:16s}] loaded from checkpoint", flush=True)
            continue
        try:
            R = RL.Recording(path)
            cal = RL.calibrate(R, cfg=dict(weight_per_mm=RL.WEIGHT_PER_MM))
            A, W = cal.arch, cal.W
            cache = QS.QPCache(A, W, mu=1.2, alpha=0.01, draws=10000, seed=0)
        except Exception as ex:
            print(f"  [SKIP {name}] rest calibration failed: {ex}", flush=True)
            continue

        is_plate = "plate_corners" in R.rec.get("frames", {})
        grp = "plate" if is_plate else ("two" if g == "two" else "single")

        # Select identical 10 unloaded frames + settled hold centers as qp_run_real.py --holds-only
        unl_indices = []
        if len(R.unloaded):
            u_idx = np.linspace(0, len(R.unloaded) - 1, min(10, len(R.unloaded)), dtype=int)
            unl_indices = R.unloaded[u_idx].tolist()
        hold_items = []
        for h_i, h in enumerate(R.holds):
            w = h.get("settled_t_s") or h.get("t_s")
            tm = 0.5 * (w[0] + w[1])
            idx = np.flatnonzero((R.t >= w[0]) & (R.t <= w[1]) & R.ok)
            if len(idx):
                hold_items.append((h_i, int(idx[int(np.argmin(np.abs(R.t[idx] - tm)))])))

        # Precompute frame observations and truth once
        seq = [(True, -1, i) for i in unl_indices] + [(False, hi, i) for hi, i in hold_items]
        seq_data = []
        for is_unl, hi, i in seq:
            y = cal.observe(R.dots[i])
            D = QCAL.deformation(A, W, y)
            u_now = max(cache.u_cone, 0.25 * float(np.sqrt(max(D, 0.0))))
            lam_now = 0.05 * u_now * cache.sens_med
            tr = [dict(pid=pid, xy=R.probes[pid][i] - cal.shift(R.dots[i]),
                       F=float(R.probe_force(pid, float(R.t[i])))) for pid in R.probe_ids]
            xs_t = np.array([t_["xy"][0] for t_ in tr], float)
            F_t = np.array([t_["F"] for t_ in tr], float)
            hw_t = np.zeros(len(tr))
            plate_x, half_w = np.nan, np.nan
            if is_plate:
                pc = R.rec["frames"]["plate_corners"]
                xl = float(pc["L"]["x_mm"][i]) - cal.shift(R.dots[i])[0]
                xr = float(pc["R"]["x_mm"][i]) - cal.shift(R.dots[i])[0]
                plate_x = 0.5 * (xl + xr)
                half_w = 0.5 * abs(xr - xl)
                hw_t[:] = half_w
            seq_data.append((is_unl, hi, i, y, D, u_now, lam_now, tr, xs_t, F_t, hw_t, plate_x, half_w))

        print(f"[{name:16s}] ({grp:6s}) unl={len(unl_indices):2d} holds={len(hold_items):2d}", end="", flush=True)
        for m_name, kind, cfg in methods:
            prev_ours = None
            prev_sm = None
            rec_unl = []
            rec_holds = []
            for is_unl, hi, i, y, D, u_now, lam_now, tr, xs_t, F_t, hw_t, plate_x, half_w in seq_data:
                if kind == "lin":
                    out = B4.solve_b4b_linear_cone(cache, y, u_val=u_now, debias=cfg["debias"], admm_iter=cfg["admm_iter"])
                    f_vert = float(-out["f"][cache.ap_mask, 1].sum())
                    contacts, r_cl, clusters = QC.extract_contacts(A, out["x"], out["f"], pn=out["pn"], pt=out["pt"])
                elif kind == "smooth":
                    warm = (prev_sm is not None) and (not prev_sm.get("unloaded_fast", True))
                    out = solve_nl_smooth_l2_closedform(
                        cache, y, u_val=u_now, beta_l2=cfg["beta_l2"],
                        x_init=prev_sm["x"] if warm else None,
                        z_warm=prev_sm["z_state"] if warm else None,
                        u_warm=prev_sm["u_state"] if warm else None,
                        max_sqp=2 if warm else 6, admm_iter=40 if warm else 200,
                    )
                    prev_sm = out
                    f_vert = float(-out["f"][cache.ap_mask, 1].sum())
                    contacts, r_cl, clusters = QC.extract_contacts(A, out["x"], out["f"], pn=out["pn"], pt=out["pt"])
                else:
                    out = QT.track_frame(
                        cache, y, prev=prev_ours, u_fixed=u_now, lam_l1=lam_now, debias=True,
                        max_sqp_warm=2, max_sqp_cold=6, admm_warm=40, admm_cold=200,
                    )
                    prev_ours = out
                    f_vert = float(-out["f"][cache.ap_mask, 1].sum())
                    contacts, r_cl, clusters = out["contacts"], out["r"], out["clusters"]

                if is_unl:
                    rec_unl.append(dict(i=i, alarm=bool(len(contacts) > 0), f_mN=1e3 * f_vert))
                else:
                    ev = (plate_eval(evaluate(A, out["x"], contacts, tr, r=r_cl), *plate_truth(cal, R, i)[:2], tr[0]["F"])
                          if is_plate else evaluate(A, out["x"], contacts, tr, r=r_cl))
                    fev = QC.score_field(A, out["x"], out["f"], xs_t, F_t, hw_t)
                    sp_info = (score_plate_split(A, cache.ap_mask, out["x"], out["f"], out["pn"], out["pt"], plate_x, half_w, float(F_t.sum()))
                               if (is_plate and hi >= 12) else None)
                    r_eq = float(out["eq_res"] / max(f_vert, 1e-9)) if f_vert > 1e-4 else np.nan
                    rec_holds.append(dict(
                        hold_idx=hi, i=i, detected=bool(len(clusters) > 0),
                        force_ratio=float(fev["force_ratio"]),
                        spurious_frac=float(fev["spurious_frac"]),
                        cop_err_mm=float(fev["cop_err_mm"]),
                        dx_list=[abs(m["dx_mm"]) for m in ev["matches"]],
                        count_correct=bool(ev["count_correct"]),
                        r_eq=r_eq, ms=1e3 * float(out["seconds"]),
                        split=sp_info,
                    ))
            results[m_name].append(dict(name=name, group=grp, unloaded=rec_unl, holds=rec_holds))
        json.dump({m_name: results[m_name][-1] for m_name, _, _ in methods}, open(ckpt, "w", encoding="utf-8"))
        print(f"  done ({time.time() - t_global:.0f}s)", flush=True)

    # Save full raw results
    with open(os.path.join(OUT_DIR, "raw_results.json"), "w", encoding="utf-8") as fp:
        json.dump(results, fp)

    # Build clean comparison tables
    summary = dict(all25={}, subset4={}, groups={}, subset4_per_rec={})
    lines = ["# Unified 3-Paradigm Study (Identical DER, mu=1.2, Exact Rest Gate, O(N) Banded Solver)", ""]

    for sec_title, key, rfilt in [
        ("ALL 25 RECORDINGS (487 Holds)", "all25", None),
        ("REPRESENTATIVE 4 RECORDINGS (80 Holds: center, right20, both25, 30mm_t1)", "subset4", SUBSET4),
    ]:
        lines.append(f"## {sec_title}")
        lines.append("| Method | Det (miss) | Med Ratio | Mean/Med |dF|/F | Mean |log| | Mean/Med Spur | Med CoP | Rec |dx| | Count Acc | Rest Alarm | Med r_eq | Split Pass (topo/strict/hemo) | Split Gap / OutSpur | Rate (rec/hold) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for m_name, _, _ in methods:
            agg = aggregate_records(results[m_name], rfilt)
            summary[key][m_name] = agg
            lines.append(
                f"| {m_name} | {agg['n_det']}/{agg['n_holds']} ({agg['n_miss']}) | {agg['med_fr']:.2f}x | "
                f"{agg['mean_abs_rel_pct']:.1f}% / {agg['med_abs_rel_pct']:.1f}% | {agg['mean_abs_log']:.3f} | "
                f"{agg['mean_spur_pct']:.1f}% / {agg['med_spur_pct']:.1f}% | {agg['med_cop_mm']:.2f} mm | "
                f"{agg['rec_med_dx_mm']:.2f} mm | {agg['mean_cnt_acc_pct']:.1f}% | {agg['rest_alarm_pct']:.1f}% ({agg['rest_alarm_str']}) | "
                f"{agg['med_req_pct']:.2f}% | {agg['split_topo_pass']}/{agg['n_split']} / {agg['split_strict_pass']}/{agg['n_split']} / {agg['split_hemo_pass']}/{agg['n_split']} | "
                f"{agg['split_med_gap_pct']:.1f}% ({agg['split_med_gap_mN']:.1f}mN) / {agg['split_med_spur_out_pct']:.1f}% | "
                f"{agg['hz_rec_med']:.0f} / {agg['hz_hold_pooled']:.0f} Hz |"
            )
        lines.append("")

    # Per-group breakdown on All 25
    lines.append("## PER-GROUP BREAKDOWN (ALL 25 RECORDINGS)")
    for grp_lbl, grp_code in [("Single (14)", "single"), ("Dual (7)", "two"), ("Plate (4)", "plate")]:
        lines.append(f"### {grp_lbl}")
        lines.append("| Method | Det (miss) | Med Ratio | Mean |dF|/F | Mean/Med Spur | Med CoP | Count Acc | Med r_eq | Rate |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        summary["groups"][grp_code] = {}
        for m_name, _, _ in methods:
            g_names = {r["name"] for r in results[m_name] if r["group"] == grp_code}
            agg = aggregate_records(results[m_name], g_names)
            summary["groups"][grp_code][m_name] = agg
            lines.append(
                f"| {m_name} | {agg['n_det']}/{agg['n_holds']} ({agg['n_miss']}) | {agg['med_fr']:.2f}x | "
                f"{agg['mean_abs_rel_pct']:.1f}% | {agg['mean_spur_pct']:.1f}% / {agg['med_spur_pct']:.1f}% | "
                f"{agg['med_cop_mm']:.2f} mm | {agg['mean_cnt_acc_pct']:.1f}% | {agg['med_req_pct']:.2f}% | {agg['hz_rec_med']:.0f} Hz |"
            )
        lines.append("")

    # Per-recording breakdown on Representative 4
    lines.append("## PER-RECORDING BREAKDOWN (REPRESENTATIVE 4)")
    for rname in ["center", "right20", "both25", "30mm_t1"]:
        lines.append(f"### {rname}")
        lines.append("| Method | Det | Med Ratio | Mean |dF|/F | Mean/Med Spur | Med CoP | Count Acc | Rate |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        summary["subset4_per_rec"][rname] = {}
        for m_name, _, _ in methods:
            agg = aggregate_records(results[m_name], {rname})
            summary["subset4_per_rec"][rname][m_name] = agg
            lines.append(
                f"| {m_name} | {agg['n_det']}/{agg['n_holds']} | {agg['med_fr']:.2f}x | "
                f"{agg['mean_abs_rel_pct']:.1f}% | {agg['mean_spur_pct']:.1f}% / {agg['med_spur_pct']:.1f}% | "
                f"{agg['med_cop_mm']:.2f} mm | {agg['mean_cnt_acc_pct']:.1f}% | {agg['hz_hold_pooled']:.0f} Hz |"
            )
        lines.append("")

    with open(os.path.join(OUT_DIR, "summary.json"), "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)
    md = "\n".join(lines) + "\n"
    with open(os.path.join(OUT_DIR, "tables.md"), "w", encoding="utf-8") as fp:
        fp.write(md)
    print(f"\nFinished all 25 recordings in {time.time() - t_global:.1f}s -> {OUT_DIR}")
    print("\n" + md)


if __name__ == "__main__":
    main()
