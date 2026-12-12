"""Evaluate exact single-knob F_ref-scaled Smooth (alpha=0, with cones) AND Unconstrained L2 (no cones)
across ALL 25 recordings (487 holds + 250 unloaded + 32 post-split plate holds) using 100% identical
scoring to run_unified_alpha_study.py (zero separate beta hyperparameter!).
Saves strictly to qp_testing/results/real/unified_alpha_study/fref_l2_all25.json.
"""
import json, os, sys, time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
QP_ROOT = os.path.abspath(os.path.join(HERE, ".."))
REPO_ROOT = os.path.abspath(os.path.join(QP_ROOT, ".."))
MC_ROOT = os.path.join(REPO_ROOT, "multi-contact_testing")
sys.path.insert(0, QP_ROOT)
sys.path.insert(0, HERE)
sys.path.insert(0, MC_ROOT)
sys.path.insert(0, os.path.join(MC_ROOT, "scripts"))

from mc import real as RL, kin as K
from run_real import DEFAULT_DATA, find, evaluate
from run_kin_track import plate_truth, plate_eval
from qp_core import qp_solver as QS, qp_clusters as QC, qp_calibrate as QCAL
import run_unified_alpha_study as UAS

OUT_JSON = os.path.join(UAS.OUT_DIR, "fref_l2_all25.json")


def solve_l2_fref(cache, y, u_val, g_l2_eff, use_cones=True,
                  x_init=None, z_warm=None, u_warm=None, max_sqp=2, admm_iter=40, tol_dx=2e-3, tol_eq=1e-3):
    t0 = time.perf_counter()
    arch, W, mu = cache.arch, cache.W, cache.mu
    rod = arch.rod
    sl = slice(rod.f0, rod.f1)
    nf = rod.nf
    y = np.asarray(y, float).ravel()

    if u_val > 0.0 and cache.max_unloaded_kkt_score(y) <= u_val:
        nf2 = cache.n_free
        return dict(
            x=arch.x0.copy(), f=np.zeros((nf2, 2)), pn=np.zeros(nf2), pt=np.zeros(nf2),
            active=np.zeros(nf2, bool), eq_res=0.0, unloaded_fast=True,
            z_state=np.zeros(nf), u_state=np.zeros(nf), seconds=time.perf_counter() - t0,
        )

    g_l2_tilde = float(g_l2_eff) / cache.scale_W
    rho_t = QS._auto_rho_tilde(cache, 0.0, g_l2_tilde, 0.0)
    rho_eff = rho_t * cache.scale_W
    mask = cache.ap_mask
    idx = np.flatnonzero(mask)
    inv_ls = 1.0 / np.maximum(cache.lstar[idx], 1e-12)
    shrink = rho_t / (rho_t + g_l2_tilde * inv_ls)

    x = arch.x0.copy() if x_init is None else np.asarray(x_init, float).copy()
    g0 = rod.gradient(x).ravel()[sl]
    n0, t0_ = K.frames(rod, x, cache.sn)
    if z_warm is None:
        z2 = np.zeros((cache.n_free, 2))
        if use_cones:
            z2[idx] = QS.proj_cone_2d(g0.reshape(-1, 2)[idx], n0[idx], t0_[idx], mu)
        else:
            z2[idx] = g0.reshape(-1, 2)[idx]
        z = z2.ravel()
    else:
        z = z_warm.copy()
    u_dual = np.zeros(nf) if u_warm is None else u_warm.copy()

    inv_rho_t = 1.0 / rho_t
    rhs_kkt = np.empty(2 * nf, dtype=float)

    def merit_uncon(xt):
        rt = W @ (y - arch.observe(xt).ravel())
        gt = rod.gradient(xt).ravel()[sl].reshape(-1, 2)
        gt_in = gt[idx]; gt_off = gt[~mask]
        return (0.5 * float(rt @ rt)
                + 0.5 * g_l2_eff * float(np.sum(np.sum(gt_in * gt_in, axis=1) * inv_ls))
                + 0.5 * rho_eff * float(np.sum(gt_off * gt_off)))

    for _ in range(1, max_sqp + 1):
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
        for it in range(1, admm_iter + 1):
            rhs_kkt[1::2] = z - f0 - u_dual
            q = cache.obs_op.solve_kkt(fac, rhs_kkt)
            dx = q[0::2]
            w = z - u_dual + inv_rho_t * q[1::2]
            w_hat = 1.6 * w - 0.6 * z
            b_a = (w_hat + u_dual).reshape(-1, 2)[idx]
            z_a = QS.proj_cone_2d(b_a * shrink[:, None], na, ta, mu) if use_cones else (b_a * shrink[:, None])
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

        if use_cones:
            sig_l2 = 1.2 * rho_eff * float(np.linalg.norm(u_dual))
            m0_q, _, _, f0_n = QS._merit(
                arch, W, y, x, mask, 0.0, mu, rho_eff,
                bilateral=False, g_l2=g_l2_eff, g_h1=0.0, lstar=cache.lstar, h_edge=cache.h_edge)
            m0 = m0_q + sig_l2 * f0_n
        else:
            m0 = merit_uncon(x)
        step_norm = float(np.max(np.abs(dx)))
        acc = False
        for al in (1.0, 0.5, 0.25, 0.125):
            xt = x.copy(); xt.ravel()[sl] += al * dx
            if use_cones:
                mt_q, _, _, ft_n = QS._merit(
                    arch, W, y, xt, mask, 0.0, mu, rho_eff,
                    bilateral=False, g_l2=g_l2_eff, g_h1=0.0, lstar=cache.lstar, h_edge=cache.h_edge)
                mt = mt_q + sig_l2 * ft_n
            else:
                mt = merit_uncon(xt)
            if np.isfinite(mt) and (mt <= m0 + 1e-5 * abs(m0) or al == 0.125):
                x = xt; acc = True; break
        if not acc:
            break
        g_cur = rod.gradient(x).ravel()[sl]
        if step_norm < tol_dx and float(np.linalg.norm(g_cur - z)) < tol_eq:
            break

    f2 = z.reshape(-1, 2)
    n, t = K.frames(rod, x, cache.sn)
    pn = np.sum(f2 * n, axis=1)
    pt = np.sum(f2 * t, axis=1)
    g_end = rod.gradient(x).ravel()[sl]
    return dict(
        x=x, f=f2, pn=pn, pt=pt, active=(np.linalg.norm(f2, axis=1) > 0.0005 * cache.lstar),
        eq_res=float(np.linalg.norm(g_end - z)), unloaded_fast=False,
        z_state=z.copy(), u_state=u_dual.copy(), seconds=time.perf_counter() - t0,
    )


def main():
    t_g = time.time()
    recs = (find(UAS.DEFAULT_PLATE_DATA, "plate", None)
            + find(DEFAULT_DATA, "single", None)
            + find(DEFAULT_DATA, "two", None))
    methods = [
        ("Unconstrained L2 (no cones)", False),
        ("Smooth (alpha=0, F_ref)", True),
    ]
    results = {m: [] for m, _ in methods}
    pull_stats = {m: [] for m, _ in methods}

    for g, name, path in recs:
        try:
            R = RL.Recording(path)
            cal = RL.calibrate(R, cfg=dict(weight_per_mm=RL.WEIGHT_PER_MM))
            A, W = cal.arch, cal.W
            cache = QS.QPCache(A, W, mu=1.2, alpha=0.01, draws=10000, seed=0)
        except Exception:
            continue

        is_plate = "plate_corners" in R.rec.get("frames", {})
        grp = "plate" if is_plate else ("two" if g == "two" else "single")
        span_mm = float(np.linalg.norm(A.x0[-1] - A.x0[0]))
        F_ref = float(A.rod.EI / ((span_mm / 2.0) ** 2))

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

        seq = [(True, -1, i) for i in unl_indices] + [(False, hi, i) for hi, i in hold_items]
        seq_data = []
        for is_unl, hi, i in seq:
            y = cal.observe(R.dots[i])
            D = QCAL.deformation(A, W, y)
            u_now = max(cache.u_cone, 0.25 * float(np.sqrt(max(D, 0.0))))
            g_l2_now = (0.05 * u_now * cache.sens_med) / F_ref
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
            seq_data.append((is_unl, hi, i, y, u_now, g_l2_now, tr, xs_t, F_t, hw_t, plate_x, half_w))

        for m_name, use_cones in methods:
            prev = None
            rec_unl, rec_holds = [], []
            for is_unl, hi, i, y, u_now, g_l2_now, tr, xs_t, F_t, hw_t, plate_x, half_w in seq_data:
                warm = (prev is not None) and (not prev.get("unloaded_fast", True))
                out = solve_l2_fref(
                    cache, y, u_val=u_now, g_l2_eff=g_l2_now, use_cones=use_cones,
                    x_init=prev["x"] if warm else None,
                    z_warm=prev["z_state"] if warm else None,
                    u_warm=prev["u_state"] if warm else None,
                    max_sqp=2 if warm else 6, admm_iter=40 if warm else 200,
                )
                prev = out
                f_vert = float(-out["f"][cache.ap_mask, 1].sum())
                contacts, r_cl, clusters = QC.extract_contacts(A, out["x"], out["f"], pn=out["pn"], pt=out["pt"])
                if is_unl:
                    rec_unl.append(dict(i=i, alarm=bool(len(contacts) > 0), f_mN=1e3 * f_vert))
                else:
                    fnorm = np.linalg.norm(out["f"][cache.ap_mask], axis=1)
                    pn_ap = out["pn"][cache.ap_mask]
                    fsum = float(np.sum(fnorm))
                    pull_pct = float(np.sum(fnorm[pn_ap < 0.0])) / max(fsum, 1e-12) * 100.0 if fsum > 1e-6 else 0.0
                    pull_stats[m_name].append(pull_pct)
                    ev = (plate_eval(evaluate(A, out["x"], contacts, tr, r=r_cl), *plate_truth(cal, R, i)[:2], tr[0]["F"])
                          if is_plate else evaluate(A, out["x"], contacts, tr, r=r_cl))
                    fev = QC.score_field(A, out["x"], out["f"], xs_t, F_t, hw_t)
                    sp_info = (UAS.score_plate_split(A, cache.ap_mask, out["x"], out["f"], out["pn"], out["pt"], plate_x, half_w, float(F_t.sum()))
                               if (is_plate and hi >= 12) else None)
                    r_eq = float(out["eq_res"] / max(abs(f_vert), 1e-9)) if abs(f_vert) > 1e-4 else np.nan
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

    summary = {}
    for m_name, _ in methods:
        sm = UAS.aggregate_records(results[m_name])
        sm["mean_pull_pct"] = float(np.mean(pull_stats[m_name]))
        sm["med_pull_pct"] = float(np.median(pull_stats[m_name]))
        summary[m_name] = sm
        print(f"\n=== {m_name} ({time.time()-t_g:.1f}s) ===")
        for k, v in sm.items():
            print(f"  {k:22s}: {v}")
    with open(OUT_JSON, "w") as fp:
        json.dump(summary, fp, indent=2)
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
