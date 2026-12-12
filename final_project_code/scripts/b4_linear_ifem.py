"""B4: Linearized Fixed-K0 Inverse FEM Baselines (Visuotactile Standard: Ma'19 GelSlim & Peng'24 Soft-Bubble)
vs. Full-Space Nonlinear Cone-SQP — highlighting geometric softening, large rotations, and post-buckling folds.

Compares on identical DER rest mechanics (x0, K0, W, aperture A):
  B4a (Ma et al., ICRA 2019 GelSlim style):
      Linearized fixed-K0 elasticity g(x) ~= K0 (x - x0) + unconstrained Tikhonov L2/H1 prior.
      Closed-form linear solve (one banded KKT factorization at x0).
  B4b (Peng, Yao, & Hauser, ICRA 2024 Soft-Bubble / Kuppuswamy RA-L 2020 style):
      Linearized fixed-K0 elasticity g(x) ~= K0 (x - x0) + convex rest friction cone K_{1.2}^+(x0) + L1 sparsity
      (+ optional Stage-2 debiasing, using the EXACT same u(D) calibration as Cone-SQP!).
      Isolates purely: Linearized Fixed-K0 vs. Nonlinear Post-Buckling SQP (updating g(x), K(x), K_mu(x)).

Suites:
  --ramp : Post-buckling softening ramp on arch (1 mm -> 14 mm indentation across fold where lambda_min(K) < 0)
           + large-rotation cantilever deflection sweep!
  --sim  : Standard 15 um synthetic benchmark (1pt, 2pt, 30mm patch)
  --rec  : Real hardware subset (both25, center, right20, 30mm_t1)

Run:
    python scripts/b4_linear_ifem.py --ramp --sim --rec subset
"""
import argparse, csv, os, sys, time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from scipy.linalg import eigvals_banded

HERE = os.path.dirname(os.path.abspath(__file__))
MC_ROOT = os.path.abspath(os.path.join(HERE, ".."))
QP_ROOT = os.path.abspath(os.path.join(MC_ROOT, "..", "qp_testing"))
sys.path.insert(0, MC_ROOT)
sys.path.insert(0, HERE)
sys.path.insert(0, QP_ROOT)

import bench_common as BC
import b2_factor_graph as B2
import sim_patch_bench as SPB
from mc.arch import build_arch
from mc import real as RL, kin as K
from qp_core import qp_solver as QS, qp_calibrate as QCAL, qp_track as QT


def min_eig_K(rod, x):
    """Smallest eigenvalue of banded tangent stiffness K(x) (negative => post-buckling / indefinite)."""
    _, ab = rod.grad_band(x)
    return float(eigvals_banded(ab, lower=True, select="i", select_range=(0, 0))[0])


def solve_b4a_linear_tikhonov(cache, y, gamma_l2=1e5, gamma_h1=1e6):
    """B4a (Ma et al. ICRA 2019 GelSlim iFEM style): Linearized K0*(x-x0) = f, unconstrained L2+H1 prior.
    Solved cleanly via exact unsquared saddle-point at fixed rest stiffness K0 (zero squaring of K0).
    """
    t0 = time.perf_counter()
    arch, W = cache.arch, cache.W
    rod = arch.rod; sl = slice(rod.f0, rod.f1)
    y = np.asarray(y, float).ravel()
    _, ab0 = rod.grad_band(arch.x0)
    B, Qp = B2.build_nodal_prior(arch, gamma_l2, gamma_h1)
    Meff_inv = B @ np.linalg.solve(Qp, B.T)
    # Linearized system around x0: dx = x - x0, g(x) ~= K0 dx
    # [ H^T W^T W H   K0^T      ] [ dx ] = [ H^T W^T W (y - H x0) ]
    # [ K0           -Meff_inv  ] [ f  ]   [ 0                    ]
    # Assemble dense K0 (n_f ~ 340, instant < 3 ms) for exact unsquared solve
    nf = rod.nf
    K0 = np.zeros((nf, nf))
    kL = ab0.shape[0] - 1
    for j in range(nf):
        for r in range(min(kL + 1, nf - j)):
            val = ab0[r, j]
            K0[j + r, j] = val
            if r > 0:
                K0[j, j + r] = val
    H = np.zeros((2 * arch.n_obs, nf))
    oc = cache.obs_op.oc
    H[np.arange(len(oc)), oc] = 1.0
    HtWtWH = H.T @ (W.T @ (W @ H))
    r0 = y - arch.observe(arch.x0).ravel()
    rhs_top = H.T @ (W.T @ (W @ r0))
    scale = float(np.mean(np.diag(W.T @ W)))
    M = np.zeros((2 * nf, 2 * nf))
    M[:nf, :nf] = HtWtWH / scale + 1e-10 * np.eye(nf)
    M[:nf, nf:] = K0.T
    M[nf:, :nf] = K0
    M[nf:, nf:] = -scale * Meff_inv
    rhs = np.zeros(2 * nf)
    rhs[:nf] = rhs_top / scale
    sol = np.linalg.solve(M, rhs)
    dx = sol[:nf]
    lam_dual = scale * sol[nf:]
    f_lin = Meff_inv @ lam_dual
    x = arch.x0.copy(); x.ravel()[sl] += dx
    f2 = f_lin.reshape(-1, 2)
    n0, t0_v = K.frames(rod, arch.x0, cache.sn)
    pn = np.einsum("ij,ij->i", f2, n0)
    pt = np.einsum("ij,ij->i", f2, t0_v)
    eq_res = float(np.linalg.norm(rod.gradient(x).ravel()[sl] - f2.ravel()))
    return dict(x=x, f=f2, pn=pn, pt=pt, eq_res=eq_res, seconds=time.perf_counter() - t0)


def solve_b4b_linear_cone(cache, y, u_val=None, debias=True, admm_iter=200):
    """B4b (Peng, Yao, & Hauser ICRA 2024 Soft-Bubble style):
    Linearized fixed-K0 elasticity K0*(x - x0) = f + convex rest friction cone K_mu^+(x0) + L1 sparsity.
    Literally 1-SQP-step at x0 with fixed K0 and fixed rest normals (n0, t0), identical calibration to Cone-SQP!
    """
    t0 = time.perf_counter()
    arch = cache.arch
    rod = arch.rod; sl = slice(rod.f0, rod.f1)
    y = np.asarray(y, float).ravel()
    D = QCAL.deformation(arch, cache.W, y)
    if u_val is None:
        u_val = max(cache.u_cone, 0.25 * np.sqrt(D))
    lam1 = 0.05 * u_val * cache.sens_med

    # Unloaded KKT screen (same exact rest KKT check)
    if cache.max_unloaded_kkt_score(y) <= u_val:
        nf2 = cache.n_free
        return dict(x=arch.x0.copy(), f=np.zeros((nf2, 2)), pn=np.zeros(nf2), pt=np.zeros(nf2),
                    eq_res=0.0, seconds=time.perf_counter() - t0)

    def run_lin_admm(lam_now, support_mask):
        g0, ab0 = rod.grad_band(arch.x0)
        f0 = g0.ravel()[sl]   # ~0 at calibrated rest x0
        r = y - arch.observe(arch.x0).ravel()
        n0, t0_v = K.frames(rod, arch.x0, cache.sn)
        rho_t = QS._auto_rho_tilde(cache, lam_now, 0.0, 0.0)
        fac = cache.obs_op.factor_kkt(ab0, cache.scale_W, rho_t, eps_dx=1e-9)
        rhs_data = np.zeros(rod.nf)
        rhs_data[cache.obs_op.oc] = (cache.obs_op.WtW @ r) / cache.scale_W
        rhs_kkt = np.empty(2 * rod.nf)
        rhs_kkt[0::2] = rhs_data
        z = np.zeros(rod.nf); u = np.zeros(rod.nf); dx = np.zeros(rod.nf)
        inv_rho = 1.0 / rho_t
        lam_over_rho = (lam_now / cache.scale_W) / rho_t
        idx = np.flatnonzero(support_mask)
        na, ta = n0[idx], t0_v[idx]
        for _ in range(admm_iter):
            rhs_kkt[1::2] = z - f0 - u
            q = cache.obs_op.solve_kkt(fac, rhs_kkt)
            dx = q[0::2]
            w = z - u + inv_rho * q[1::2]
            w_hat = 1.6 * w - 0.6 * z
            v = (w_hat + u).reshape(-1, 2)[idx]
            if lam_over_rho > 0.0:
                v = v - lam_over_rho * na
            z_a = QS.proj_cone_2d(v, na, ta, cache.mu)
            z_new2 = np.zeros((cache.n_free, 2))
            z_new2[idx] = z_a
            z_new = z_new2.ravel()
            u = u + (w_hat - z_new)
            z = z_new
        return dx, z.reshape(-1, 2), n0, t0_v

    dx, f2, n0, t0_v = run_lin_admm(lam1, cache.ap_mask)
    if debias:
        sup = cache.ap_mask & (np.hypot(f2[:, 0], f2[:, 1]) > 5e-4 * cache.lstar)
        if np.any(sup):
            dx, f2, n0, t0_v = run_lin_admm(0.0, sup)

    x = arch.x0.copy(); x.ravel()[sl] += dx
    # Evaluate pn, pt in rest frame (what linear iFEM thinks) AND actual deformed frame
    pn = np.einsum("ij,ij->i", f2, n0)
    pt = np.einsum("ij,ij->i", f2, t0_v)
    eq_res = float(np.linalg.norm(rod.gradient(x).ravel()[sl] - f2.ravel()))
    return dict(x=x, f=f2, pn=pn, pt=pt, eq_res=eq_res, seconds=time.perf_counter() - t0)


def run_ramp():
    """Post-buckling softening ramps:
      (A) Single center probe 1 mm -> 14 mm (geometric softening & snap-through)
      (B) Two-probe symmetric compression +-21 mm, 1 mm -> 14 mm (exact post-fold regime where K becomes indefinite!)
    """
    A = build_arch(weight_per_mm=RL.WEIGHT_PER_MM)
    W = np.eye(2 * A.n_obs) / 0.015
    cache = QS.QPCache(A, W, mu=1.2, draws=4000)
    rng = np.random.default_rng(7)
    sc_mid = float(A.rod.s[A.dot_nodes[17]])
    ap = BC.aperture_mask(A)

    for title, S_arr, mu_run, depths in [
        ("1A. Single Center Probe Softening Ramp (0.3 mm Linear Sanity -> 14 mm Deep Softening, 15 um Noise)",
         np.array([sc_mid]), 1.2, [0.3, 1.0, 2.5, 4.0, 6.0, 10.0, 14.0]),
        ("1B. Two-Probe (+-21 mm) Post-Fold Snap-Through Ramp (0.5 -> 14 mm, mu=3.0 stick pins, 15 um Noise)",
         np.array([sc_mid - 21.0, sc_mid + 21.0]), 3.0, [0.5, 1.5, 3.0, 6.0, 10.0, 14.0]),
    ]:
        cache_r = QS.QPCache(A, W, mu=mu_run, draws=4000)
        print(f"\n## {title}\n")
        print("| Depth (mm) | True F (mN) | min_eig(K) | Regime | B4a Lin-Tikh (Ma'19) r / sp | B4b Lin-Cone+L1 (Peng'24) r / sp / CoP | **Ours Cone-SQP** r / sp / CoP |")
        print("|---:|---:|---:|---|---:|---:|---:|")
        c0 = K.interp(A.rod, A.x0, S_arr)
        x_cur = A.x0.copy()
        lam_cur = np.zeros((len(S_arr), 2))
        prev_qp = None
        d_prev = 0.0
        for d in depths:
            n_sub = max(1, int(np.ceil((d - d_prev) / 0.5)))
            for k in range(1, n_sub + 1):
                dk = d_prev + (d - d_prev) * (k / n_sub)
                e = K.equilibrium(A, x_cur, S_arr, c0 + np.array([0.0, -dk]), lam_cur)
                assert e["ok"], f"forward eq failed at d={dk}"
                x_cur, lam_cur = e["x"], e["lam"]
            d_prev = d
            pts = K.interp(A.rod, x_cur, S_arr)
            # Vertical downward pin load (-lam_y), matching b2_metrics vertical F-ratio convention!
            F_each = np.maximum(0.0, -lam_cur[:, 1])
            F_tot = float(F_each.sum())
            xs_t = pts[:, 0]; F_t = F_each; hw_t = np.zeros(len(S_arr))
            leig = min_eig_K(A.rod, x_cur)
            reg = "Small-Lin (+)" if d <= 0.5 else ("Linear (+)" if d <= 2.0 and leig >= 0 else ("Softening" if leig >= 0 else "**Post-Fold (-)**"))
            noise_s = 0.0 if d <= 0.35 else 0.015
            y = A.observe(x_cur).ravel() + (rng.normal(0.0, noise_s, 2 * A.n_obs) if noise_s > 0 else 0.0)
            u_use = 0.0 if noise_s == 0 else cache_r.u_cone

            o4a = solve_b4a_linear_tikhonov(cache_r, y, 1e5, 1e6)
            o4b = solve_b4b_linear_cone(cache_r, y, u_val=u_use, debias=(noise_s > 0))
            oqp = QS.solve_qp(cache_r, y, x_init=(prev_qp["x"] if prev_qp is not None else A.x0),
                              u_val=u_use, debias=(noise_s > 0), max_sqp=8, admm_iter=200)
            prev_qp = oqp
            m4a = B2.b2_metrics(A, o4a, xs_t, F_t, hw_t)
            m4b = B2.b2_metrics(A, o4b, xs_t, F_t, hw_t)
            mqp = B2.b2_metrics(A, oqp, xs_t, F_t, hw_t)
            print(f"| {d:10.1f} | {1e3*F_tot:11.1f} | {leig:10.4f} | {reg:17s} | {m4a['force_ratio']:6.2f} / {m4a['spurious_frac']:4.2f} | {m4b['force_ratio']:6.2f} / {m4b['spurious_frac']:4.2f} / {m4b['cop_err_mm']:4.2f}mm | **{mqp['force_ratio']:5.2f} / {mqp['spurious_frac']:4.2f} / {mqp['cop_err_mm']:4.2f}mm** |")


def run_sim():
    A = build_arch(weight_per_mm=RL.WEIGHT_PER_MM)
    W = np.eye(2 * A.n_obs) / 0.015
    cache = QS.QPCache(A, W, mu=1.2, draws=4000)
    cases = SPB.build_cases(A)
    rng = np.random.default_rng(42)
    print("\n## 2. B4 Linearized iFEM vs. Cone-SQP on Standard 15 um Benchmark\n")
    print("| Case | Method | F-ratio | Spurious | Pull% | CoP (mm) | ms |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for cname, xt, xs_t, F_t, hw_t in cases:
        y = A.observe(xt).ravel() + rng.normal(0.0, 0.015, 2 * A.n_obs)
        o4a = solve_b4a_linear_tikhonov(cache, y, 1e5, 1e6)
        o4b = solve_b4b_linear_cone(cache, y, u_val=cache.u_cone, debias=True)
        oqp = QS.solve_qp(cache, y, u_val=cache.u_cone, debias=True, max_sqp=6, admm_iter=200)
        for lbl, o in [
            ("B4a Lin-Tikhonov (Ma'19)", o4a),
            ("B4b Lin-Cone+L1 (Peng'24)", o4b),
            ("**Ours: Nonlinear Cone-SQP**", oqp),
        ]:
            m = B2.b2_metrics(A, o, xs_t, F_t, hw_t)
            print(f"| {cname:16s} | {lbl:28s} | {m['force_ratio']:7.3f} | {m['spurious_frac']:8.3f} | {100*m['pull_frac']:5.1f} | {m['cop_err_mm']:8.2f} | {m['ms']:5.1f} |")


def run_real(a):
    print("\n## 3. B4 Linearized iFEM vs. Nonlinear Cone-SQP on Real Hardware Subset\n")
    print("| Recording | Method | F-ratio | Spurious | Pull% | CoP (mm) | ms |")
    print("|---|---|---:|---:|---:|---:|---:|")
    out_csv = os.path.join(MC_ROOT, "results", "benchmark", "b4.csv")
    rows = []
    pooled = {k: dict(r=[], sp=[], pl=[], cop=[], ms=[]) for k in ("B4a", "B4b", "ConeSQP")}

    for grp, name, R, cal in BC.recordings(a.rec, a.data, a.plate_data):
        A, W = cal.arch, cal.W
        holds = BC.holds_of(R, cal)
        cache = QS.QPCache(A, W, mu=1.2, draws=2000)
        y_rest = cal.observe(R.dots[R.unloaded[len(R.unloaded) // 2]]) if len(R.unloaded) else A.observe(A.x0).ravel()
        f_rest_4a = solve_b4a_linear_tikhonov(cache, y_rest, 1e6, 1e7)["f"]
        n0, t0_v = K.frames(A.rod, A.x0, cache.sn)

        prev_qp = None
        acc = {k: dict(r=[], sp=[], pl=[], cop=[], ms=[]) for k in ("B4a", "B4b", "ConeSQP")}
        for hi, (fi, y, tr) in enumerate(holds):
            xs, F, hw = BC.truth(R, cal, tr)
            D = QCAL.deformation(A, W, y)
            u_now = max(cache.u_cone, 0.25 * np.sqrt(D))

            o4a_raw = solve_b4a_linear_tikhonov(cache, y, 1e6, 1e7)
            fn4a = o4a_raw["f"] - f_rest_4a
            o4a = dict(o4a_raw, f=fn4a, pn=np.einsum("ij,ij->i", fn4a, n0), pt=np.einsum("ij,ij->i", fn4a, t0_v))

            o4b = solve_b4b_linear_cone(cache, y, u_val=u_now, debias=True, admm_iter=80)

            oqp = QT.track_frame(cache, y, prev=prev_qp, u_fixed=u_now, lam_l1=0.05 * u_now * cache.sens_med,
                                 debias=True, max_sqp_warm=2, admm_warm=40)
            prev_qp = oqp

            for key, o in [("B4a", o4a), ("B4b", o4b), ("ConeSQP", oqp)]:
                m = B2.b2_metrics(A, o, xs, F, hw)
                for dst in (acc[key], pooled[key]):
                    dst["r"].append(m["force_ratio"]); dst["sp"].append(m["spurious_frac"])
                    dst["pl"].append(100.0 * m["pull_frac"]); dst["cop"].append(m["cop_err_mm"]); dst["ms"].append(m["ms"])
                rows.append(dict(method=key, recording=name, hold=hi, force_ratio=m["force_ratio"],
                                 spurious_frac=m["spurious_frac"], pull_frac=m["pull_frac"],
                                 cop_err_mm=m["cop_err_mm"], ms=m["ms"]))

        for key, lbl in [("B4a", "B4a Lin-Tikhonov (Ma'19)"), ("B4b", "B4b Lin-Cone+L1 (Peng'24)"), ("ConeSQP", "**Ours: Nonlinear Cone-SQP**")]:
            d = acc[key]
            print(f"| {name:9s} | {lbl:28s} | {np.median(d['r']):7.2f} | {np.median(d['sp']):8.2f} | {np.median(d['pl']):5.1f} | {np.median(d['cop']):8.2f} | {np.median(d['ms']):5.1f} |")

    print("\n### Pooled Real Subset Medians (80 holds)\n")
    for key, lbl in [("B4a", "B4a Lin-Tikhonov (Ma'19)"), ("B4b", "B4b Lin-Cone+L1 (Peng'24)"), ("ConeSQP", "**Ours: Nonlinear Cone-SQP**")]:
        d = pooled[key]
        print(f"  {lbl:28s} | F-ratio={np.median(d['r']):.2f} | Spur={np.median(d['sp']):.2f} | Pull={np.median(d['pl']):.1f}% | CoP={np.median(d['cop']):.2f}mm | ms={np.median(d['ms']):.1f}")

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"\nSaved: {out_csv}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ramp", action="store_true")
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--rec", default=None)
    ap.add_argument("--data", default=BC.DEFAULT_DATA)
    ap.add_argument("--plate-data", default=os.path.join(HERE, "..", "results", "plate_data"))
    a = ap.parse_args()
    if a.ramp: run_ramp()
    if a.sim:  run_sim()
    if a.rec:  run_real(a)


if __name__ == "__main__":
    main()
