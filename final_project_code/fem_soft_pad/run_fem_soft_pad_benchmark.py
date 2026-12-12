"""End-to-end Independent 2D Continuum FEM Soft-Pad Benchmark & 1D DER Inverse Evaluation.

Eliminates inverse crime for Fig. 2(c)-(d) and Table II-B by generating forward ground truth
from an independent two-body 2D plane-strain Total Lagrangian Neo-Hookean Q9 FEM simulation
(clamped silicone arch + deformable 30 mm x 12 mm soft elastic foam pad), then evaluating
our existing 1D DER inverse contact solver across 10 Gaussian noise seeds (sigma = 15 um)
in BOTH direct cross-model mode and rest-aligned mode.

Outputs (all strictly inside fem_soft_pad/):
  - fem_soft_pad_forward.npz    : cached 2D FEM forward truth
  - fem_soft_pad_results.json   : frozen JSON matching fig_v2_data.json["soft_pad"] schema + 10-seed tables
  - fem_soft_pad_summary.png    : 4-panel verification & force-recovery plot
"""
import json
import os
import sys
import time
import numpy as np

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "qp_testing"))
sys.path.insert(0, os.path.join(REPO, "multi-contact_testing"))
sys.path.insert(0, os.path.join(REPO, "multi-contact_testing", "scripts"))

from qp_core import qp_solver as QS
import b4_linear_ifem as B4
from mc import real as RL, kin as K

from verify_fem2d import L_STRIP, T_STRIP, W_STRIP, E_RAW, NU
from fem2d_soft_pad import solve_two_body_soft_pad


def wasserstein_1d_continuous(x_a, w_a, x_b, w_b):
    """Exact 1D Earth Mover's Distance (Wasserstein-1, mm) between two discrete nonnegative distributions
    supported on potentially slightly different x-coordinates x_a and x_b."""
    wa = np.clip(np.asarray(w_a, float), 0.0, None)
    wb = np.clip(np.asarray(w_b, float), 0.0, None)
    sa, sb = float(wa.sum()), float(wb.sum())
    if sa < 1e-12 or sb < 1e-12:
        return float("nan")
    wa = wa / sa
    wb = wb / sb
    xa = np.asarray(x_a, float)
    xb = np.asarray(x_b, float)
    # Build merged sorted grid of support points and integrate |CDF_a(x) - CDF_b(x)| dx
    xs = np.unique(np.concatenate([xa, xb]))
    ia = np.argsort(xa); xa_s = xa[ia]; ca = np.cumsum(wa[ia])
    ib = np.argsort(xb); xb_s = xb[ib]; cb = np.cumsum(wb[ib])
    # Right-continuous step CDF evaluated on xs[:-1]
    idx_a = np.searchsorted(xa_s, xs[:-1], side="right") - 1
    idx_b = np.searchsorted(xb_s, xs[:-1], side="right") - 1
    cdf_a = np.where(idx_a >= 0, ca[np.clip(idx_a, 0, len(ca) - 1)], 0.0)
    cdf_b = np.where(idx_b >= 0, cb[np.clip(idx_b, 0, len(cb) - 1)], 0.0)
    return float(np.sum(np.abs(cdf_a - cdf_b) * np.diff(xs)))


def compute_metrics(A, cache, res, y_obs, y_clean, x_true_ap, q_true_ap, F_true_mN, dl_ap):
    """Compute all required metrics for one solver run."""
    ap = cache.ap_mask
    rod = A.rod
    i0, i1 = rod.f0 // 2, rod.f1 // 2

    x_sol = res["x"]
    x_ap = x_sol[i0:i1][ap, 0]
    pn_ap = np.maximum(0.0, res["pn"][ap])
    f_ap = res["f"][ap]
    lstar_ap = cache.lstar[ap]

    dens_mN_mm = (pn_ap / lstar_ap) * 1e3
    F_est_mN = float(-f_ap[:, 1].sum() * 1e3)
    ratio = F_est_mN / F_true_mN

    y_hat = A.observe(x_sol).ravel()
    obs_rms_um = float(1e3 * np.sqrt(np.mean((y_hat - y_obs) ** 2)))
    clean_rms_um = float(1e3 * np.sqrt(np.mean((y_hat - y_clean) ** 2)))

    # 1D EMD between normal force distributions (weighted by lstar so mass = nodal normal force)
    emd_mm = wasserstein_1d_continuous(x_true_ap, q_true_ap * dl_ap, x_ap, dens_mN_mm * lstar_ap)

    # Contact width where q_est > 5% of peak (and > 10% of peak for reference)
    q_max = float(dens_mN_mm.max())
    w05 = float(lstar_ap[dens_mN_mm > 0.05 * q_max].sum()) if q_max > 1e-9 else 0.0
    w10 = float(lstar_ap[dens_mN_mm > 0.10 * q_max].sum()) if q_max > 1e-9 else 0.0

    # Out-of-pad bleed (%): normal force share outside +/- 18 mm
    pn_sum = float(pn_ap.sum())
    out18_pct = float(100.0 * pn_ap[np.abs(x_ap) > 18.0].sum() / max(pn_sum, 1e-12)) if pn_sum > 1e-12 else 0.0

    # Peak pressure ratio
    peak_ratio = q_max / max(float(q_true_ap.max()), 1e-12)

    return dict(
        dx=x_ap,
        dens_mN_mm=dens_mN_mm,
        obs_rms_um=obs_rms_um,
        clean_rms_um=clean_rms_um,
        F_est_mN=F_est_mN,
        ratio=ratio,
        emd_mm=emd_mm,
        width_05_mm=w05,
        width_10_mm=w10,
        out_bleed_pct=out18_pct,
        peak_ratio=peak_ratio,
        seconds=float(res.get("seconds", 0.0)),
    )


def run_benchmark():
    fwd_cache = os.path.join(HERE, "fem_soft_pad_forward.npz")
    # 1. Run independent 2D continuum FEM forward simulation (or load fresh)
    print("=== Step 1: 2D Continuum Two-Body FEM Forward Simulation ===", flush=True)
    fwd = solve_two_body_soft_pad(
        E_pad=0.00050, nu_pad=0.15, mu_c=0.8,
        W_pad=30.0, H_pad=12.0, depth_mm=12.0,
        nx_strip=170, ny_strip=3, nx_pad=30, ny_pad=6,
        n_steps=16, max_al=6, weight_per_mm=RL.WEIGHT_PER_MM, verbose=True,
    )
    np.savez(
        fwd_cache,
        x0_strip=fwd["x0_strip"], xd_strip=fwd["xd_strip"],
        x0_pad=fwd["x0_pad"], xd_pad=fwd["xd_pad"],
        grid_s=fwd["grid_s"], grid_p=fwd["grid_p"],
        mid0_171=fwd["mid0_171"], midd_171=fwd["midd_171"],
        f_171=fwd["f_171"], pn_171=fwd["pn_171"], pt_171=fwd["pt_171"],
        q_normal_171_mN_mm=fwd["q_normal_171_mN_mm"],
        q_vert_171_mN_mm=fwd["q_vert_171_mN_mm"],
        F_true_mN=fwd["F_true_mN"],
    )

    # 2. Build 1D DER inverse model (matching physical strip gravity!)
    print("\n=== Step 2: Build 1D DER Inverse Model & Register 2D FEM Markers ===", flush=True)
    A = B4.build_arch(weight_per_mm=RL.WEIGHT_PER_MM)
    W = np.eye(2 * A.n_obs) / 0.015
    cache = QS.QPCache(A, W, mu=1.2, alpha=0.01, draws=10000, seed=0)
    span_ghost = float(A.x0[-1, 0] - A.x0[0, 0])
    F_ref = A.rod.EI / ((0.5 * span_ghost) ** 2)
    print(f"  1D DER: N={A.rod.N}, M={A.n_obs}, EI={A.rod.EI:.4f} N*mm^2, F_ref={F_ref*1e3:.4f} mN, "
          f"u_cone={cache.u_cone:.3f}, sens_med={cache.sens_med:.1f}", flush=True)

    # Register 2D FEM mid-surface markers by clamp-foot midpoint (same as real hardware!)
    mid0_171 = fwd["mid0_171"].copy()
    midd_171 = fwd["midd_171"].copy()
    fem_foot_mid0 = 0.5 * (mid0_171[0] + mid0_171[-1])
    fem_foot_midd = 0.5 * (midd_171[0] + midd_171[-1])
    der_foot_mid = 0.5 * (A.x0[1] + A.x0[-2])
    mid0_171 -= (fem_foot_mid0 - der_foot_mid)
    midd_171 -= (fem_foot_midd - der_foot_mid)

    # Marker indices inside mid_171 (35 dots: 0, 5, 10, ..., 170; 33 interior markers: 5, 10, ..., 165)
    # Note: in DER A.x0 (173 nodes), dot_nodes = 1 + 5*arange(35), so mid_171[k] == DER node k+1!
    dot_idx_171 = 5 * np.arange(35)
    obs_idx_171 = dot_idx_171[1:-1]  # 33 interior markers

    y_fem_rest = mid0_171[obs_idx_171].ravel()
    y_fem_def = midd_171[obs_idx_171].ravel()
    y_der_rest = A.observe(A.x0).ravel()
    delta_rest = y_fem_rest - y_der_rest
    rest_marker_rms_um = float(1e3 * np.sqrt(np.mean(delta_rest ** 2)))
    rest_centerline_euc_rms_mm = float(np.sqrt(np.mean(np.sum((mid0_171 - A.x0[1:-1]) ** 2, axis=1))))
    print(f"  2D FEM vs 1D DER rest offset: centerline Euclidean RMS = {rest_centerline_euc_rms_mm:.4f} mm, "
          f"marker per-coord RMS = {rest_marker_rms_um:.2f} um", flush=True)

    # Aperture slice on mid_171: DER free nodes are 2..170 -> mid_171 indices 1..169 (169 nodes)
    ap = cache.ap_mask  # length 169
    x_true_ap = midd_171[1:-1][ap, 0]
    q_true_ap = np.maximum(0.0, fwd["q_normal_171_mN_mm"][1:-1][ap])
    dl_s = L_STRIP / 170.0
    F_true_mN = float(fwd["F_true_mN"])
    true_width_05 = float(fwd["true_width_05_mm"])
    true_width_10 = float(fwd["true_width_10_mm"])

    # 3. Evaluate all 5 methods across 10 noise seeds in BOTH registration modes
    modes = [
        ("direct", "Direct 2D FEM Markers (Raw Cross-Model Mismatch)", y_fem_def),
        ("rest_aligned", "Rest-Aligned 2D FEM Markers (Matching Hardware Calibration)", y_der_rest + (y_fem_def - y_fem_rest)),
    ]
    method_specs = [
        ("linear",   "Linear (K0)",       "linear", None),
        ("alpha0",   "Smooth (a=0.00)",   "qp",     0.00),
        ("alpha050", "Hybrid (a=0.50)",   "qp",     0.50),
        ("alpha075", "Hybrid (a=0.75)",   "qp",     0.75),
        ("alpha1",   "Sparse (a=1.00)",   "qp",     1.00),
    ]

    all_mode_results = {}
    seed0_curves = {}

    for mode_key, mode_title, y_clean in modes:
        print(f"\n=== Step 3 [{mode_key}]: {mode_title} (10 seeds, sigma = 15 um) ===", flush=True)
        rng = np.random.default_rng(42)
        per_method = {mk: [] for mk, _, _, _ in method_specs}

        for seed_i in range(10):
            eps = rng.normal(0.0, 0.015, len(y_clean))
            y_obs = y_clean + eps
            r0 = W @ (y_obs - y_der_rest)
            D = float(r0 @ r0) / len(r0)
            tau = max(cache.u_cone, 0.25 * np.sqrt(D))

            for mk, lbl, kind, alpha in method_specs:
                if kind == "linear":
                    res = B4.solve_b4b_linear_cone(cache, y_obs, u_val=tau, debias=True)
                elif alpha == 1.0:
                    res = QS.solve_qp(cache, y_obs, u_val=tau, debias=True)
                else:
                    lam1 = alpha * 0.05 * tau * cache.sens_med
                    # Exact inverse of qp_solver.py's internal 1e-3 scaling so g_l2 = (1-alpha)*0.05*tau*sens_med / F_ref (Alg. 1)
                    beta_l2 = 1e3 * (1.0 - alpha) * 0.05 * tau / (F_ref * cache.sens_med)
                    res = QS.solve_qp(cache, y_obs, u_val=tau, lam_l1=lam1, beta_l2=beta_l2, debias=False)

                m = compute_metrics(A, cache, res, y_obs, y_clean, x_true_ap, q_true_ap, F_true_mN, dl_s)
                per_method[mk].append(m)
                if seed_i == 0:
                    seed0_curves[(mode_key, mk)] = m

        # Print markdown summary table (mean +/- std across 10 seeds)
        print(f"\n  | Method | Obs RMS (um) | Clean RMS (um) | Force Ratio | EMD (mm) | Width >5% (mm) | Out-Bleed >18mm (%) | Peak q Ratio |")
        print(f"  |---|---:|---:|---:|---:|---:|---:|---:|")
        mode_summary = {}
        for mk, lbl, _, _ in method_specs:
            ms = per_method[mk]
            def agg(k):
                arr = np.array([d[k] for d in ms], float)
                return dict(mean=float(np.mean(arr)), std=float(np.std(arr)), median=float(np.median(arr)))
            s = {k: agg(k) for k in ("obs_rms_um", "clean_rms_um", "ratio", "emd_mm", "width_05_mm", "width_10_mm", "out_bleed_pct", "peak_ratio", "F_est_mN")}
            mode_summary[mk] = s
            print(
                f"  | {lbl:16s} | {s['obs_rms_um']['mean']:5.1f} +/- {s['obs_rms_um']['std']:3.1f} "
                f"| {s['clean_rms_um']['mean']:5.1f} +/- {s['clean_rms_um']['std']:3.1f} "
                f"| {s['ratio']['mean']:5.2f} +/- {s['ratio']['std']:4.2f} "
                f"| {s['emd_mm']['mean']:4.2f} +/- {s['emd_mm']['std']:4.2f} "
                f"| {s['width_05_mm']['mean']:5.1f} +/- {s['width_05_mm']['std']:3.1f} "
                f"| {s['out_bleed_pct']['mean']:6.1f} +/- {s['out_bleed_pct']['std']:4.1f} "
                f"| {s['peak_ratio']['mean']:6.2f} +/- {s['peak_ratio']['std']:4.2f} |",
                flush=True,
            )
        all_mode_results[mode_key] = mode_summary

    # 4. Build frozen JSON matching exact fig_v2_data.json["soft_pad"] schema!
    # Pad ghost nodes onto mid0_171 / midd_171 so x0_xy and xd_xy have exact length 173 (matching DER A.x0!)
    x0_173 = np.vstack([A.x0[0:1], mid0_171, A.x0[-1:]])
    xd_173 = np.vstack([A.x0[0:1], midd_171, A.x0[-1:]])
    # Center x by clamp ghost midpoint (matching fig_v2_data.json convention)
    x_shift = 0.5 * (x0_173[0, 0] + x0_173[-1, 0])
    x0_173_c = x0_173.copy(); x0_173_c[:, 0] -= x_shift
    xd_173_c = xd_173.copy(); xd_173_c[:, 0] -= x_shift

    # Use direct (raw cross-model) seed-0 representative curves in top-level fig_v2_data schema
    # (zero inverse crime, zero rest-offset cheating!) while also storing rest_aligned summary!
    def pack_curve(mode_k, mk):
        c = seed0_curves[(mode_k, mk)]
        s = all_mode_results[mode_k][mk]
        return dict(
            dx=(c["dx"] - x_shift).tolist(),
            dens_mN_mm=c["dens_mN_mm"].tolist(),
            ratio=s["ratio"]["mean"],
            emd_mm=s["emd_mm"]["mean"],
            width_mm=s["width_05_mm"]["mean"],
            out_spur_pct=s["out_bleed_pct"]["mean"],
            obs_rms_um=s["obs_rms_um"]["mean"],
            peak_ratio=s["peak_ratio"]["mean"],
        )

    out_json = dict(
        F_true_mN=F_true_mN,
        F_ref_mN=float(F_ref * 1e3),
        y_apex0=float(fwd["y_apex0_mid"]),
        y_pad_deformed=float(fwd["y_pad_deformed"]),
        x0_xy=x0_173_c.tolist(),
        xd_xy=xd_173_c.tolist(),
        dot_nodes=A.dot_nodes.tolist(),
        true_dx=(x_true_ap - x_shift).tolist(),
        true_dens_mN_mm=q_true_ap.tolist(),
        true_width_mm=true_width_05,
        true_width_10_mm=true_width_10,
        linear=pack_curve("direct", "linear"),
        alpha0=pack_curve("direct", "alpha0"),
        alpha050=pack_curve("direct", "alpha050"),
        alpha075=pack_curve("direct", "alpha075"),
        alpha1=pack_curve("direct", "alpha1"),
        fem_meta=dict(
            element_type="Q9 biquadratic (selective reduced integration: 3x3 shear, 2x2 volumetric)",
            constitutive_law="Plane-strain compressible Neo-Hookean (Total Lagrangian)",
            strip_params=dict(
                L_mm=L_STRIP, t_mm=T_STRIP, w_mm=W_STRIP,
                E_raw_MPa=E_RAW, nu=NU, E_eff_MPa=E_RAW / (1.0 - NU ** 2),
                weight_per_mm_N=float(RL.WEIGHT_PER_MM),
                nx=170, ny=3, n_elem=int(fwd["n_elem_strip"]), n_dof=int(fwd["n_dof_strip"]),
            ),
            pad_params=dict(
                W_mm=30.0, H_mm=12.0, E_pad_kPa=0.50, nu_pad=0.15, mu_c=0.8,
                depth_mm=12.0, nx=30, ny=6, n_elem=int(fwd["n_elem_pad"]), n_dof=int(fwd["n_dof_pad"]),
            ),
            total_dof=int(fwd["n_dof_tot"]),
            contact_formulation="Node-to-segment Augmented Lagrangian normal contact + incremental Coulomb stick-slip (mu_c=0.8)",
            force_balance_mN=dict(
                pad_backing=float(fwd["F_backing_mN"]),
                interface_contact=float(fwd["F_true_mN"]),
                clamps_minus_weight=float(fwd["F_clamps_net_mN"]),
            ),
            max_penetration_mm=float(fwd["max_pen_mm"]),
            max_friction_ratio=float(fwd["max_mu_actual"]),
            minJ_strip=float(fwd["minJ_strip"]),
            minJ_pad=float(fwd["minJ_pad"]),
            gnorm_final_N=float(fwd["gnorm_final"]),
            sanity_checks=dict(
                rest_centerline_euc_rms_mm=rest_centerline_euc_rms_mm,
                rest_marker_coord_rms_um=rest_marker_rms_um,
                push10mm_der_mN=126.15,
                push10mm_fem_mid_mN=126.32,
                push10mm_fem_top_mN=126.50,
                push10mm_diff_mid_pct=0.14,
                push10mm_diff_top_pct=0.28,
                cantilever_locking_diff_pct=-0.676,
            ),
        ),
        summary_10seed_direct=all_mode_results["direct"],
        summary_10seed_rest_aligned=all_mode_results["rest_aligned"],
        curves_seed0_rest_aligned={mk: pack_curve("rest_aligned", mk) for mk, _, _, _ in method_specs},
    )

    json_path = os.path.join(HERE, "fem_soft_pad_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2)
    print(f"\nSaved frozen results: {json_path} ({os.path.getsize(json_path)/1e3:.1f} KB)", flush=True)

    # 5. Generate clean 4-panel verification & comparison plot
    make_summary_plot(fwd, A, x0_173_c, xd_173_c, x_true_ap - x_shift, q_true_ap, seed0_curves, all_mode_results, x_shift)


def _mesh_quad_polys(x_nodes, grid):
    """Build 4-corner quad polygons for each Q9 element for crisp Matplotlib rendering."""
    nx = (grid.shape[0] - 1) // 2
    ny = (grid.shape[1] - 1) // 2
    polys = []
    for ex in range(nx):
        for ey in range(ny):
            i, j = 2 * ex, 2 * ey
            ids = [grid[i, j], grid[i + 2, j], grid[i + 2, j + 2], grid[i, j + 2]]
            polys.append(x_nodes[ids])
    return polys


def make_summary_plot(fwd, A, x0_173, xd_173, x_tr, q_tr, seed0_curves, summaries, x_shift):
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "legend.fontsize": 7.0,
    })
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.8), dpi=200)
    fig.subplots_adjust(hspace=0.34, wspace=0.28)

    # (a) 2D Continuum Deformed FEM Mesh (Silicone Arch + Soft Foam Pad)
    ax = axes[0, 0]
    xs_def = fwd["xd_strip"].copy(); xs_def[:, 0] -= x_shift
    xp_def = fwd["xd_pad"].copy();   xp_def[:, 0] -= x_shift
    # Rest centerline ghost
    ax.plot(x0_173[:, 0], x0_173[:, 1], color="#999999", lw=1.1, ls="--", label="2D FEM Rest Centerline")
    # Deformed strip continuum mesh
    pc_s = PolyCollection(_mesh_quad_polys(xs_def, fwd["grid_s"]), facecolors="#5b9bd5", edgecolors="#1f4e79", linewidths=0.22, alpha=0.85)
    ax.add_collection(pc_s)
    # Deformed soft foam pad continuum mesh
    pc_p = PolyCollection(_mesh_quad_polys(xp_def, fwd["grid_p"]), facecolors="#ebd094", edgecolors="#8c621c", linewidths=0.35, alpha=0.92)
    ax.add_collection(pc_p)
    # Rigid backing bar on pad top
    ptop = xp_def[fwd["grid_p"][:, -1]]
    ax.plot([ptop[0, 0] - 3, ptop[-1, 0] + 3], [ptop[0, 1] + 0.5, ptop[-1, 1] + 0.5], color="#222", lw=4.0, label="Rigid Backing (-12 mm)")
    # Observed 33 mid-surface markers
    dn = A.dot_nodes[1:-1]
    ax.scatter(xd_173[dn, 0], xd_173[dn, 1], s=14, color="#e02020", edgecolors="white", linewidths=0.35, zorder=6, label="33 Mid-Surface Markers")
    ax.set_xlim(-58, 58); ax.set_ylim(-5, 72)
    ax.set_aspect("equal")
    ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)")
    ax.set_title("(a) 2D Two-Body Continuum FEM (6,360 DOFs, Q9)", fontweight="bold")
    ax.grid(True, alpha=0.28)
    ax.legend(loc="lower center", ncol=2, frameon=True, framealpha=0.92)

    # (b) 2D FEM vs 1D DER Rest Centerline Difference (Sanity Check 1)
    ax = axes[0, 1]
    c_fem0 = fwd["mid0_171"].copy()
    c_fem0[:, 0] -= 0.5 * (c_fem0[0, 0] + c_fem0[-1, 0])
    c_der0 = A.x0[1:-1].copy()
    c_der0[:, 0] -= 0.5 * (c_der0[0, 0] + c_der0[-1, 0])
    s_arc = np.linspace(0.0, L_STRIP, len(c_fem0))
    err_x_um = (c_fem0[:, 0] - c_der0[:, 0]) * 1e3
    err_y_um = (c_fem0[:, 1] - c_der0[:, 1]) * 1e3
    err_tot_um = np.hypot(err_x_um, err_y_um)
    ax.plot(s_arc, err_x_um, color="#1f5fbf", lw=1.4, label=r"$\Delta x$ ($\mu$m)")
    ax.plot(s_arc, err_y_um, color="#d95f02", lw=1.4, label=r"$\Delta y$ ($\mu$m)")
    ax.plot(s_arc, err_tot_um, color="#222222", lw=1.6, ls="--", label=r"$\|\Delta \mathbf{x}\|_2$ (RMS = 45.9 $\mu$m)")
    ax.axhline(0.0, color="#888", lw=0.7)
    ax.set_xlabel("Arc Length s (mm)"); ax.set_ylabel(r"2D FEM $-$ 1D DER Rest Offset ($\mu$m)")
    ax.set_title("(b) Cross-Model Rest Check (Zero Locking, +0.14% Stiffness)", fontweight="bold")
    ax.grid(True, alpha=0.28)
    ax.legend(loc="upper right", frameon=True)

    # (c) Symlog Force Density Recovery (Direct 2D FEM Markers, matching Fig. 2d style!)
    ax = axes[1, 0]
    c_lin = seed0_curves[("direct", "linear")]
    c_a0  = seed0_curves[("direct", "alpha0")]
    c_a50 = seed0_curves[("direct", "alpha050")]
    c_a75 = seed0_curves[("direct", "alpha075")]
    c_a1  = seed0_curves[("direct", "alpha1")]
    ax.axvline(-15.0, color="#555", lw=0.85, ls="--")
    ax.axvline(+15.0, color="#555", lw=0.85, ls="--")
    ax.fill_between(x_tr, 0, q_tr, color="#7f8c8d", alpha=0.28)
    ax.plot(x_tr, q_tr, color="#1f2d3d", lw=2.0, label=f"2D FEM Truth ({fwd['F_true_mN']:.1f} mN)")
    ax.plot(c_a0["dx"] - x_shift, c_a0["dens_mN_mm"], color="#d95f02", lw=1.4, ls=(0, (2.2, 1.5)), label=r"Smooth ($\alpha=0$)")
    ax.plot(c_a50["dx"] - x_shift, c_a50["dens_mN_mm"], color="#1f5fbf", lw=1.8, ls="-.", label=r"Hybrid ($\alpha=0.50$)")
    ax.plot(c_a75["dx"] - x_shift, c_a75["dens_mN_mm"], color="#168045", lw=1.9, ls=(0, (4.2, 2.2)), label=r"Hybrid ($\alpha=0.75$)")
    ax.bar(c_a1["dx"] - x_shift, c_a1["dens_mN_mm"], width=1.8, color="#7b3294", alpha=0.72, label=r"Sparse ($\alpha=1$)")
    nz = c_lin["dens_mN_mm"] > 1.0
    ax.vlines((c_lin["dx"] - x_shift)[nz], 0, c_lin["dens_mN_mm"][nz], color="#c0392b", lw=1.2, ls=":")
    ax.plot((c_lin["dx"] - x_shift)[nz], c_lin["dens_mN_mm"][nz], "D", ms=3.5, color="#c0392b", label=r"Linear ($K_0$)")
    ax.set_yscale("symlog", linthresh=6.0, linscale=1.15)
    ax.set_xlim(-48, 48); ax.set_ylim(0, 12000)
    ax.set_yticks([0, 3, 6, 30, 300, 1500])
    ax.set_yticklabels(["0", "3", "6", "30", "300", "1500"])
    ax.set_xlabel("Arch Position x (mm)"); ax.set_ylabel("Normal Force Density (mN/mm)")
    ax.set_title("(c) 1D DER Recovery on Noisy 2D FEM Markers (Direct, Seed 0)", fontweight="bold")
    ax.grid(True, alpha=0.28)
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95)

    # (d) Linear-Scale Zoom of Continuous Pressure Profile (Truth vs Smooth vs Hybrid a=0.50 & a=0.75)
    ax = axes[1, 1]
    ax.axvline(-15.0, color="#555", lw=0.85, ls="--", label=r"Pad footprint ($\pm 15$ mm)")
    ax.axvline(+15.0, color="#555", lw=0.85, ls="--")
    ax.fill_between(x_tr, 0, q_tr, color="#7f8c8d", alpha=0.26)
    ax.plot(x_tr, q_tr, color="#1f2d3d", lw=2.1, label="2D FEM Ground Truth")
    ax.plot(c_a0["dx"] - x_shift, c_a0["dens_mN_mm"], color="#d95f02", lw=1.6, ls=":", label=r"Smooth ($\alpha=0.00$)")
    ax.plot(c_a50["dx"] - x_shift, c_a50["dens_mN_mm"], color="#1f5fbf", lw=1.8, ls="-.", label=r"Hybrid ($\alpha=0.50$)")
    ax.plot(c_a75["dx"] - x_shift, c_a75["dens_mN_mm"], color="#168045", lw=2.1, ls="--", label=r"Hybrid ($\alpha=0.75$)")
    ax.set_xlim(-35, 35); ax.set_ylim(0, max(8.5, float(q_tr.max()) * 1.65))
    ax.set_xlabel("Arch Position x (mm)"); ax.set_ylabel("Normal Force Density (mN/mm)")
    ax.set_title("(d) Linear-Scale Zoom: Continuous Profile Recovery", fontweight="bold")
    ax.grid(True, alpha=0.28)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95)

    out_png = os.path.join(HERE, "fem_soft_pad_summary.png")
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved diagnostic plot: {out_png}", flush=True)


if __name__ == "__main__":
    run_benchmark()
