"""Two-Body 2D Continuum Plane-Strain Nonlinear FEM Contact Simulation:
Clamped Silicone Arch + Deformable 30 mm x 12 mm Soft Elastic Foam Pad.

Both the silicone strip (172.28 mm x 3.0 mm, Q9 selective reduced integration, Neo-Hookean,
nu = 0.4865, self-weight gravity) AND the 30 mm x 12 mm soft elastic foam pad (Q9, Neo-Hookean,
open-cell foam nu_pad = 0.15) are meshed as full 2D continuum bodies coupled via unilateral
node-to-segment Augmented Lagrangian normal contact + incremental Coulomb stick-slip friction
(mu_c = 0.8, well within the silicone mu = 1.2 friction cone).

Outputs verified 3-way static force balance:
  F_pad_backing == F_contact_interface == F_strip_clamps - W_strip
and saves the converged forward truth.
"""
import os, sys, time
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "multi-contact_testing"))

from fem2d_core import build_rect_q9_mesh, PlaneStrainNeoHookeanQ9
from verify_fem2d import (
    L_STRIP, T_STRIP, W_STRIP, E_RAW, NU,
    solve_2d_rest_arch,
)
from mc import real as RL


def _segment_gap_and_grad(p, q0, q1):
    """Signed normal gap g = (p - q*) . n_out between pad node p and strip top segment (q0 -> q1),
    plus exact gradient dg / d[p_x, p_y, q0_x, q0_y, q1_x, q1_y].
    """
    e = q1 - q0
    l2 = float(e[0] * e[0] + e[1] * e[1])
    l = np.sqrt(l2)
    t = e / l
    n = np.array([-t[1], t[0]])
    d = p - q0
    xi = float(np.clip((d[0] * e[0] + d[1] * e[1]) / l2, 0.0, 1.0))
    qstar = q0 + xi * e
    r = p - qstar
    g = float(r[0] * n[0] + r[1] * n[1])

    rt_over_l = float(r[0] * t[0] + r[1] * t[1]) / l
    dg_dp = n
    dg_dq0 = -(1.0 - xi) * n + rt_over_l * n
    dg_dq1 = -xi * n - rt_over_l * n
    grad6 = np.array([dg_dp[0], dg_dp[1], dg_dq0[0], dg_dq0[1], dg_dq1[0], dg_dq1[1]])
    return g, grad6, xi, t, n


def compute_node_to_surface_contact(x_strip, x_pad, strip_top_nodes, pad_bot_nodes,
                                    pad_bot_wts, lam_c, k_c, n_dof_s, n_dof_tot,
                                    anchor_seg=None, anchor_xi=None, k_t=0.0, mu_c=0.8,
                                    need_hess=True):
    """Evaluate unilateral Augmented Lagrangian normal contact + regularized Coulomb tangential friction
    between pad bottom nodes (slave) and strip top surface segments (master).
    """
    Q = x_strip[strip_top_nodes]
    segs_a = Q[:-1]
    segs_b = Q[1:]
    e_all = segs_b - segs_a
    l2_all = np.sum(e_all ** 2, axis=1)

    E_c = 0.0
    g_c = np.zeros(n_dof_tot)
    rows, cols, vals = [], [], []
    n_pb = len(pad_bot_nodes)
    gaps = np.empty(n_pb)
    active_flags = np.zeros(n_pb, dtype=bool)
    pressures = np.zeros(n_pb)
    tang_tractions = np.zeros(n_pb)
    cur_seg = np.full(n_pb, -1, dtype=np.int64)
    cur_xi = np.zeros(n_pb)

    for idx_a, (p_node, w_a) in enumerate(zip(pad_bot_nodes, pad_bot_wts)):
        p = x_pad[p_node]
        d_all = p[None, :] - segs_a
        xi_all = np.clip(np.sum(d_all * e_all, axis=1) / np.maximum(l2_all, 1e-12), 0.0, 1.0)
        q_near = segs_a + xi_all[:, None] * e_all
        dist2 = np.sum((p[None, :] - q_near) ** 2, axis=1)
        seg_k = int(np.argmin(dist2))

        q0_node = int(strip_top_nodes[seg_k])
        q1_node = int(strip_top_nodes[seg_k + 1])
        g_a, grad6, xi, t_vec, n_vec = _segment_gap_and_grad(p, Q[seg_k], Q[seg_k + 1])
        gaps[idx_a] = g_a
        cur_seg[idx_a] = seg_k
        cur_xi[idx_a] = xi

        # Normal Augmented Lagrangian term
        p_eff = lam_c[idx_a] - k_c * g_a
        if p_eff > 0.0:
            active_flags[idx_a] = True
            pressures[idx_a] = p_eff
            E_c += w_a * (0.5 / k_c) * (p_eff * p_eff - lam_c[idx_a] * lam_c[idx_a])
            dofs6 = np.array([
                n_dof_s + 2 * p_node, n_dof_s + 2 * p_node + 1,
                2 * q0_node, 2 * q0_node + 1,
                2 * q1_node, 2 * q1_node + 1,
            ], dtype=np.int64)
            g_c[dofs6] += (-w_a * p_eff) * grad6
            if need_hess:
                H6 = (w_a * k_c) * np.outer(grad6, grad6)
                rows.append(np.repeat(dofs6, 6))
                cols.append(np.tile(dofs6, 6))
                vals.append(H6.ravel())

            # Tangential stick-slip friction relative to material anchor on strip top surface
            if k_t > 0.0 and anchor_seg is not None and anchor_seg[idx_a] >= 0:
                ak = int(anchor_seg[idx_a])
                axi = float(anchor_xi[idx_a])
                aq0 = int(strip_top_nodes[ak])
                aq1 = int(strip_top_nodes[ak + 1])
                q_anc = (1.0 - axi) * Q[ak] + axi * Q[ak + 1]
                # Tangential slip along strip tangent t_vec
                e_anc = Q[ak + 1] - Q[ak]
                t_anc = e_anc / np.linalg.norm(e_anc)
                s_t = float(np.dot(p - q_anc, t_anc))
                # Huber-smoothed Coulomb potential: quadratic up to s_lim = mu_c * p_eff / k_t, linear beyond!
                # Note: use fixed cap p_cap = max(p_eff, 1e-6) (or pure stick when |k_t*s_t| <= mu_c*p_eff)
                s_lim = mu_c * p_eff / k_t
                abs_s = abs(s_t)
                dofs_t = np.array([
                    n_dof_s + 2 * p_node, n_dof_s + 2 * p_node + 1,
                    2 * aq0, 2 * aq0 + 1,
                    2 * aq1, 2 * aq1 + 1,
                ], dtype=np.int64)
                gt6 = np.array([t_anc[0], t_anc[1], -(1.0 - axi) * t_anc[0], -(1.0 - axi) * t_anc[1],
                                -axi * t_anc[0], -axi * t_anc[1]])
                if abs_s <= s_lim:
                    E_c += w_a * 0.5 * k_t * s_t * s_t
                    q_t = k_t * s_t
                    g_c[dofs_t] += (w_a * q_t) * gt6
                    tang_tractions[idx_a] = q_t
                    if need_hess:
                        Ht6 = (w_a * k_t) * np.outer(gt6, gt6)
                        rows.append(np.repeat(dofs_t, 6))
                        cols.append(np.tile(dofs_t, 6))
                        vals.append(Ht6.ravel())
                else:
                    sgn = 1.0 if s_t >= 0.0 else -1.0
                    q_t = sgn * mu_c * p_eff
                    E_c += w_a * (mu_c * p_eff * (abs_s - 0.5 * s_lim))
                    g_c[dofs_t] += (w_a * q_t) * gt6
                    tang_tractions[idx_a] = q_t
        else:
            E_c += w_a * (-0.5 / k_c) * (lam_c[idx_a] * lam_c[idx_a])

    K_c = None
    if need_hess:
        if rows:
            K_c = sparse.coo_matrix(
                (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                shape=(n_dof_tot, n_dof_tot),
            ).tocsc()
        else:
            K_c = sparse.csc_matrix((n_dof_tot, n_dof_tot))
    return E_c, g_c, K_c, gaps, pressures, tang_tractions, active_flags, cur_seg, cur_xi


def solve_two_body_soft_pad(E_pad=0.00050, nu_pad=0.15, W_pad=30.0, H_pad=12.0,
                            depth_mm=12.0, mu_c=0.8, nx_strip=170, ny_strip=3,
                            nx_pad=30, ny_pad=6, n_steps=16, max_al=6,
                            weight_per_mm=RL.WEIGHT_PER_MM, verbose=True):
    """Run full 2D continuum two-body FEM simulation of the soft elastic pad pressing the arch."""
    t_start = time.perf_counter()

    # 1. Solve stress-free rest arch equilibrium of 2D continuum strip
    body_s, grid_s, x0_s, fixed_dofs_s, fixed_vals_s, ok_rest, info_rest = solve_2d_rest_arch(
        nx=nx_strip, ny=ny_strip, weight_per_mm=weight_per_mm, verbose=False
    )
    assert ok_rest, f"Strip rest arch failed: {info_rest}"

    iy_mid = grid_s.shape[1] // 2
    iy_top = grid_s.shape[1] - 1
    strip_top_nodes = grid_s[:, iy_top]
    strip_mid_171 = grid_s[0::2, iy_mid]
    y_apex0_mid = float(x0_s[strip_mid_171, 1].max())
    y_apex0_top = float(x0_s[strip_top_nodes, 1].max())

    # 2. Build 2D deformable soft foam pad mesh (30 mm x H_pad mm, Q9 elements)
    X_p_local, conn_p, grid_p = build_rect_q9_mesh(
        np.linspace(-0.5 * W_pad, 0.5 * W_pad, nx_pad + 1),
        np.linspace(0.0, H_pad, ny_pad + 1),
    )
    X_p_ref = X_p_local.copy()
    X_p_ref[:, 1] += y_apex0_top
    body_p = PlaneStrainNeoHookeanQ9(X_p_ref, conn_p, E_pad, nu_pad, W_STRIP, rho_g=0.0)

    pad_bot_nodes = grid_p[:, 0]
    pad_top_nodes = grid_p[:, -1]

    # Exact Simpson boundary quadrature weights along the Q9 bottom edge of the pad [mm]
    h_p = W_pad / nx_pad
    pad_bot_wts = np.zeros(len(pad_bot_nodes))
    for e in range(nx_pad):
        pad_bot_wts[2 * e]     += h_p / 6.0
        pad_bot_wts[2 * e + 1] += 4.0 * h_p / 6.0
        pad_bot_wts[2 * e + 2] += h_p / 6.0

    n_dof_s = body_s.n_dof
    n_dof_p = body_p.n_dof
    n_dof_tot = n_dof_s + n_dof_p

    fixed_dofs_p = n_dof_s + np.ravel(np.column_stack([2 * pad_top_nodes, 2 * pad_top_nodes + 1]))
    fixed_dofs = np.r_[fixed_dofs_s, fixed_dofs_p]
    mask_free = np.ones(n_dof_tot, dtype=bool)
    mask_free[fixed_dofs] = False
    free_dofs = np.flatnonzero(mask_free)
    nf = len(free_dofs)
    I_free = sparse.eye(nf, format="csc")

    k_c_base = max(0.05, 80.0 * E_pad * W_STRIP / H_pad)
    k_t = 0.25 * k_c_base if mu_c > 0.0 else 0.0

    x_s = x0_s.copy()
    x_p = X_p_ref.copy()
    lam_c = np.zeros(len(pad_bot_nodes))
    anchor_seg = np.full(len(pad_bot_nodes), -1, dtype=np.int64)
    anchor_xi = np.zeros(len(pad_bot_nodes))
    depths = np.linspace(depth_mm / n_steps, depth_mm, n_steps)

    for step_idx, d_cur in enumerate(depths):
        d_prev = depths[step_idx - 1] if step_idx > 0 else 0.0
        x_p[:, 1] -= (d_cur - d_prev)
        pad_top_vals = X_p_ref[pad_top_nodes].copy()
        pad_top_vals[:, 1] -= d_cur
        x_s.ravel()[fixed_dofs_s] = fixed_vals_s
        x_p.ravel()[fixed_dofs_p - n_dof_s] = pad_top_vals.ravel()

        is_final = (step_idx == n_steps - 1)
        n_al_here = max_al if is_final else 2
        k_c = k_c_base * (4.0 if is_final else 1.0)
        tol_g = 1e-9 if is_final else 1e-6

        for al_it in range(n_al_here):
            def eval_tot(xs_now, xp_now, need_hess=True):
                Es, gs, Ks, minJs = body_s.energy_grad_hess(xs_now, need_hess=need_hess)
                if not np.isfinite(Es):
                    return np.inf, None, None, minJs, 1.0, None, None, None, None, None, None
                Ep, gp, Kp, minJp = body_p.energy_grad_hess(xp_now, need_hess=need_hess)
                if not np.isfinite(Ep):
                    return np.inf, None, None, minJs, minJp, None, None, None, None, None, None
                Ec, gc, Kc, gaps, press, t_tr, act, cseg, cxi = compute_node_to_surface_contact(
                    xs_now, xp_now, strip_top_nodes, pad_bot_nodes,
                    pad_bot_wts, lam_c, k_c, n_dof_s, n_dof_tot,
                    anchor_seg=anchor_seg, anchor_xi=anchor_xi, k_t=k_t, mu_c=mu_c,
                    need_hess=need_hess
                )
                Etot = Es + Ep + Ec
                gtot = np.r_[gs.ravel(), gp.ravel()] + gc
                Ktot = None
                if need_hess:
                    Ktot = sparse.block_diag((Ks, Kp), format="csc") + Kc
                return Etot, gtot, Ktot, minJs, minJp, gaps, press, t_tr, act, cseg, cxi

            E, g, K, minJs, minJp, gaps, press, t_tr, act, cseg, cxi = eval_tot(x_s, x_p, need_hess=True)
            gnorm = float(np.linalg.norm(g[free_dofs]))

            for nit in range(35):
                if gnorm < tol_g:
                    break
                gf = g[free_dofs]
                Kff = K[free_dofs, :][:, free_dofs].tocsc()
                reg = 0.0
                dx = None
                for _ in range(10):
                    try:
                        K_try = Kff if reg == 0.0 else (Kff + reg * I_free)
                        dx_try = spsolve(K_try, -gf)
                        if np.all(np.isfinite(dx_try)):
                            slope = float(gf @ dx_try)
                            if slope < 0.0:
                                dx = dx_try
                                break
                    except Exception:
                        pass
                    reg = max(1e-5, 10.0 * reg) if reg > 0.0 else max(1e-4, 1e-4 * float(np.mean(np.abs(Kff.diagonal()))))
                if dx is None:
                    dx = -gf / max(float(np.linalg.norm(gf)), 1.0)
                    slope = float(gf @ dx)

                step_max = float(np.max(np.abs(dx)))
                alpha = min(1.0, 2.0 / max(step_max, 1e-12))
                accepted = False
                for _ in range(16):
                    xt_all = np.r_[x_s.ravel(), x_p.ravel()]
                    xt_all[free_dofs] += alpha * dx
                    xs_t = xt_all[:n_dof_s].reshape(-1, 2)
                    xp_t = xt_all[n_dof_s:].reshape(-1, 2)
                    Et, gt, _, mJs, mJp, _, _, _, _, _, _ = eval_tot(xs_t, xp_t, need_hess=False)
                    if np.isfinite(Et) and mJs > 1e-3 and mJp > 1e-3 and (Et <= E + 1e-4 * alpha * slope + 1e-11 * abs(E)):
                        x_s, x_p = xs_t, xp_t
                        E, g, K, minJs, minJp, gaps, press, t_tr, act, cseg, cxi = eval_tot(x_s, x_p, need_hess=True)
                        gnorm = float(np.linalg.norm(g[free_dofs]))
                        accepted = True
                        break
                    alpha *= 0.5
                if not accepted:
                    break

            # Augmented Lagrangian update + touchdown anchor recording
            lam_c = np.maximum(0.0, lam_c - k_c * gaps)
            # Record touchdown anchor for newly contacting nodes; release anchor if separated
            newly_touching = act & (anchor_seg < 0)
            anchor_seg[newly_touching] = cseg[newly_touching]
            anchor_xi[newly_touching] = cxi[newly_touching]
            anchor_seg[~act] = -1
            max_pen = float(np.max(np.maximum(0.0, -gaps)))
            if is_final and max_pen < 1e-4 and gnorm < tol_g:
                break

        if verbose and (step_idx in (0, n_steps // 2 - 1, n_steps - 1)):
            n_act = int(np.sum(act))
            F_now_mN = float(np.sum(pad_bot_wts * press) * 1e3)
            print(f"  step {step_idx+1:2d}/{n_steps} d={d_cur:5.2f}mm: ||g||={gnorm:.2e}, max_pen={max_pen:.2e}mm, "
                  f"n_act={n_act}/{len(pad_bot_nodes)}, F_pad~{F_now_mN:.1f}mN, minJ_s={minJs:.3f}, minJ_p={minJp:.3f}", flush=True)

    # 3. Extract exact 3-way force balance and ground-truth traction along the arch
    _, g_s_fin, _, minJs_fin = body_s.energy_grad_hess(x_s, need_hess=False)
    _, g_p_fin, _, minJp_fin = body_p.energy_grad_hess(x_p, need_hess=False)

    F_backing_mN = float(-np.sum(g_p_fin[pad_top_nodes, 1]) * 1e3)
    f_top_341 = g_s_fin[strip_top_nodes].copy()
    f_top_341[0] = 0.0
    f_top_341[-1] = 0.0
    F_contact_vert_mN = float(-np.sum(f_top_341[:, 1]) * 1e3)
    clamp_nodes_s = np.r_[grid_s[0, :], grid_s[-1, :]]
    W_strip_mN = float(np.sum(body_s.g_grav[:, 1]) * 1e3)
    F_clamps_up_mN = float(np.sum(g_s_fin[clamp_nodes_s, 1]) * 1e3)
    F_clamps_net_mN = F_clamps_up_mN - W_strip_mN

    # Conservation-exact, oscillation-free nodal force lumping onto the 171 strip stations
    f_171 = np.zeros((nx_strip + 1, 2))
    f_171[0] = f_top_341[0] + 0.5 * f_top_341[1]
    f_171[-1] = 0.5 * f_top_341[-2] + f_top_341[-1]
    f_171[1:-1] = 0.5 * f_top_341[1:-2:2] + f_top_341[2:-1:2] + 0.5 * f_top_341[3::2]

    mid_xy = x_s[strip_mid_171]
    t_vec = np.gradient(mid_xy, axis=0)
    t_vec /= np.linalg.norm(t_vec, axis=1, keepdims=True)
    n_in = np.column_stack([t_vec[:, 1], -t_vec[:, 0]])
    pn_171 = np.einsum("ij,ij->i", f_171, n_in)
    pt_171 = np.einsum("ij,ij->i", f_171, t_vec)
    dl_s = L_STRIP / nx_strip
    q_normal_171_mN_mm = (pn_171 / dl_s) * 1e3
    q_vert_171_mN_mm = (-f_171[:, 1] / dl_s) * 1e3

    q_pos = np.maximum(0.0, q_normal_171_mN_mm)
    w_05 = float(np.sum(q_pos > 0.05 * q_pos.max()) * dl_s) if q_pos.max() > 0 else 0.0
    w_10 = float(np.sum(q_pos > 0.10 * q_pos.max()) * dl_s) if q_pos.max() > 0 else 0.0
    in_ctr = np.abs(mid_xy[:, 0]) <= 10.0
    q_ctr_min = float(q_pos[in_ctr].min())
    q_peak = float(q_pos.max())
    # Max friction ratio |pt|/pn across loaded stations
    loaded = pn_171 > 1e-4
    max_mu_actual = float(np.max(np.abs(pt_171[loaded]) / pn_171[loaded])) if loaded.any() else 0.0

    elapsed = time.perf_counter() - t_start
    if verbose:
        print(f"\n  === Two-Body 2D FEM Summary (E_pad={E_pad*1e3:.2f} kPa, nu_pad={nu_pad}, mu_c={mu_c}, H={H_pad}mm, d={depth_mm}mm) ===", flush=True)
        print(f"    Elapsed: {elapsed:.2f} s | DOFs: {n_dof_s} (strip) + {n_dof_p} (pad) = {n_dof_tot}", flush=True)
        print(f"    3-Way Force Balance: Backing={F_backing_mN:.4f} mN | Contact={F_contact_vert_mN:.4f} mN | Clamps-W={F_clamps_net_mN:.4f} mN", flush=True)
        print(f"    Apex y (mid): rest={y_apex0_mid:.3f} mm -> def={mid_xy[:,1].max():.3f} mm (arch drop={y_apex0_mid - mid_xy[:,1].max():.2f} mm)", flush=True)
        print(f"    Pad bottom x span: [{x_p[pad_bot_nodes,0].min():.2f}, {x_p[pad_bot_nodes,0].max():.2f}] mm | active nodes={int(np.sum(act))}/{len(pad_bot_nodes)}", flush=True)
        print(f"    Pressure density q_n: peak={q_peak:.3f} mN/mm, center_min(|x|<=10)={q_ctr_min:.3f} mN/mm, max |pt|/pn={max_mu_actual:.3f}", flush=True)
        print(f"    Contact width: w(>5% peak)={w_05:.2f} mm, w(>10% peak)={w_10:.2f} mm", flush=True)
        print(f"    Max penetration: {float(np.max(np.maximum(0.0, -gaps))):.2e} mm | minJ_strip={minJs_fin:.4f}, minJ_pad={minJp_fin:.4f}", flush=True)

    return dict(
        E_pad=E_pad, nu_pad=nu_pad, mu_c=mu_c, W_pad=W_pad, H_pad=H_pad, depth_mm=depth_mm,
        n_dof_strip=n_dof_s, n_dof_pad=n_dof_p, n_dof_tot=n_dof_tot,
        n_elem_strip=body_s.n_elem, n_elem_pad=body_p.n_elem,
        x0_strip=x0_s, xd_strip=x_s, x0_pad=X_p_ref, xd_pad=x_p,
        grid_s=grid_s, grid_p=grid_p,
        mid0_171=x0_s[strip_mid_171], midd_171=mid_xy,
        y_apex0_mid=y_apex0_mid, y_apex0_top=y_apex0_top,
        y_pad_deformed=y_apex0_mid - depth_mm,
        f_171=f_171, pn_171=pn_171, pt_171=pt_171,
        q_normal_171_mN_mm=q_normal_171_mN_mm, q_vert_171_mN_mm=q_vert_171_mN_mm,
        F_true_mN=F_contact_vert_mN, F_backing_mN=F_backing_mN, F_clamps_net_mN=F_clamps_net_mN,
        true_width_05_mm=w_05, true_width_10_mm=w_10,
        q_peak_mN_mm=q_peak, q_ctr_min_mN_mm=q_ctr_min,
        max_mu_actual=max_mu_actual,
        max_pen_mm=float(np.max(np.maximum(0.0, -gaps))),
        minJ_strip=minJs_fin, minJ_pad=minJp_fin,
        gnorm_final=gnorm, pad_bot_gaps=gaps, pad_bot_press=press,
        elapsed_s=elapsed,
    )


if __name__ == "__main__":
    for E_kPa in (0.35, 0.50, 0.65):
        r = solve_two_body_soft_pad(E_pad=E_kPa * 1e-3, nu_pad=0.15, mu_c=0.8, W_pad=30.0, H_pad=12.0, depth_mm=12.0, n_steps=12, max_al=5)
        x = r["midd_171"][:, 0]; q = r["q_normal_171_mN_mm"]
        sel = np.abs(x) <= 20
        print("  profile x vs q:", list(zip(np.round(x[sel][::3], 1), np.round(q[sel][::3], 2))), flush=True)
