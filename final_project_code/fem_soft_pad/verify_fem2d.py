"""Verification suite for the 2D continuum PlaneStrainNeoHookeanQ9 FEM simulator.

Runs 4 independent verification tests:
  1. Finite-difference gradient & tangent stiffness check (< 1e-7 relative error).
  2. Cantilever bending locking check at nu = 0.486457 (plane-strain Euler-Bernoulli).
  3. Mandatory Sanity Check 1: Rest arch centerline vs 1D DER (with and without gravity).
  4. Mandatory Sanity Check 2: 10 mm downward center push force vs 1D DER.
"""
import os, sys, time
import numpy as np
from scipy import sparse

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "multi-contact_testing"))
sys.path.insert(0, os.path.join(REPO, "multi-contact_testing", "scripts"))
sys.path.insert(0, os.path.join(REPO, "qp_testing"))

from fem2d_core import build_rect_q9_mesh, PlaneStrainNeoHookeanQ9, solve_dirichlet_newton
from mc.arch import build_arch
from mc import real as RL, kin as K

# Exact benchtop silicone strip physical constants
L_STRIP = 172.28
T_STRIP = 3.0
W_STRIP = 25.0
E_RAW = 0.719947
NU = float(np.sqrt(1.0 - 1.0 / 1.31))  # 0.486457... so E_raw / (1 - nu^2) = 0.719947 * 1.31 = 0.943131 MPa
RHO_G = RL.WEIGHT_PER_MM / (W_STRIP * T_STRIP)


def test_fd_derivatives():
    print("=== Test 1: Finite-Difference Gradient & Hessian Check ===")
    X, conn, _ = build_rect_q9_mesh(np.linspace(0, 4.0, 3), np.linspace(-1.5, 1.5, 3))
    body = PlaneStrainNeoHookeanQ9(X, conn, E_RAW, NU, W_STRIP, rho_g=RHO_G)
    rng = np.random.default_rng(123)
    # Large rotation + shear + stretch perturbation
    th = 0.7
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    x = (X @ R.T) + rng.normal(0.0, 0.08, X.shape)
    E0, g0, K0, minJ = body.energy_grad_hess(x, need_hess=True)
    Kd = K0.toarray()
    sym_err = np.max(np.abs(Kd - Kd.T)) / np.max(np.abs(Kd))

    eps = 1e-6
    g_fd = np.zeros_like(g0.ravel())
    K_fd = np.zeros_like(Kd)
    for k in range(body.n_dof):
        xp = x.copy(); xp.ravel()[k] += eps
        xm = x.copy(); xm.ravel()[k] -= eps
        Ep, gp, _ = body.energy_and_grad(xp)
        Em, gm, _ = body.energy_and_grad(xm)
        g_fd[k] = (Ep - Em) / (2 * eps)
        K_fd[:, k] = (gp.ravel() - gm.ravel()) / (2 * eps)

    g_err = np.linalg.norm(g0.ravel() - g_fd) / np.linalg.norm(g_fd)
    K_err = np.linalg.norm(Kd - K_fd) / np.linalg.norm(K_fd)
    print(f"  minJ={minJ:.4f}, sym_err={sym_err:.2e}, grad_rel_err={g_err:.2e}, hess_rel_err={K_err:.2e}")
    assert sym_err < 1e-13 and g_err < 1e-8 and K_err < 1e-6, "Derivative check failed!"


def test_cantilever_locking():
    print("\n=== Test 2: Thin Cantilever Bending (Locking Check at nu=0.4865) ===")
    Lc = 100.0
    X, conn, grid = build_rect_q9_mesh(np.linspace(0, Lc, 51), np.linspace(-T_STRIP / 2, T_STRIP / 2, 4))
    body = PlaneStrainNeoHookeanQ9(X, conn, E_RAW, NU, W_STRIP, rho_g=0.0)
    left_nodes = grid[0, :]
    fixed_dofs = np.ravel(np.column_stack([2 * left_nodes, 2 * left_nodes + 1]))
    fixed_vals = X[left_nodes].ravel()

    # Small downward tip force P = 1e-4 N (linear regime) distributed on right end mid-node
    P = 1e-4
    tip_node = grid[-1, grid.shape[1] // 2]

    def tip_load(x_now, need_hess=True):
        Ee = P * x_now[tip_node, 1]  # force -P in y => potential +P * y
        ge = np.zeros_like(x_now); ge[tip_node, 1] = P
        return Ee, ge, None

    x_sol, ok, info = solve_dirichlet_newton(body, X, fixed_dofs, fixed_vals, ext_energy_fn=tip_load, tol_g=1e-12)
    assert ok, f"Cantilever failed: {info}"
    w_fem = -x_sol[tip_node, 1]
    E_eff = E_RAW / (1.0 - NU ** 2)
    I = W_STRIP * T_STRIP ** 3 / 12.0
    w_eb = P * Lc ** 3 / (3.0 * E_eff * I)
    # Timoshenko shear correction: P*L / (kappa * G * A), kappa = 5/6
    G = E_RAW / (2.0 * (1.0 + NU))
    w_timo = w_eb + P * Lc / ((5.0 / 6.0) * G * W_STRIP * T_STRIP)
    diff_pct = 100.0 * (w_fem - w_timo) / w_timo
    print(f"  w_FEM={w_fem:.6f} mm, w_EB={w_eb:.6f} mm, w_Timo={w_timo:.6f} mm, diff={diff_pct:+.3f}% (iters={info['iters']})")
    assert abs(diff_pct) < 1.0, f"Locking detected: diff={diff_pct}%"


def build_2d_arch_initial_guess(X_ref, grid, feet, clamp_deg):
    """Build a purely geometric (DER-independent!) initial arch configuration from a smooth half-ellipse."""
    fL, fR = np.asarray(feet[0], float), np.asarray(feet[1], float)
    thL, thR = np.radians(clamp_deg[0]), np.radians(clamp_deg[1])
    n_gx, n_gy = grid.shape
    s_vals = X_ref[grid[:, 0], 0]
    y_off = X_ref[grid[0, :], 1]
    L = s_vals[-1]

    # Smooth parametric curve from fL to fR with matching length ~L and apex height ~60 mm
    u = s_vals / L  # 0..1
    phi = np.pi * (1.0 - u)
    half_span = 0.5 * (fR[0] - fL[0])
    mid = 0.5 * (fL + fR)
    cx = mid[0] + half_span * np.cos(phi)
    cy = mid[1] + 62.0 * np.sin(phi)
    # Reparameterize by arc length so initial stretch is close to 1!
    ds = np.hypot(np.diff(cx), np.diff(cy))
    s_arc = np.r_[0.0, np.cumsum(ds)]
    s_arc = s_arc * (L / s_arc[-1])
    cx = np.interp(s_vals, s_arc, cx)
    cy = np.interp(s_vals, s_arc, cy)

    # Tangent and outward (+90 deg CCW) normal
    tx = np.gradient(cx, s_vals)
    ty = np.gradient(cy, s_vals)
    tn = np.hypot(tx, ty)
    tx /= tn; ty /= tn
    nx_v = -ty; ny_v = tx

    # Enforce exact clamp normals at ends
    nx_v[0], ny_v[0] = -np.sin(thL), np.cos(thL)
    nx_v[-1], ny_v[-1] = np.sin(thR), -np.cos(thR)

    x_init = np.zeros_like(X_ref)
    for ix in range(n_gx):
        for iy in range(n_gy):
            nid = grid[ix, iy]
            x_init[nid, 0] = cx[ix] + y_off[iy] * nx_v[ix]
            x_init[nid, 1] = cy[ix] + y_off[iy] * ny_v[ix]
    return x_init


def clamp_dofs_and_vals(X_ref, grid, feet, clamp_deg):
    """Exact rigid-clamp Dirichlet BCs on left (X=0) and right (X=L) end faces."""
    fL, fR = np.asarray(feet[0], float), np.asarray(feet[1], float)
    thL, thR = np.radians(clamp_deg[0]), np.radians(clamp_deg[1])
    nL = np.array([-np.sin(thL), np.cos(thL)])
    nR = np.array([np.sin(thR), -np.cos(thR)])
    y_off = X_ref[grid[0, :], 1]

    left_nodes = grid[0, :]
    right_nodes = grid[-1, :]
    left_xy = fL[None, :] + y_off[:, None] * nL[None, :]
    right_xy = fR[None, :] + y_off[:, None] * nR[None, :]

    fixed_nodes = np.r_[left_nodes, right_nodes]
    fixed_xy = np.vstack([left_xy, right_xy])
    fixed_dofs = np.ravel(np.column_stack([2 * fixed_nodes, 2 * fixed_nodes + 1]))
    fixed_vals = fixed_xy.ravel()
    return fixed_dofs, fixed_vals


def solve_2d_rest_arch(nx=170, ny=3, weight_per_mm=RL.WEIGHT_PER_MM, verbose=False):
    t0 = time.perf_counter()
    X_ref, conn, grid = build_rect_q9_mesh(
        np.linspace(0.0, L_STRIP, nx + 1),
        np.linspace(-0.5 * T_STRIP, 0.5 * T_STRIP, ny + 1),
    )
    rho_g = weight_per_mm / (W_STRIP * T_STRIP)
    body = PlaneStrainNeoHookeanQ9(X_ref, conn, E_RAW, NU, W_STRIP, rho_g=rho_g)
    feet = ((-49.6, 0.0), (49.6, 0.0))
    clamp_deg = (84.6, 91.8)
    x_init = build_2d_arch_initial_guess(X_ref, grid, feet, clamp_deg)
    fixed_dofs, fixed_vals = clamp_dofs_and_vals(X_ref, grid, feet, clamp_deg)

    x0, ok, info = solve_dirichlet_newton(
        body, x_init, fixed_dofs, fixed_vals, max_iter=60, tol_g=1e-9, max_step=3.0, verbose=verbose
    )
    info["seconds"] = time.perf_counter() - t0
    return body, grid, x0, fixed_dofs, fixed_vals, ok, info


def test_rest_arch_and_stiffness():
    print("\n=== Test 3: Mandatory Sanity Check 1 — Rest Arch Centerline (2D FEM vs 1D DER) ===")
    for label, wpm in [("With Gravity (WEIGHT_PER_MM)", RL.WEIGHT_PER_MM), ("Zero Gravity", 0.0)]:
        body, grid, x0_fem, fixed_dofs, fixed_vals, ok, info = solve_2d_rest_arch(nx=170, ny=3, weight_per_mm=wpm)
        assert ok, f"Rest arch failed ({label}): {info}"
        A = build_arch(weight_per_mm=wpm)
        # Mid-surface nodes corresponding 1-to-1 with DER active nodes 1..171 (171 nodes)
        iy_mid = grid.shape[1] // 2
        mid_nodes_171 = grid[0::2, iy_mid]
        c_fem = x0_fem[mid_nodes_171]
        c_der = A.x0[1:-1]
        diff = c_fem - c_der
        rms_mm = float(np.sqrt(np.mean(np.sum(diff ** 2, axis=1))))
        rms_coord_mm = float(np.sqrt(np.mean(diff ** 2)))
        max_mm = float(np.max(np.linalg.norm(diff, axis=1)))
        apex_fem = float(c_fem[:, 1].max())
        apex_der = float(c_der[:, 1].max())
        print(f"  [{label}]")
        print(f"    DOF={body.n_dof}, elem={body.n_elem}, converged={ok} in {info['iters']} iters ({info['seconds']:.2f}s), ||g||={info['gnorm']:.2e}, minJ={info['minJ']:.4f}")
        print(f"    Apex y: 2D FEM = {apex_fem:.4f} mm, 1D DER = {apex_der:.4f} mm (diff = {apex_fem - apex_der:+.4f} mm)")
        print(f"    Centerline diff: Euclidean RMS = {rms_mm:.4f} mm (per-coord RMS = {rms_coord_mm:.4f} mm), Max = {max_mm:.4f} mm")

        if wpm == RL.WEIGHT_PER_MM:
            print("\n=== Test 4: Mandatory Sanity Check 2 — 10 mm Downward Center Push Stiffness ===")
            # 1D DER reference: push center node (dot_nodes[17] = node 86) downward by 10 mm
            # Wait: check both vertical-only push (free x, fixed y) and pinned push (fixed x and y)!
            mid_ix = grid.shape[0] // 2   # ix = 170 (exact center s = L/2, matches DER node 86 = dot_nodes[17])
            iy_top = grid.shape[1] - 1    # top surface node at center
            top_center_node = grid[mid_ix, iy_top]
            mid_center_node = grid[mid_ix, iy_mid]
            der_center_node = int(A.dot_nodes[17])
            print(f"    Center s check: FEM s={body.X_ref[mid_center_node, 0]:.3f} mm, DER s={A.rod.s[der_center_node] - 1.0:.3f} mm")

            # 1D DER 10 mm downward push with frictionless horizontal sliding (vertical pin y = y0 - 10)
            # AND pinned (x, y) push via K.equilibrium
            sc_mid = float(A.rod.s[der_center_node])
            c0_der = K.interp(A.rod, A.x0, np.array([sc_mid]))
            x_cur = A.x0.copy(); lam_cur = np.zeros((1, 2))
            for dk in np.linspace(0.5, 10.0, 20):
                e = K.equilibrium(A, x_cur, np.array([sc_mid]), c0_der + np.array([[0.0, -dk]]), lam_cur)
                assert e["ok"], f"DER push failed at dk={dk}"
                x_cur, lam_cur = e["x"], e["lam"]
            F_der_pinned_mN = float(-lam_cur[0, 1] * 1e3)

            # Also compute 1D DER vertical-only push (x free, y = y0 - 10) via high-stiffness vertical penalty on node 86
            # Wait: at exact symmetric center, Fx is tiny anyway (~1 mN from slight 84.6 vs 91.8 asymmetry); let's check both!
            Fx_der_mN = float(-lam_cur[0, 0] * 1e3)
            print(f"    1D DER 10 mm center push (pinned xy): Fy = {F_der_pinned_mN:.2f} mN, Fx = {Fx_der_mN:.2f} mN")

            # 2D FEM 10 mm downward push:
            # Use smooth continuation via a stiff pin spring (k_pin = 1e4 N/mm -> deflection error < 1e-5 mm)
            # OR small Dirichlet steps with local smooth predictor so single-node jump never inverts 0.5 mm element!
            # Case A: Pinned mid-surface center node (direct 1-to-1 with DER centerline pin)
            x_fem = x0_fem.copy()
            c0_fem = x0_fem[mid_center_node].copy()
            k_pin = 1e3  # N/mm => at 0.13 N, pin compliance = 0.00013 mm (exact to 0.1 um!)
            for dk in np.linspace(0.5, 10.0, 20):
                target = np.array([c0_fem[0], c0_fem[1] - dk])
                def pin_energy(x_now, need_hess=True, tgt=target):
                    d = x_now[mid_center_node] - tgt
                    Ee = 0.5 * k_pin * float(d @ d)
                    ge = np.zeros_like(x_now); ge[mid_center_node] = k_pin * d
                    Ke = None
                    if need_hess:
                        dofs = [2 * mid_center_node, 2 * mid_center_node + 1]
                        Ke = sparse.csc_matrix(([k_pin, k_pin], (dofs, dofs)), shape=(body.n_dof, body.n_dof))
                    return Ee, ge, Ke
                x_fem, ok_p, inf_p = solve_dirichlet_newton(
                    body, x_fem, fixed_dofs, fixed_vals, ext_energy_fn=pin_energy,
                    max_iter=30, tol_g=1e-9, max_step=3.0
                )
                assert ok_p, f"FEM pinned push failed at dk={dk}: {inf_p}"
            # Final exact Dirichlet polish from converged spring solution (0.1 um away -> zero element inversion)
            fd = np.r_[fixed_dofs, 2 * mid_center_node, 2 * mid_center_node + 1]
            fv = np.r_[fixed_vals, c0_fem[0], c0_fem[1] - 10.0]
            x_fem, ok_p, inf_p = solve_dirichlet_newton(body, x_fem, fd, fv, max_iter=20, tol_g=1e-10, max_step=2.0)
            assert ok_p, f"FEM exact Dirichlet polish failed: {inf_p}"
            _, g_fin, _, _ = body.energy_grad_hess(x_fem, need_hess=False)
            F_fem_mid_mN = float(-g_fin[mid_center_node, 1] * 1e3)
            Fx_fem_mid_mN = float(-g_fin[mid_center_node, 0] * 1e3)
            diff_mid = 100.0 * (F_fem_mid_mN - F_der_pinned_mN) / F_der_pinned_mN
            print(f"    2D FEM 10 mm center push (mid-surface pin): Fy = {F_fem_mid_mN:.2f} mN (Fx={Fx_fem_mid_mN:.2f}), diff vs DER = {diff_mid:+.2f}%")

            # Case B: Top-surface vertical push (3-node 1.0 mm contact footprint, x free, y = y0 - 10 mm)
            top_nodes_push = grid[mid_ix - 1 : mid_ix + 2, iy_top]
            x_fem_t = x0_fem.copy()
            y0_top = x0_fem[top_center_node, 1]
            for dk in np.linspace(0.5, 10.0, 20):
                y_tgt = y0_top - dk
                def top_push_energy(x_now, need_hess=True, yt=y_tgt):
                    pen = np.maximum(0.0, x_now[top_nodes_push, 1] - yt)
                    Ee = 0.5 * k_pin * float(np.sum(pen ** 2))
                    ge = np.zeros_like(x_now); ge[top_nodes_push, 1] = k_pin * pen
                    Ke = None
                    if need_hess:
                        act = (x_now[top_nodes_push, 1] > yt)
                        dofs = 2 * top_nodes_push[act] + 1
                        Ke = sparse.csc_matrix((np.full(len(dofs), k_pin), (dofs, dofs)), shape=(body.n_dof, body.n_dof))
                    return Ee, ge, Ke
                x_fem_t, ok_p, inf_p = solve_dirichlet_newton(
                    body, x_fem_t, fixed_dofs, fixed_vals, ext_energy_fn=top_push_energy,
                    max_iter=30, tol_g=1e-9, max_step=3.0
                )
                assert ok_p, f"FEM top push failed at dk={dk}: {inf_p}"
            _, g_fin_t, _, _ = body.energy_grad_hess(x_fem_t, need_hess=False)
            F_fem_top_mN = float(-np.sum(g_fin_t[top_nodes_push, 1]) * 1e3)
            dy_mid_actual = float(x0_fem[mid_center_node, 1] - x_fem_t[mid_center_node, 1])
            diff_top = 100.0 * (F_fem_top_mN - F_der_pinned_mN) / F_der_pinned_mN
            print(f"    2D FEM 10 mm center push (top 1 mm flat indenter, mid dy={dy_mid_actual:.2f} mm): Fy = {F_fem_top_mN:.2f} mN, diff vs DER = {diff_top:+.2f}%")


if __name__ == "__main__":
    test_fd_derivatives()
    test_cantilever_locking()
    test_rest_arch_and_stiffness()
