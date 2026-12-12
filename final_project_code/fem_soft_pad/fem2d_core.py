"""Independent 2D Continuum Plane-Strain Total Lagrangian Nonlinear FEM Core.

Element formulation:
  - 9-node biquadratic (Q9) quadrilateral elements.
  - Compressible plane-strain Neo-Hookean hyperelastic energy split into:
      W_shear(F) = (mu_L / 2) * (tr(F^T F) - 2 - 2 ln J)   [integrated with 3x3 Gauss]
      W_vol(J)   = (lam  / 2) * (ln J)^2                   [integrated with 2x2 Gauss]
    Selective reduced integration (Q9/Q4 equivalent) eliminates BOTH shear locking
    (quadratic along-beam interpolation) and volumetric locking (inf-sup stable up to nu -> 0.5)
    with zero hourglass / spurious zero-energy modes.
  - Units: mm, N, MPa (N/mm^2). Out-of-plane plane-strain width w [mm] scales energy & forces.

All assembly is vectorized in NumPy and solved via scipy.sparse.linalg.spsolve.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve


# ------------------------------------------------------------------ Q9 reference element
# Local node ordering on [-1, 1] x [-1, 1]:
#   0: (-1,-1), 1: ( 1,-1), 2: ( 1, 1), 3: (-1, 1)  [corners]
#   4: ( 0,-1), 5: ( 1, 0), 6: ( 0, 1), 7: (-1, 0)  [edge mids]
#   8: ( 0, 0)                                      [center]
_Q9_XI = np.array([-1.0,  1.0,  1.0, -1.0,  0.0,  1.0,  0.0, -1.0,  0.0])
_Q9_ET = np.array([-1.0, -1.0,  1.0,  1.0, -1.0,  0.0,  1.0,  0.0,  0.0])


def _l1d(z):
    """1D quadratic Lagrange shape functions and derivatives at z in [-1, 1] for nodes (-1, 0, +1)."""
    N = np.array([0.5 * z * (z - 1.0), 1.0 - z * z, 0.5 * z * (z + 1.0)])
    dN = np.array([z - 0.5, -2.0 * z, z + 0.5])
    return N, dN


def q9_shape(xi, eta):
    """Return N (9,), dN_dxi (9,), dN_deta (9,) at natural coordinates (xi, eta)."""
    Nx, dNx = _l1d(xi)
    Ny, dNy = _l1d(eta)
    # Map 9 local nodes to (ix, iy) in {0, 1, 2}^2 corresponding to (-1, 0, +1)
    ix = np.array([0, 2, 2, 0, 1, 2, 1, 0, 1])
    iy = np.array([0, 0, 2, 2, 0, 1, 2, 1, 1])
    N = Nx[ix] * Ny[iy]
    dN_dxi = dNx[ix] * Ny[iy]
    dN_deta = Nx[ix] * dNy[iy]
    return N, dN_dxi, dN_deta


def gauss_2d(order):
    """Tensor-product Gauss-Legendre points (ng, 2) and weights (ng,) on [-1, 1]^2."""
    p1, w1 = np.polynomial.legendre.leggauss(order)
    xi, eta = np.meshgrid(p1, p1, indexing="ij")
    wx, wy = np.meshgrid(w1, w1, indexing="ij")
    return np.column_stack([xi.ravel(), eta.ravel()]), (wx * wy).ravel()


def build_rect_q9_mesh(x_coords, y_coords):
    """Build structured Q9 mesh from 1D element-boundary coordinate arrays x_coords (nx+1,), y_coords (ny+1,).

    Returns:
      X_ref : (n_nodes, 2) reference coordinates
      conn  : (n_elem, 9) int64 element connectivity in Q9 ordering
      grid  : (2*nx + 1, 2*ny + 1) int64 node index lookup grid[ix, iy]
    """
    x_coords = np.asarray(x_coords, float)
    y_coords = np.asarray(y_coords, float)
    nx = len(x_coords) - 1
    ny = len(y_coords) - 1

    # Interleave midpoints to create (2*nx + 1) x (2*ny + 1) nodal grid
    xg = np.empty(2 * nx + 1, float)
    xg[0::2] = x_coords
    xg[1::2] = 0.5 * (x_coords[:-1] + x_coords[1:])

    yg = np.empty(2 * ny + 1, float)
    yg[0::2] = y_coords
    yg[1::2] = 0.5 * (y_coords[:-1] + y_coords[1:])

    # Node numbering: vary iy fastest so bandwidth stays O(ny) (ultra-narrow for thin strips!)
    n_gx, n_gy = len(xg), len(yg)
    grid = np.arange(n_gx * n_gy, dtype=np.int64).reshape(n_gx, n_gy)
    XX, YY = np.meshgrid(xg, yg, indexing="ij")
    X_ref = np.column_stack([XX.ravel(), YY.ravel()])

    # Element connectivity
    ex = np.arange(nx) * 2
    ey = np.arange(ny) * 2
    EX, EY = np.meshgrid(ex, ey, indexing="ij")
    EX = EX.ravel()
    EY = EY.ravel()
    conn = np.column_stack([
        grid[EX,     EY    ],  # 0: (-1,-1)
        grid[EX + 2, EY    ],  # 1: (+1,-1)
        grid[EX + 2, EY + 2],  # 2: (+1,+1)
        grid[EX,     EY + 2],  # 3: (-1,+1)
        grid[EX + 1, EY    ],  # 4: ( 0,-1)
        grid[EX + 2, EY + 1],  # 5: (+1, 0)
        grid[EX + 1, EY + 2],  # 6: ( 0,+1)
        grid[EX,     EY + 1],  # 7: (-1, 0)
        grid[EX + 1, EY + 1],  # 8: ( 0, 0)
    ])
    return X_ref, conn, grid


class PlaneStrainNeoHookeanQ9:
    """Vectorized Total Lagrangian 2D Plane-Strain Neo-Hookean Q9 FEM body (selective reduced integration)."""

    def __init__(self, X_ref, conn, E_raw, nu, width, rho_g=0.0):
        """
        Args:
          X_ref : (n_nodes, 2) reference node coordinates [mm]
          conn  : (n_elem, 9) Q9 connectivity
          E_raw : Young's modulus [MPa = N/mm^2]
          nu    : Poisson's ratio
          width : out-of-plane plane-strain width [mm]
          rho_g : body weight per unit volume [N/mm^3], acting in -y direction
        """
        self.X_ref = np.asarray(X_ref, float).copy()
        self.conn = np.asarray(conn, np.int64).copy()
        self.n_nodes = len(self.X_ref)
        self.n_dof = 2 * self.n_nodes
        self.n_elem = len(self.conn)
        self.E_raw = float(E_raw)
        self.nu = float(nu)
        self.width = float(width)
        self.rho_g = float(rho_g)

        self.mu_L = self.E_raw / (2.0 * (1.0 + self.nu))
        self.lam_L = self.E_raw * self.nu / ((1.0 + self.nu) * (1.0 - 2.0 * self.nu))

        # Precompute reference shape gradients & quadrature weights for 3x3 (shear) and 2x2 (volumetric)
        self._q3 = self._precompute_quad(3)
        self._q2 = self._precompute_quad(2)

        # Precompute element DOF map (n_elem, 18) and COO sparsity pattern for fast sparse assembly
        edofs = np.empty((self.n_elem, 18), dtype=np.int64)
        edofs[:, 0::2] = 2 * self.conn
        edofs[:, 1::2] = 2 * self.conn + 1
        self.edofs = edofs
        rr = np.repeat(edofs, 18, axis=1).ravel()
        cc = np.tile(edofs, (1, 18)).ravel()
        self._coo_r = rr
        self._coo_c = cc

        # Precompute consistent gravity force gradient d(E_grav)/dx = +rho_g * w * int N dA in y
        self.g_grav = self._assemble_gravity()

    def _precompute_quad(self, order):
        pts, wts = gauss_2d(order)
        ng = len(wts)
        N_all = np.empty((ng, 9))
        dNxi_all = np.empty((ng, 9))
        dNet_all = np.empty((ng, 9))
        for g in range(ng):
            N_all[g], dNxi_all[g], dNet_all[g] = q9_shape(pts[g, 0], pts[g, 1])

        Xe = self.X_ref[self.conn]  # (ne, 9, 2)
        # dX/dxi = sum_a dN_a/dxi X_a -> (ne, ng, 2, 2) where Jmat[..., i, alpha] = dX_i / dxi_alpha
        J00 = np.einsum("ga,ea->eg", dNxi_all, Xe[:, :, 0])
        J01 = np.einsum("ga,ea->eg", dNet_all, Xe[:, :, 0])
        J10 = np.einsum("ga,ea->eg", dNxi_all, Xe[:, :, 1])
        J11 = np.einsum("ga,ea->eg", dNet_all, Xe[:, :, 1])
        detJ = J00 * J11 - J01 * J10
        if np.any(detJ <= 0.0):
            raise ValueError(f"Non-positive reference Jacobian detJ min={detJ.min()}")

        inv00 = J11 / detJ
        inv01 = -J01 / detJ
        inv10 = -J10 / detJ
        inv11 = J00 / detJ

        # dN_a / dX_I = (dN_a / dxi_alpha) * (dxi_alpha / dX_I)
        # Note inv[alpha, I] = dxi_alpha / dX_I
        dN_dX = np.empty((self.n_elem, ng, 9, 2))
        dN_dX[:, :, :, 0] = dNxi_all[None, :, :] * inv00[:, :, None] + dNet_all[None, :, :] * inv10[:, :, None]
        dN_dX[:, :, :, 1] = dNxi_all[None, :, :] * inv01[:, :, None] + dNet_all[None, :, :] * inv11[:, :, None]
        w_vol = self.width * detJ * wts[None, :]  # (ne, ng) [mm^3]
        return dict(N=N_all, dN_dX=dN_dX, w_vol=w_vol, ng=ng)

    def _assemble_gravity(self):
        """Potential energy E_grav(x) = +int (rho_g * y) dV => dE_grav/dy = +rho_g * w * int N dA."""
        g = np.zeros((self.n_nodes, 2))
        if self.rho_g == 0.0:
            return g
        N = self._q3["N"]         # (ng, 9)
        wV = self._q3["w_vol"]    # (ne, ng)
        # Nodal lumped/consistent volume per element: (ne, 9)
        fe_y = self.rho_g * np.einsum("eg,ga->ea", wV, N)
        np.add.at(g[:, 1], self.conn, fe_y)
        return g

    def _eval_quad_part(self, xe, quad, mode, need_hess):
        """Evaluate strain energy, element gradient (ne, 9, 2), and optionally element Hessian (ne, 18, 18).
        mode='shear': W = (mu_L/2) * (tr(F^T F) - 2 - 2 ln J)
        mode='vol':   W = (lam_L/2) * (ln J)^2
        """
        dN = quad["dN_dX"]    # (ne, ng, 9, 2)
        wV = quad["w_vol"]    # (ne, ng)

        # Deformation gradient F_{iI} = sum_a x_{a,i} dN_a/dX_I -> (ne, ng, 2, 2)
        F = np.einsum("eai,egaI->egiI", xe, dN)
        F00 = F[:, :, 0, 0]; F01 = F[:, :, 0, 1]
        F10 = F[:, :, 1, 0]; F11 = F[:, :, 1, 1]
        J = F00 * F11 - F01 * F10
        if np.any(J <= 1e-8):
            return np.inf, None, None, float(J.min())

        lnJ = np.log(J)
        # G = F^{-T}: G_{iI} = (F^{-1})_{Ii}
        # F^{-1} = (1/J) [[F11, -F01], [-F10, F00]] => F^{-T} = (1/J) [[F11, -F10], [-F01, F00]]
        invJ = 1.0 / J
        G = np.empty_like(F)
        G[:, :, 0, 0] =  F11 * invJ
        G[:, :, 0, 1] = -F10 * invJ
        G[:, :, 1, 0] = -F01 * invJ
        G[:, :, 1, 1] =  F00 * invJ

        if mode == "shear":
            mu = self.mu_L
            trC = F00 * F00 + F01 * F01 + F10 * F10 + F11 * F11
            W = 0.5 * mu * (trC - 2.0 - 2.0 * lnJ)
            P = mu * (F - G)
        else:
            lam = self.lam_L
            W = 0.5 * lam * (lnJ * lnJ)
            P = (lam * lnJ)[:, :, None, None] * G

        energy = float(np.sum(wV * W))
        # Element internal force: f_{a,i} = sum_g wV * P_{iI} * dN_{a,I} -> (ne, 9, 2)
        fe = np.einsum("eg,egiI,egaI->eai", wV, P, dN)

        Ke = None
        if need_hess:
            # Compute spatial gradient of shape functions:
            # H_{a,i} = sum_I G_{iI} dN_{a,I} = dN_a / dx_i -> shape (ne, ng, 9, 2)
            # Check: (A_{iIjJ} dN_{aI} dN_{bJ}):
            #   1) mu * delta_{ij} * (dN_{aI} dN_{bI})
            #   2) c_geom * G_{iJ} G_{jI} dN_{aI} dN_{bJ} = c_geom * (G_{jI} dN_{aI}) * (G_{iJ} dN_{bJ})
            #      = c_geom * H_{a,j} * H_{b,i}
            #   3) c_vol * G_{iI} G_{jJ} dN_{aI} dN_{bJ} = c_vol * H_{a,i} * H_{b,j}
            # Look how fast and exact that is — zero 4th-order tensor allocation!
            H = np.einsum("egiI,egaI->egai", G, dN)  # (ne, ng, 9, 2)
            Ke4 = np.zeros((self.n_elem, 9, 2, 9, 2))
            if mode == "shear":
                mu = self.mu_L
                # Term 1: mu * delta_{ij} * sum_g wV * (dN_a . dN_b)
                dNdN = np.einsum("eg,egaI,egbI->eab", wV * mu, dN, dN)
                Ke4[:, :, 0, :, 0] += dNdN
                Ke4[:, :, 1, :, 1] += dNdN
                # Term 2: +mu * H_{a,j} H_{b,i}
                Ke4 += np.einsum("eg,egaj,egbi->eaibj", wV * mu, H, H)
            else:
                lam = self.lam_L
                # Term 2: -(lam * lnJ) * H_{a,j} H_{b,i}
                Ke4 += np.einsum("eg,egaj,egbi->eaibj", -wV * lam * lnJ, H, H)
                # Term 3: +lam * H_{a,i} H_{b,j}
                Ke4 += np.einsum("eg,egai,egbj->eaibj", wV * lam, H, H)
            Ke = Ke4.reshape(self.n_elem, 18, 18)
        return energy, fe, Ke, float(J.min())

    def energy_grad_hess(self, x, need_hess=True):
        """Return (E_total, grad (n_nodes, 2), K_csc or None, min_J) at current positions x (n_nodes, 2)."""
        x = np.asarray(x, float)
        xe = x[self.conn]  # (ne, 9, 2)

        E_s, fe_s, Ke_s, minJ_s = self._eval_quad_part(xe, self._q3, "shear", need_hess)
        if not np.isfinite(E_s):
            return np.inf, None, None, minJ_s

        E_v, fe_v, Ke_v, minJ_v = self._eval_quad_part(xe, self._q2, "vol", need_hess)
        if not np.isfinite(E_v):
            return np.inf, None, None, minJ_v

        E_grav = float(np.sum(self.g_grav * x))
        E_tot = E_s + E_v + E_grav

        g = self.g_grav.copy()
        np.add.at(g, self.conn, fe_s + fe_v)

        K = None
        if need_hess:
            Ke_tot = (Ke_s + Ke_v).ravel()
            K = sparse.coo_matrix((Ke_tot, (self._coo_r, self._coo_c)),
                                  shape=(self.n_dof, self.n_dof)).tocsc()
        return E_tot, g, K, min(minJ_s, minJ_v)

    def energy_and_grad(self, x):
        E, g, _, minJ = self.energy_grad_hess(x, need_hess=False)
        return E, g, minJ


def solve_dirichlet_newton(body, x_init, fixed_dofs, fixed_vals, ext_energy_fn=None,
                           max_iter=40, tol_g=1e-9, max_step=5.0, verbose=False):
    """Damped Newton-Raphson solver with line search & automatic Levenberg regularization for indefinite K.

    Args:
      body          : PlaneStrainNeoHookeanQ9
      x_init        : (n_nodes, 2) initial nodal coordinates
      fixed_dofs    : 1D int array of constrained DOF indices
      fixed_vals    : 1D float array of prescribed DOF values
      ext_energy_fn : optional callable(x) -> (E_ext, g_ext (n_nodes, 2), K_ext_csc)
    Returns:
      x, ok, info
    """
    x = np.asarray(x_init, float).copy()
    fixed_dofs = np.asarray(fixed_dofs, np.int64)
    fixed_vals = np.asarray(fixed_vals, float)
    x.ravel()[fixed_dofs] = fixed_vals

    mask_free = np.ones(body.n_dof, dtype=bool)
    mask_free[fixed_dofs] = False
    free_dofs = np.flatnonzero(mask_free)
    nf = len(free_dofs)
    I_free = sparse.eye(nf, format="csc")

    def eval_all(x_now, need_hess=True):
        E, g, K, minJ = body.energy_grad_hess(x_now, need_hess=need_hess)
        if not np.isfinite(E):
            return np.inf, None, None, minJ
        if ext_energy_fn is not None:
            Ee, ge, Ke = ext_energy_fn(x_now, need_hess=need_hess)
            E += Ee
            g = g + ge
            if need_hess and Ke is not None:
                K = K + Ke
        return E, g, K, minJ

    E, g, K, minJ = eval_all(x, need_hess=True)
    if not np.isfinite(E):
        return x, False, dict(reason=f"invalid initial state minJ={minJ}")

    gnorm = float(np.linalg.norm(g.ravel()[free_dofs]))
    for it in range(1, max_iter + 1):
        if gnorm < tol_g:
            return x, True, dict(iters=it - 1, gnorm=gnorm, E=E, minJ=minJ)

        gf = g.ravel()[free_dofs]
        Kff = K[free_dofs, :][:, free_dofs].tocsc()

        # Solve Kff dx = -gf; if direction is not a descent direction (post-buckling / indefinite),
        # add diagonal damping until directional derivative gf . dx < 0.
        reg = 0.0
        dx = None
        for attempt in range(10):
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
            reg = max(1e-4, 10.0 * reg) if reg > 0.0 else max(1e-3, 1e-4 * float(np.mean(np.abs(Kff.diagonal()))))

        if dx is None:
            # Steepest descent fallback
            dx = -gf / max(float(np.linalg.norm(gf)), 1.0)
            slope = float(gf @ dx)

        step_max = float(np.max(np.abs(dx)))
        alpha = min(1.0, max_step / max(step_max, 1e-12))

        accepted = False
        for ls in range(18):
            xt = x.copy()
            xt.ravel()[free_dofs] += alpha * dx
            Et, gt, _, minJt = eval_all(xt, need_hess=False)
            if np.isfinite(Et) and minJt > 1e-4 and (Et <= E + 1e-4 * alpha * slope + 1e-12 * abs(E)):
                x = xt
                E, g, K, minJ = eval_all(x, need_hess=True)
                gnorm = float(np.linalg.norm(g.ravel()[free_dofs]))
                accepted = True
                break
            alpha *= 0.5

        if verbose:
            print(f"    Newton it={it:2d} E={E:.6e} ||g||={gnorm:.3e} step={alpha*step_max:.3e} reg={reg:.1e} minJ={minJ:.3f}")
        if not accepted:
            return x, (gnorm < 1e-5), dict(iters=it, gnorm=gnorm, E=E, minJ=minJ, reason="line search stalled")

    return x, (gnorm < 1e-6), dict(iters=max_iter, gnorm=gnorm, E=E, minJ=minJ, reason="max_iter")
