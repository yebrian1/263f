"""Planar discrete elastic rod (DER) for a clamped strip, written for the multi-contact method.

Conventions (identical to visuoshell.mechanics.rod, so both give the same energy for the same input):
  nodes x_0 .. x_{N-1} (N, 2) in mm, from the left clamp over the arch to the right clamp, y up;
  edges e_i = x_{i+1} - x_i with natural lengths lbar_i; Voronoi lengths lstar_v = (lbar_{v-1} + lbar_v) / 2;
  turning angle phi_v between e_{v-1} and e_v (counter-clockwise positive), curvature kappa_v = 2 tan(phi_v / 2);

      E(x) = 1/2 EA sum_i lbar_i (|e_i| / lbar_i - 1)^2  +  1/2 EI sum_v (kappa_v - kbar_v)^2 / lstar_v  [+ weight]

  natural curvature kbar = 0 by default (the strip is straight when free; the clamps bend it into the arch).
Clamps: the first and the last n_clamp nodes are fixed, so the free degrees of freedom are one contiguous block.
The stiffness K = d2E/dx2 of the free block is banded (half-bandwidth 5) and is assembled directly in LAPACK lower
banded storage; it is never formed as a dense matrix. Forces in N, EA in N, EI in N mm^2.

Everything here is pure mechanics: no contacts (see contacts.py) and no inverse problem.
"""
import numpy as np
from scipy.linalg import cholesky_banded, cho_solve_banded

KL = 5                                   # half-bandwidth of K in degrees of freedom (bending couples nodes v-1, v+1)


def _perp(e):
    """Rotate vectors by +90 deg: (x, y) -> (-y, x)."""
    return np.stack([-e[..., 1], e[..., 0]], -1)


class Rod:
    def __init__(self, lbar, EA, EI, x_clamped, n_clamp=2, kbar=None, weight_per_mm=0.0):
        """lbar: natural edge lengths (N-1,) [mm]; x_clamped: positions of the fixed nodes, (2 n_clamp, 2), in node order
        (left clamp nodes, then right clamp nodes); kbar: natural curvature at the interior vertices (N-2,) or None (0);
        weight_per_mm: dead load per material length [N/mm], lumped on nodes by Voronoi length."""
        self.lbar = np.asarray(lbar, float).copy()
        self.N = len(self.lbar) + 1
        self.EA, self.EI = float(EA), float(EI)
        self.n_clamp = int(n_clamp)
        self.lstar = 0.5 * (self.lbar[:-1] + self.lbar[1:])
        self.kbar = np.zeros(self.N - 2) if kbar is None else np.asarray(kbar, float).copy()
        self.s = np.r_[0.0, np.cumsum(self.lbar)]                         # material arc length at the nodes
        nc, N = self.n_clamp, self.N
        self.fixed_nodes = np.r_[np.arange(nc), np.arange(N - nc, N)]
        self.free_nodes = np.arange(nc, N - nc)
        self.x_clamped = np.asarray(x_clamped, float).reshape(2 * nc, 2).copy()
        self.f0, self.f1 = 2 * nc, 2 * (N - nc)                          # free dof block [f0, f1)
        self.nf = self.f1 - self.f0
        vor = np.zeros(N); vor[:-1] += 0.5 * self.lbar; vor[1:] += 0.5 * self.lbar
        self.g_weight = np.c_[np.zeros(N), weight_per_mm * vor]          # gradient of the weight's potential
        self._build_assembly_maps()

    # ------------------------------------------------------------------ state helpers
    def full(self, xf):
        """Full node array (N, 2) from the free dof vector."""
        x = np.empty((self.N, 2)); x[self.fixed_nodes] = self.x_clamped; x[self.free_nodes] = np.asarray(xf).reshape(-1, 2)
        return x

    def free(self, x):
        return np.asarray(x, float).ravel()[self.f0:self.f1].copy()

    # ------------------------------------------------------------------ banded assembly maps (built once)
    def _build_assembly_maps(self):
        N, f0, f1, nf = self.N, self.f0, self.f1, self.nf

        def maps(first_node, n_nodes, n_elem):
            # dofs of every element: element k covers nodes first_node+k .. first_node+k+n_nodes-1
            d = (2 * (np.arange(n_elem)[:, None] + first_node) + np.arange(2 * n_nodes)[None, :])  # (n_elem, 2 n_nodes)
            r = d[:, :, None]; c = d[:, None, :]
            keep = (r >= f0) & (r < f1) & (c >= f0) & (c < f1) & (r >= c)                        # free block, lower triangle
            k, i, j = np.nonzero(keep)
            rr, cc = d[k, i] - f0, d[k, j] - f0
            return k, i, j, (rr - cc) * nf + cc                                                 # linear index in ab (KL+1, nf)
        self._ms = maps(0, 2, N - 1)                                   # stretching: edges, 4 x 4 blocks
        self._mb = maps(0, 3, N - 2)                                   # bending: vertices 1..N-2, 6 x 6 blocks (start node v-1)
        self._ab_size = (KL + 1) * nf

    # ------------------------------------------------------------------ element quantities
    def _stretch(self, x, want_hess):
        e = x[1:] - x[:-1]; L = np.linalg.norm(e, axis=1); u = e / L[:, None]
        eps = L / self.lbar - 1.0
        E = 0.5 * self.EA * np.sum(self.lbar * eps ** 2)
        ge = (self.EA * eps)[:, None] * u                                # dE/de_i
        He = None
        if want_hess:
            uu = u[:, :, None] * u[:, None, :]
            He = self.EA * ((1.0 / self.lbar)[:, None, None] * uu + (eps / L)[:, None, None] * (np.eye(2) - uu))
        return E, ge, He

    def _bend(self, x, want_hess):
        e1 = x[1:-1] - x[:-2]; e2 = x[2:] - x[1:-1]
        cr = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]; dt = np.einsum("ij,ij->i", e1, e2)
        phi = np.arctan2(cr, dt)
        kap = 2.0 * np.tan(0.5 * phi); dk = 1.0 + 0.25 * kap ** 2        # dkappa/dphi
        c = self.EI / self.lstar; m = kap - self.kbar
        E = 0.5 * np.sum(c * m ** 2)
        d1 = c * m * dk                                                  # dE/dphi
        r1 = np.einsum("ij,ij->i", e1, e1); r2 = np.einsum("ij,ij->i", e2, e2)
        g1 = _perp(e1) / r1[:, None]; g2 = _perp(e2) / r2[:, None]      # d(edge angle)/d(edge vector)
        gphi = np.concatenate([g1, -g1 - g2, g2], axis=1)               # dphi/d(x_{v-1}, x_v, x_{v+1}), (n, 6)
        He = None
        if want_hess:
            d2 = c * (dk ** 2 + m * 0.5 * kap * dk)                      # d2E/dphi2
            def Hth(e, r):                                               # Hessian of atan2(e_y, e_x) w.r.t. e
                a, b = e[:, 0], e[:, 1]; r4 = r ** 2
                return np.stack([np.stack([2 * a * b, b * b - a * a], -1), np.stack([b * b - a * a, -2 * a * b], -1)], -2) / r4[:, None, None]
            A = -Hth(e1, r1); B = Hth(e2, r2)                            # d2phi/de1^2, d2phi/de2^2
            Z = np.zeros_like(A)
            Hphi = np.concatenate([np.concatenate([A, -A, Z], 2),               # d2phi/d(x_{v-1}, x_v, x_{v+1})^2, (n, 6, 6)
                                   np.concatenate([-A, A + B, -B], 2),
                                   np.concatenate([Z, -B, B], 2)], 1)
            He = d2[:, None, None] * gphi[:, :, None] * gphi[:, None, :] + d1[:, None, None] * Hphi
        return E, d1[:, None] * gphi, He

    # ------------------------------------------------------------------ public mechanics
    def energy(self, x):
        x = np.asarray(x, float)
        return self._stretch(x, False)[0] + self._bend(x, False)[0] + float(np.sum(self.g_weight * x))

    def gradient(self, x):
        """dE/dx for all nodes, (N, 2)."""
        x = np.asarray(x, float)
        _, ges, _ = self._stretch(x, False); _, gb, _ = self._bend(x, False)
        return self._scatter_grad(ges, gb)

    def _scatter_grad(self, ges, gb):
        g = self.g_weight.copy()
        g[:-1] -= ges; g[1:] += ges
        g[:-2] += gb[:, 0:2]; g[1:-1] += gb[:, 2:4]; g[2:] += gb[:, 4:6]
        return g

    def grad_band(self, x):
        """Gradient (N, 2) and the free-block stiffness K in lower banded storage, (KL+1, nf), ready for cholesky_banded."""
        x = np.asarray(x, float)
        _, ges, Hs = self._stretch(x, True); _, gb, Hb = self._bend(x, True)
        g = self._scatter_grad(ges, gb)
        Hs4 = np.concatenate([np.concatenate([Hs, -Hs], 2), np.concatenate([-Hs, Hs], 2)], 1)   # (N-1, 4, 4)
        ks, is_, js, ls = self._ms; kb, ib, jb, lb = self._mb
        ab = np.bincount(ls, Hs4[ks, is_, js], self._ab_size) + np.bincount(lb, Hb[kb, ib, jb], self._ab_size)
        return g, ab.reshape(KL + 1, self.nf)

    def hessian_dense(self, x):
        """Full (2N x 2N) Hessian, for tests only."""
        x = np.asarray(x, float); N = self.N
        _, _, Hs = self._stretch(x, True); _, _, Hb = self._bend(x, True)
        H = np.zeros((2 * N, 2 * N))
        for i in range(N - 1):
            d = slice(2 * i, 2 * i + 4); H[d, d] += np.block([[Hs[i], -Hs[i]], [-Hs[i], Hs[i]]])
        for v in range(N - 2):
            d = slice(2 * v, 2 * v + 6); H[d, d] += Hb[v]
        return H

    # ------------------------------------------------------------------ banded linear algebra
    @staticmethod
    def band_to_dense(ab):
        n = ab.shape[1]; K = np.zeros((n, n))
        for k in range(ab.shape[0]):
            idx = np.arange(n - k); K[idx + k, idx] = ab[k, :n - k]; K[idx, idx + k] = ab[k, :n - k]
        return K

    @staticmethod
    def factor(ab):
        """Banded Cholesky K = L L^T. Returns the factor (lower banded) or None if K is not positive definite."""
        try:
            return cholesky_banded(ab, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            return None

    @staticmethod
    def solve(cb, rhs):
        """Solve K z = rhs with the banded Cholesky factor (rhs (nf,) or (nf, k))."""
        if cb is None:
            raise ValueError("no Cholesky factor: the stiffness was not positive definite when it was factored")
        return cho_solve_banded((cb, True), rhs, check_finite=False)

    @staticmethod
    def pivots(cb):
        """Diagonal of the Cholesky factor (for the near-buckling flag: compare with the unloaded factor's)."""
        return cb[0].copy()
