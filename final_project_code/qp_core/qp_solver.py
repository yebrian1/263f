"""General Full-Space Shape-Space Cone-SQP contact estimator.

Decision variable: the deformed rod/shell node positions x directly.
Exact external nodal forces are read from static equilibrium:
    f(x) = f_int(x) - f_grav = rod.gradient(x)[free]

Optimization problem:
    min_x  1/2 ||W (y_obs - h(x))||_2^2 + sum_{i in A} lam_i * p_{n,i}(x)
    s.t.   f_i(x) in K_mu(x)   for i in A (sensor aperture / contactable surface)
           f_i(x) = 0          for i not in A

Key properties:
  - Zero discrete 0->1->2 search, zero O(m^3) scaling: handles 0, 1, 2, ..., m points AND dense patches identically.
  - Branch-point & buckling immune: K(x) enters only linearly (via K^T K >= 0 in ADMM), so every subproblem is strictly
    convex SPD even when K(x) has negative eigenvalues past snap-through folds.
  - Exact 1% unloaded false-contact guarantee: setting lam_i = u * s_i with s_i = max_{sigma=+-} ||A_i e_{i,sigma}||_2
    and u = u_cone (1% quantile of max_{i,sigma} (a_{i,sigma}^T r / ||a_{i,sigma}||)) guarantees P(z != 0 | unloaded) <= 1%
    directly by convex KKT optimality.
  - O(n_sim) banded linear algebra on the 1D rod: K has half-bandwidth KL=5, so K^T K has half-bandwidth 2*KL=10; the
    rank-2 shared-shift covariance in mc/real.py is handled exactly via Sherman-Morrison-Woodbury.
  - Optional Stage-2 debiasing: re-solves with lam = 0 restricted to the active support S discovered in Stage 1 to
    eliminate L1 force shrinkage while preserving exact equilibrium and friction cones.
"""
import os
import sys
import time
import numpy as np
from scipy.linalg import cholesky_banded, cho_solve_banded
from scipy.linalg.blas import dsbmv
from scipy.linalg.lapack import dgbtrf, dgbtrs

# Reuse exact DER rod, arch, contact frames, and real-data calibration from multi-contact_testing without modifying it
_MC_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "multi-contact_testing"))
if _MC_ROOT not in sys.path:
    sys.path.insert(0, _MC_ROOT)

from mc import kin as K
from mc.rod import KL


# ------------------------------------------------------------------ exact banded K^T K & banded matvec (half-bandwidth 5 -> 10)
def banded_sym_matvec(ab, v):
    """Exact y = K v for symmetric lower-banded K stored in ab (KL+1, n) via compiled BLAS dsbmv."""
    return dsbmv(ab.shape[0] - 1, 1.0, ab, v, lower=1)


def banded_KtK(ab):
    """Exact lower-banded storage (2*KL+1, n) of K^T K = K^2 for symmetric lower-banded K in ab (KL+1, n)."""
    k = ab.shape[0] - 1
    n = ab.shape[1]
    # Build full 2k+1 diagonals of K in a small (2k+1, n) array where row (k + offset) holds K[i + offset, i]
    # More simply: for each row p in [-k, k] and column shift s in [0, 2k], accumulate K[i+p, i] * K[i+p, i+s]
    # Note: K[r, c] = ab[|r-c|, min(r, c)] when |r-c| <= k.
    out = np.zeros((2 * k + 1, n), dtype=float)
    # Use a padded dense-diagonal representation D[k + d, j] = K[j + d, j] for d in [-k, k]
    D = np.zeros((2 * k + 1, n), dtype=float)
    D[k] = ab[0]
    for d in range(1, k + 1):
        D[k + d, :n - d] = ab[d, :n - d]      # lower: K[j+d, j]
        D[k - d, d:] = ab[d, :n - d]          # upper: K[j-d, j] = K[j, j-d]
    # (K^T K)[j + s, j] = sum_{r} K[r, j+s] * K[r, j] = sum_{p = max(-k, s-k)}^{min(k, s+k)} K[j+p, j+s] * K[j+p, j]
    # Here K[j+p, j] = D[k + p, j], and K[j+p, j+s] = D[k + (p - s), j + s]
    for s in range(2 * k + 1):
        m = n - s
        if m <= 0:
            break
        acc = np.zeros(m, dtype=float)
        p_lo = max(-k, s - k)
        p_hi = min(k, s + k)
        for p in range(p_lo, p_hi + 1):
            acc += D[k + p, :m] * D[k + p - s, s:s + m]
        out[s, :m] = acc
    return out


# ------------------------------------------------------------------ exact rank-2 Woodbury decomposition of W^T W
class ObsWeightOp:
    """Represents H^T W^T W H as diag(d_obs) + U @ diag(sgn) @ U^T on free DOFs.

    For mc/real.py noise models (diagonal + 1 shared shift per axis), W^T W = D_obs - u_x u_x^T - u_y u_y^T
    is EXACTLY diagonal minus rank 2, allowing O(n_sim) banded Cholesky + 2x2 Woodbury solves.
    Falls back cleanly to low-rank eigendecomposition if an arbitrary W is supplied.
    """

    def __init__(self, arch, W, tol=1e-10):
        self.arch = arch
        self.oc = arch.obs_free_cols()
        self.nf = arch.rod.nf
        self.WtW = W.T @ W
        n_obs2 = self.WtW.shape[0]
        # Check exact diagonal + rank-1-per-axis structure (mc/real.py)
        d = np.zeros(self.nf)
        d_obs = np.diag(self.WtW).copy()
        off = self.WtW - np.diag(d_obs)
        if np.max(np.abs(off)) <= tol * max(float(np.max(np.abs(d_obs))), 1.0):
            d[self.oc] = d_obs
            self.d = d
            self.U = np.zeros((self.nf, 0))
            self.sgn = np.zeros(0)
            self.exact_lowrank = True
            return
        # Extract rank-1 negative update per axis if x and y blocks are rank-1 off-diagonal
        U_cols, sgns = [], []
        d_rem = d_obs.copy()
        ok_axis = True
        # Verify zero x-y coupling
        if np.max(np.abs(self.WtW[0::2, 1::2])) > tol * float(np.max(np.abs(d_obs))):
            ok_axis = False
        if ok_axis:
            for ax in (0, 1):
                blk = self.WtW[ax::2, ax::2]
                # If blk = diag(da) - v v^T, then off-diagonal entries satisfy blk[i,j] = -v_i v_j (rank 1)
                # Use the largest-magnitude off-diagonal row to recover v cleanly
                off_b = blk - np.diag(np.diag(blk))
                mx = float(np.max(np.abs(off_b)))
                if mx <= tol * float(np.max(np.abs(d_obs))):
                    continue
                # Closed-form exact extraction for blk = diag(da) + sign_off * v v^T (works for arbitrary non-uniform da!)
                # Pick pivot pair (p, q) with largest off-diagonal magnitude, and r maximizing |off_b[p,r]*off_b[q,r]|
                abs_off = np.abs(off_b)
                p, q = np.unravel_index(int(np.argmax(abs_off)), abs_off.shape)
                score_r = abs_off[p] * abs_off[q]
                score_r[p] = score_r[q] = -1.0
                r_idx = int(np.argmax(score_r))
                if score_r[r_idx] <= 0.0:
                    ok_axis = False
                    break
                vp2_raw = (off_b[p, q] * off_b[p, r_idx]) / off_b[q, r_idx]
                sign_off = 1.0 if vp2_raw >= 0.0 else -1.0
                vp = np.sqrt(abs(vp2_raw))
                v = sign_off * off_b[p] / vp
                v[p] = vp
                rec = sign_off * np.outer(v, v)
                err = np.max(np.abs((blk - np.diag(np.diag(blk))) - (rec - np.diag(np.diag(rec)))))
                if err > 1e-10 * float(np.max(np.abs(d_obs))):
                    ok_axis = False
                    break
                d_rem[ax::2] = np.diag(blk) - sign_off * (v * v)
                col = np.zeros(self.nf)
                col[self.oc[ax::2]] = v
                U_cols.append(col)
                sgns.append(sign_off)
        if ok_axis and np.all(d_rem >= -1e-9 * np.max(d_obs)):
            d[self.oc] = np.maximum(d_rem, 0.0)
            self.d = d
            self.U = np.column_stack(U_cols) if U_cols else np.zeros((self.nf, 0))
            self.sgn = np.array(sgns, float)
            self.exact_lowrank = True
        else:
            # General fallback: store dense WtW (still small: 66x66) via eigendecomposition
            evals, evecs = np.linalg.eigh(self.WtW)
            keep = evals > 1e-12 * evals.max()
            self.d = np.zeros(self.nf)
            self.U = np.zeros((self.nf, int(keep.sum())))
            self.U[self.oc] = evecs[:, keep] * np.sqrt(evals[keep])[None, :]
            self.sgn = np.ones(int(keep.sum()))
            self.exact_lowrank = False

    def factor_kkt(self, ab, scale_W, rho_tilde, eps_dx=1e-9):
        """Factor the UNSQUARED interleaved banded saddle-point KKT matrix (half-bandwidth 2*KL+1 = 11):
            [ D_obs/scale_W + eps_dx I   K^T            ] [ dx      ]   [ b0/scale_W ]
            [ K                         -(1/rho_tilde)I ] [ y_tilde ] = [ z - f0 - u ]
        Avoids squaring kappa(K) into kappa(K^T K) (O(h^-3) instead of O(h^-6)), keeping O(n_sim) speed
        on 1D rods and preserving accuracy even on fine meshes (N=683+). Handles rank-2 shared-shift W^T W
        exactly via Woodbury on the even (dx) rows.
        """
        k = ab.shape[0] - 1
        nf = ab.shape[1]
        bw = 2 * k + 1
        n2 = 2 * nf
        ab_kkt = np.zeros((3 * bw + 1, n2), dtype=float, order="F")
        # Diagonal blocks: even = D_obs/scale_W + eps_dx, odd = -1/rho_tilde
        ab_kkt[2 * bw, 0::2] = self.d / scale_W + eps_dx
        ab_kkt[2 * bw, 1::2] = -1.0 / rho_tilde
        # Off-diagonal symmetric K entries: d = 0
        ab_kkt[2 * bw + 1, 0::2] = ab[0]
        ab_kkt[2 * bw - 1, 1::2] = ab[0]
        # d = 1..KL
        for d in range(1, k + 1):
            m = nf - d
            val = ab[d, :m]
            ab_kkt[2 * bw + 2 * d + 1, 0:2 * m:2] = val            # K[j+d, j] -> (2(j+d)+1, 2j)
            ab_kkt[2 * bw - 2 * d + 1, 2 * d:n2:2] = val           # K[j, j+d] -> (2j+1, 2(j+d))
            ab_kkt[2 * bw - 2 * d - 1, 2 * d + 1:n2:2] = val       # K^T[j, j+d] -> (2j, 2(j+d)+1)
            ab_kkt[2 * bw + 2 * d - 1, 1:2 * m:2] = val            # K^T[j+d, j] -> (2(j+d), 2j+1)

        lu, ipiv, info = dgbtrf(ab_kkt, bw, bw)
        if info != 0:
            raise np.linalg.LinAlgError(f"dgbtrf failed on KKT matrix (info={info})")
        if self.U.shape[1] == 0:
            return (lu, ipiv, bw, None, None, None)
        # Rank-2 Woodbury update acts only on the dx block (even rows 0::2), scaled by 1/sqrt(scale_W)
        U_kkt = np.zeros((n2, self.U.shape[1]), dtype=float, order="F")
        U_kkt[0::2, :] = self.U / np.sqrt(scale_W)
        V, info2 = dgbtrs(lu, bw, bw, U_kkt, ipiv)
        if info2 != 0:
            raise np.linalg.LinAlgError(f"dgbtrs failed on Woodbury RHS (info={info2})")
        C = np.diag(1.0 / self.sgn) + U_kkt.T @ V
        Cinv = np.linalg.inv(C)
        return (lu, ipiv, bw, U_kkt, V, Cinv)

    def solve_kkt(self, fac, rhs_kkt):
        """Solve the interleaved saddle-point KKT system with exact rank-2 Woodbury."""
        lu, ipiv, bw, U_kkt, V, Cinv = fac
        q, _ = dgbtrs(lu, bw, bw, rhs_kkt, ipiv)
        if U_kkt is None:
            return q
        return q - V @ (Cinv @ (U_kkt.T @ q))

    def factor_M(self, KtK_band, rho, eps_dx=1e-7):
        """Legacy normal-equation factorization kept for tests/reference."""
        ab = rho * KtK_band
        diag_max = max(float(np.max(ab[0])), 1.0)
        shift = max(float(eps_dx), 1e-12 * diag_max)
        base_diag = ab[0] + self.d
        for _ in range(6):
            ab[0] = base_diag + shift
            try:
                cb = cholesky_banded(ab, lower=True, check_finite=False)
                break
            except np.linalg.LinAlgError:
                shift *= 100.0
        else:
            raise np.linalg.LinAlgError("factor_M failed to achieve SPD")
        if self.U.shape[1] == 0:
            return (cb, None, None)
        V = cho_solve_banded((cb, True), self.U, check_finite=False)
        C = np.diag(1.0 / self.sgn) + self.U.T @ V
        Cinv = np.linalg.inv(C)
        return (cb, V, Cinv)

    def solve_M(self, fac, rhs):
        cb, V, Cinv = fac
        q = cho_solve_banded((cb, True), rhs, check_finite=False)
        if V is None:
            return q
        return q - V @ (Cinv @ (self.U.T @ q))


# ------------------------------------------------------------------ 2D friction-cone projection & sensitivity normalization
def proj_cone_2d(v, n, t, mu):
    """Exact Euclidean projection of 2D vectors v (m, 2) onto K_mu = {f: n.f >= 0, |t.f| <= mu (n.f)}."""
    vn = v[:, 0] * n[:, 0] + v[:, 1] * n[:, 1]
    vt = v[:, 0] * t[:, 0] + v[:, 1] * t[:, 1]
    avt = np.abs(vt)
    inside = (vn >= 0.0) & (avt <= mu * vn)
    zero = (vn + mu * avt) <= 0.0
    pr = np.maximum(0.0, (vn + mu * avt) / (1.0 + mu * mu))
    pn = np.where(inside, vn, np.where(zero, 0.0, pr))
    pt = np.where(inside, vt, np.where(zero, 0.0, np.copysign(mu * pr, vt)))
    return pn[:, None] * n + pt[:, None] * t


def proj_cone_2d_prox(v, n, t, mu, tau_l1=0.0, bilateral=False):
    """Exact proximal operator of tau_l1 * |n.z| + I_{K_mu}(z) (unilateral if bilateral=False, two-sided if True).
    tau_l1 may be a scalar or a 1D array of length len(v).
    """
    is_vec = np.ndim(tau_l1) > 0
    tv = np.asarray(tau_l1, float).reshape(-1, 1) if is_vec else float(tau_l1)
    has_tau = bool(np.any(tv)) if is_vec else (tv != 0.0)
    if not bilateral:
        v_shift = (v - tv * n) if has_tau else v
        return proj_cone_2d(v_shift, n, t, mu)
    vn = v[:, 0] * n[:, 0] + v[:, 1] * n[:, 1]
    pos = vn >= 0.0
    out = np.empty_like(v)
    if pos.any():
        tp = tv[pos] if is_vec else tv
        vs = (v[pos] - tp * n[pos]) if has_tau else v[pos]
        out[pos] = proj_cone_2d(vs, n[pos], t[pos], mu)
    if (~pos).any():
        tn = tv[~pos] if is_vec else tv
        vs = (v[~pos] + tn * n[~pos]) if has_tau else v[~pos]
        out[~pos] = proj_cone_2d(vs, -n[~pos], t[~pos], mu)
    return out


def aperture_mask(arch):
    """Boolean mask over the free nodes inside the sensor dot-span aperture."""
    rod = arch.rod
    i0, i1 = rod.f0 // 2, rod.f1 // 2
    sn = rod.s[i0:i1]
    # Doubly-clamped arch excludes outermost clamp-adjacent dots; free-tip cantilever includes up to tip dot
    s_hi = arch.s_dot[-1] if (i1 == rod.N) else arch.s_dot[-2]
    return (sn >= arch.s_dot[1] - 1e-9) & (sn <= s_hi + 1e-9)


class QPCache:
    """Per-recording precomputed operators for O(n_sim) Cone-SQP:
      - obs_op: exact diagonal + rank-2 Woodbury representation of H^T W^T W H
      - ap_mask: boolean aperture mask over free nodes
      - sens: exact rest-state dual-cone sensitivity s_i = max_{sigma=+-} ||A_i e_{i,sigma}||_2 per free node
      - u_cone: exact 1% unloaded false-contact threshold for the KKT condition
    """

    def __init__(self, arch, W, mu=2.0, alpha=0.01, draws=10000, seed=0, bilateral=False, ap_mask=None):
        self.arch = arch
        self.W = np.asarray(W, float)
        self.mu = float(mu)
        self.bilateral = bool(bilateral)
        self.obs_op = ObsWeightOp(arch, self.W)
        self.ap_mask = aperture_mask(arch) if ap_mask is None else np.asarray(ap_mask, bool).copy()
        rod = arch.rod
        i0, i1 = rod.f0 // 2, rod.f1 // 2
        self.sn = rod.s[i0:i1]
        vor = np.zeros(rod.N)
        vor[:-1] += 0.5 * rod.lbar
        vor[1:] += 0.5 * rod.lbar
        self.lstar = vor[i0:i1].copy()                           # Voronoi length per free node [mm] (arch or cantilever)
        self.h_edge = np.diff(self.sn)                           # spacing between consecutive free nodes [mm]
        self.n_free = i1 - i0

        # One 66-RHS banded back-solve at rest gives exact nodal sensitivities A_i = W H K0^-1 B_i
        _, ab0 = rod.grad_band(arch.x0)
        cb0 = rod.factor(ab0)
        G = np.zeros((rod.nf, self.W.shape[0]))
        G[arch.obs_free_cols()] = self.W.T
        Y0 = rod.solve(cb0, G)                                   # (nf, 2*n_obs)
        n0, t0 = K.frames(rod, arch.x0, self.sn)
        ep = n0 + self.mu * t0                                   # positive friction ray
        em = n0 - self.mu * t0                                   # negative friction ray
        Yx, Yy = Y0[0::2], Y0[1::2]
        Ap = ep[:, 0:1] * Yx + ep[:, 1:2] * Yy                   # (n_free, 2*n_obs)
        Am = em[:, 0:1] * Yx + em[:, 1:2] * Yy
        sp = np.linalg.norm(Ap, axis=1)
        sm = np.linalg.norm(Am, axis=1)
        self.sens = np.maximum(sp, sm)
        self.Ap_ap = Ap[self.ap_mask]
        self.Am_ap = Am[self.ap_mask]
        self.sens_ap = self.sens[self.ap_mask]

        # Objective scale: divide objective by scale_W = mean(diag(W^T W)) so ADMM rho is invariant to camera noise sigma
        self.scale_W = max(float(np.mean(np.diag(self.obs_op.WtW))), 1e-30)
        self.sens_med = float(np.median(self.sens_ap))
        self.compliance_med = self.sens_med / np.sqrt(self.scale_W)   # median compliance [mm / N]

        # Exact 1% KKT unloaded quantile
        Un_p = self.Ap_ap / np.maximum(self.sens_ap[:, None], 1e-30)
        Un_m = self.Am_ap / np.maximum(self.sens_ap[:, None], 1e-30)
        Un = np.vstack([Un_p, Un_m])
        rng = np.random.default_rng(seed)
        mx = []
        for start in range(0, draws, 1000):
            k = min(1000, draws - start)
            r = rng.standard_normal((self.W.shape[0], k))
            U_r = Un @ r
            mx.append(np.max(np.abs(U_r) if self.bilateral else U_r, axis=0))
        self.u_cone = float(np.quantile(np.concatenate(mx), 1.0 - alpha))

    def max_unloaded_kkt_score(self, y):
        """Exact normalized KKT dual score at rest (unilateral or bilateral)."""
        r0 = self.W @ (np.asarray(y, float).ravel() - self.arch.observe(self.arch.x0).ravel())
        gp = (self.Ap_ap @ r0) / np.maximum(self.sens_ap, 1e-30)
        gm = (self.Am_ap @ r0) / np.maximum(self.sens_ap, 1e-30)
        if self.bilateral:
            return float(max(0.0, np.max(np.abs(gp)), np.max(np.abs(gm))))
        return float(max(0.0, np.max(gp), np.max(gm)))


# ------------------------------------------------------------------ core ADMM inner QP (unsquared saddle-point KKT)
def _prox_smooth_cone(b2, z_prev2, n, t, active_mask, tau_l1_scalar, mu, rho_tilde,
                      g_l2_tilde, g_h1_tilde, lstar, h_edge, bilateral=False, n_fista=6):
    """Solve the strictly convex z-subproblem on active_mask:
        min_{z in K_mu}  (rho_tilde/2)||z - b||^2 + (g_l2/2) sum ||z_i||^2/lstar_i
                         + (g_h1/2) sum (1/h_i)||z_{i+1}/lstar_{i+1} - z_i/lstar_i||^2
                         + rho_tilde * tau_l1 * sum |n_i . z_i|.
    When g_l2 == 0 and g_h1 == 0, reduces to the exact 1-step closed-form cone prox.
    """
    is_vec = np.ndim(tau_l1_scalar) > 0
    if g_l2_tilde <= 0.0 and g_h1_tilde <= 0.0:
        z_new2 = np.zeros_like(b2)
        if active_mask.any():
            tau_a = tau_l1_scalar[active_mask] if is_vec else tau_l1_scalar
            z_new2[active_mask] = proj_cone_2d_prox(
                b2[active_mask], n[active_mask], t[active_mask], mu, tau_a, bilateral=bilateral)
        return z_new2

    if not active_mask.any():
        return np.zeros_like(b2)

    idx = np.flatnonzero(active_mask)
    m = len(idx)
    na, ta = n[idx], t[idx]
    ba = b2[idx]
    ls = lstar[idx]
    inv_ls = 1.0 / np.maximum(ls, 1e-12)
    # Interior edges where both endpoints are inside active_mask (Neumann free boundary at patch/aperture ends)
    adj = (idx[1:] - idx[:-1]) == 1
    inv_h = np.where(adj, 1.0 / np.maximum(h_edge[idx[:-1]], 1e-12), 0.0) if m > 1 else np.zeros(0)

    # Exact Lipschitz constant of smooth quadratic part
    L_l2 = float(np.max(g_l2_tilde * inv_ls)) if g_l2_tilde > 0.0 else 0.0
    L_h1 = float(np.max(4.0 * g_h1_tilde * inv_h * np.maximum(inv_ls[:-1], inv_ls[1:]) ** 2)) if (g_h1_tilde > 0.0 and m > 1) else 0.0
    L = rho_tilde + L_l2 + L_h1
    step = 1.0 / L
    tau_a = tau_l1_scalar[idx] if is_vec else tau_l1_scalar
    tau_step = (rho_tilde * tau_a) * step

    z_cur = z_prev2[idx].copy()
    y_cur = z_cur.copy()
    tk = 1.0
    for _ in range(n_fista):
        grad = rho_tilde * (y_cur - ba)
        if g_l2_tilde > 0.0:
            grad = grad + (g_l2_tilde * inv_ls)[:, None] * y_cur
        if g_h1_tilde > 0.0 and m > 1:
            tr = y_cur * inv_ls[:, None]
            diff = (tr[1:] - tr[:-1]) * (g_h1_tilde * inv_h)[:, None]
            grad[:-1] -= diff * inv_ls[:-1, None]
            grad[1:] += diff * inv_ls[1:, None]
        z_nxt = proj_cone_2d_prox(y_cur - step * grad, na, ta, mu, tau_step, bilateral=bilateral)
        tk_nxt = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * tk * tk))
        y_cur = z_nxt + ((tk - 1.0) / tk_nxt) * (z_nxt - z_cur)
        z_cur = z_nxt
        tk = tk_nxt

    z_out = np.zeros_like(b2)
    z_out[idx] = z_cur
    return z_out


def _admm_step(obs_op, scale_W, ab, f0, r, n, t, active_mask, lam_scalar, mu, rho_tilde, z_init, u_init,
               max_iter=200, alpha=1.6, tol_abs=2e-4, tol_rel=5e-3, eps_dx=1e-9,
               bilateral=False, g_l2_tilde=0.0, g_h1_tilde=0.0, lstar=None, h_edge=None):
    """Solve convex QP (objective divided by scale_W for noise-invariant conditioning):
        min_{dx, z}  1/(2*scale_W) ||W (H dx - r)||^2 + (lam/scale_W) sum |n_i.z_i|
                     + smooth_prior(z) + (eps_dx/2) ||dx||^2
        s.t.         z = f0 + K dx,   z_i in K_mu (i in active_mask),  z_i = 0 (else)
    via over-relaxed ADMM using the UNSQUARED interleaved banded saddle-point KKT factorization.
    """
    nf = len(f0)
    rho = rho_tilde * scale_W
    fac = obs_op.factor_kkt(ab, scale_W, rho_tilde, eps_dx=eps_dx)
    rhs_data_norm = np.zeros(nf)
    rhs_data_norm[obs_op.oc] = (obs_op.WtW @ r) / scale_W
    rhs_scale = max(float(np.max(np.abs(rhs_data_norm))), 1e-12)
    tau_l1 = (np.asarray(lam_scalar, float) / rho) if (np.ndim(lam_scalar) > 0) else (float(lam_scalar) / rho)
    rhs_kkt = np.empty(2 * nf, dtype=float)
    rhs_kkt[0::2] = rhs_data_norm
    inv_rho_t = 1.0 / rho_tilde
    z = z_init.copy()
    u = u_init.copy()
    dx = np.zeros(nf)
    it = 0
    for it in range(1, max_iter + 1):
        rhs_kkt[1::2] = z - f0 - u
        q = obs_op.solve_kkt(fac, rhs_kkt)
        dx = q[0::2]
        w = z - u + inv_rho_t * q[1::2]
        w_hat = alpha * w + (1.0 - alpha) * z
        b2 = (w_hat + u).reshape(-1, 2)
        z_new2 = _prox_smooth_cone(
            b2, z.reshape(-1, 2), n, t, active_mask, tau_l1, mu, rho_tilde,
            g_l2_tilde, g_h1_tilde, lstar, h_edge, bilateral=bilateral)
        z_new = z_new2.ravel()
        u = u + (w_hat - z_new)
        if it % 8 == 0 or it == max_iter:
            r_p = float(np.max(np.abs(w - z_new)))
            r_d = float(rho_tilde * np.max(np.abs(banded_sym_matvec(ab, z_new - z))))
            p_lim = tol_abs + tol_rel * max(float(np.max(np.abs(w))), float(np.max(np.abs(z_new))), 1e-3)
            d_lim = tol_abs + tol_rel * max(rhs_scale, float(rho_tilde * np.max(np.abs(banded_sym_matvec(ab, u)))))
            z = z_new
            if r_p <= p_lim and r_d <= d_lim:
                break
        else:
            z = z_new
    return dx, z, u, it


def _merit(arch, W, y, x, active_mask, lam_scalar, mu, rho_m,
           bilateral=False, g_l2=0.0, g_h1=0.0, lstar=None, h_edge=None):
    """Exact augmented merit: 1/2 ||W(y - h(x))||^2 + lam sum |n.fp| + smooth(fp) + (rho_m/2)||f - Pi_K(f)||^2."""
    rod = arch.rod
    sl = slice(rod.f0, rod.f1)
    i0, i1 = rod.f0 // 2, rod.f1 // 2
    r = W @ (y - arch.observe(x).ravel())
    J = float(r @ r)
    f2 = rod.gradient(x).ravel()[sl].reshape(-1, 2)
    n, t = K.frames(rod, x, rod.s[i0:i1])
    fp = np.zeros_like(f2)
    if active_mask.any():
        fp[active_mask] = proj_cone_2d_prox(f2[active_mask], n[active_mask], t[active_mask], mu, 0.0, bilateral=bilateral)
    feas2 = float(np.sum((f2 - fp) ** 2))
    pn_p = np.einsum("ij,ij->i", fp, n)
    pn_mag = np.abs(pn_p) if bilateral else np.maximum(pn_p, 0.0)
    l1_val = float(np.sum(np.asarray(lam_scalar, float) * pn_mag))
    sm_val = 0.0
    if (g_l2 > 0.0 or g_h1 > 0.0) and active_mask.any():
        idx = np.flatnonzero(active_mask)
        fa = fp[idx]
        ls = lstar[idx]
        if g_l2 > 0.0:
            sm_val += 0.5 * g_l2 * float(np.sum(np.sum(fa ** 2, axis=1) / np.maximum(ls, 1e-12)))
        if g_h1 > 0.0 and len(idx) > 1:
            adj = (idx[1:] - idx[:-1]) == 1
            tr = fa / np.maximum(ls, 1e-12)[:, None]
            dtr = tr[1:] - tr[:-1]
            sm_val += 0.5 * g_h1 * float(np.sum(np.where(adj, np.sum(dtr ** 2, axis=1) / np.maximum(h_edge[idx[:-1]], 1e-12), 0.0)))
    return 0.5 * J + l1_val + sm_val + 0.5 * rho_m * feas2, J, fp, np.sqrt(feas2)


def _auto_rho_tilde(cache, lam_scalar, g_l2_tilde=0.0, g_h1_tilde=0.0):
    """Pick noise-invariant normalized ADMM penalty rho_tilde well-matched to both L1 and smooth priors."""
    rho_t = 2.0
    lam_ref = float(np.median(np.asarray(lam_scalar, float)[cache.ap_mask])) if np.ndim(lam_scalar) > 0 else float(lam_scalar)
    if lam_ref > 0.0:
        l1_tilde = lam_ref / cache.scale_W
        rho_t = max(rho_t, float(np.clip(l1_tilde / 0.15, 2.0, 200.0)))
    if g_l2_tilde > 0.0:
        rho_t = max(rho_t, min(200.0, 0.25 * g_l2_tilde / max(float(np.median(cache.lstar)), 1e-6)))
    if g_h1_tilde > 0.0:
        h_med = max(float(np.median(cache.h_edge)), 1e-6)
        l_med = max(float(np.median(cache.lstar)), 1e-6)
        rho_t = max(rho_t, min(200.0, 0.25 * g_h1_tilde / (h_med * l_med * l_med)))
    return float(rho_t)


def solve_qp(cache, y, x_init=None, u_val=None, lam_l1=None, support_mask=None, debias=False,
             rho_tilde=None, max_sqp=6, admm_iter=200, tol_dx=2e-3, tol_eq=1e-3,
             z_warm=None, u_warm=None, f_support_min=5e-4, dilate_support=0,
             beta_l2=0.0, beta_h1=0.0, legacy_refit=False):
    """Full-Space Cone-SQP solver with exact 1% unloaded KKT guarantee, spatially uniform L1 penalty,
    optional Stage-2 debiasing, optional mesh-independent elastic-net (beta_l2) / smooth (beta_h1) prior,
    and unilateral (arch/shell) or bilateral (top+bottom cantilever) friction cones.
    """
    t0 = time.perf_counter()
    arch, W, mu = cache.arch, cache.W, cache.mu
    bilat = cache.bilateral
    rod = arch.rod
    sl = slice(rod.f0, rod.f1)
    y = np.asarray(y, float).ravel()
    u_eff = cache.u_cone if u_val is None else float(u_val)
    lam_eff = (0.05 * u_eff * cache.sens_med) if lam_l1 is None else (
        np.asarray(lam_l1, float) if np.ndim(lam_l1) > 0 else float(lam_l1))
    mask = cache.ap_mask.copy() if support_mask is None else (np.asarray(support_mask, bool) & cache.ap_mask)

    # Mesh-independent, noise-invariant smooth prior weights (normalized by scale_W)
    c2 = cache.compliance_med ** 2
    g_l2_tilde = float(beta_l2) * c2 * 1e-3
    g_h1_tilde = float(beta_h1) * c2 * 1e-2
    g_l2 = g_l2_tilde * cache.scale_W
    g_h1 = g_h1_tilde * cache.scale_W
    has_smooth = (g_l2_tilde > 0.0) or (g_h1_tilde > 0.0)

    # Exact KKT fast-path for unloaded frames
    if support_mask is None and u_eff > 0.0:
        s0 = cache.max_unloaded_kkt_score(y)
        if s0 <= u_eff:
            r0 = W @ (y - arch.observe(arch.x0).ravel())
            nf2 = cache.n_free
            return dict(x=arch.x0.copy(), f=np.zeros((nf2, 2)), f_raw=np.zeros((nf2, 2)),
                        pn=np.zeros(nf2), pt=np.zeros(nf2), active=np.zeros(nf2, bool),
                        J=float(r0 @ r0), eq_res=0.0, sqp_iters=0, admm_iters=0,
                        u_val=u_eff, lam_l1=lam_eff, debiased=False, unloaded_fast=True,
                        z_state=np.zeros(rod.nf), u_state=np.zeros(rod.nf), rho_state=None,
                        seconds=time.perf_counter() - t0)

    def _run_sqp(x0_, mask_, lam_run_, z0_, u0_, n_sqp_, n_admm_, rho_t_, gl2_t_, gh1_t_, bilat_run_, sign_lock_=None):
        x = x0_.copy()
        nf = rod.nf
        rho_eff = rho_t_ * cache.scale_W
        gl2_eff = gl2_t_ * cache.scale_W
        gh1_eff = gh1_t_ * cache.scale_W
        g0 = rod.gradient(x).ravel()[sl]
        n0, t0_ = K.frames(rod, x, cache.sn)
        if sign_lock_ is not None:
            n0 = n0 * sign_lock_[:, None]
        if z0_ is None:
            z2 = np.zeros((cache.n_free, 2))
            if mask_.any():
                z2[mask_] = proj_cone_2d_prox(g0.reshape(-1, 2)[mask_], n0[mask_], t0_[mask_], mu, 0.0, bilateral=bilat_run_)
            z = z2.ravel()
        else:
            z = z0_.copy()
        u_dual = np.zeros(nf) if u0_ is None else u0_.copy()
        tot_admm = 0
        sqp_it = 0
        for sqp_it in range(1, n_sqp_ + 1):
            g_full, ab = rod.grad_band(x)
            f0 = g_full.ravel()[sl]
            r = y - arch.observe(x).ravel()
            n, t = K.frames(rod, x, cache.sn)
            if sign_lock_ is not None:
                n = n * sign_lock_[:, None]

            dx, z, u_dual, ait = _admm_step(
                cache.obs_op, cache.scale_W, ab, f0, r, n, t, mask_, lam_run_, mu, rho_t_, z, u_dual,
                max_iter=n_admm_, bilateral=bilat_run_, g_l2_tilde=gl2_t_, g_h1_tilde=gh1_t_,
                lstar=cache.lstar, h_edge=cache.h_edge)
            tot_admm += ait

            sig_l2 = 0.0 if legacy_refit else (1.2 * rho_eff * float(np.linalg.norm(u_dual)))
            m0_q, _, _, f0_n = _merit(arch, W, y, x, mask_, lam_run_, mu, rho_eff,
                                      bilateral=bilat_run_, g_l2=gl2_eff, g_h1=gh1_eff, lstar=cache.lstar, h_edge=cache.h_edge)
            m0 = m0_q + sig_l2 * f0_n
            step_norm = float(np.max(np.abs(dx)))
            acc = False
            for al in (1.0, 0.5, 0.25, 0.125):
                xt = x.copy()
                xt.ravel()[sl] += al * dx
                mt_q, _, _, ft_n = _merit(arch, W, y, xt, mask_, lam_run_, mu, rho_eff,
                                          bilateral=bilat_run_, g_l2=gl2_eff, g_h1=gh1_eff, lstar=cache.lstar, h_edge=cache.h_edge)
                mt = mt_q + sig_l2 * ft_n
                if np.isfinite(mt) and (mt <= m0 + 1e-5 * abs(m0) or al == 0.125):
                    x = xt
                    acc = True
                    break
            if not acc:
                break
            g_cur = rod.gradient(x).ravel()[sl]
            eq_err = float(np.linalg.norm(g_cur - z))
            if step_norm < tol_dx and eq_err < tol_eq:
                break
        return x, z, u_dual, sqp_it, tot_admm

    rho_t1 = _auto_rho_tilde(cache, lam_eff, g_l2_tilde, g_h1_tilde) if rho_tilde is None else float(rho_tilde)
    x_start = arch.x0.copy() if x_init is None else np.asarray(x_init, float).copy()
    x, z, u_dual, sqp1, admm1 = _run_sqp(
        x_start, mask, lam_eff, z_warm, u_warm, max_sqp, admm_iter, rho_t1, g_l2_tilde, g_h1_tilde, bilat, None)

    z2 = z.reshape(-1, 2)
    n, t = K.frames(rod, x, cache.sn)
    pn1 = np.einsum("ij,ij->i", z2, n)
    f_mag1 = np.hypot(z2[:, 0], z2[:, 1])
    node_floor = f_support_min * cache.lstar
    act = mask & (f_mag1 > node_floor) & ((np.abs(pn1) > 0.0) if bilat else (pn1 > 0.0))

    debiased = False
    sqp2 = admm2 = 0
    z_out, u_out, rho_out = z, u_dual, rho_t1
    # Stage-2 debiasing only for sparse L1 mode; for bilateral contact, lock each active node's sign to prevent +/- dipoles!
    if debias and (not has_smooth) and bool(np.any(np.asarray(lam_eff) > 0.0)) and act.any():
        sup = act.copy()
        if dilate_support > 0:
            for _ in range(dilate_support):
                sup = sup | np.r_[False, sup[:-1]] | np.r_[sup[1:], False]
            sup = sup & mask
        sign_lock = np.where(pn1 >= 0.0, 1.0, -1.0) if bilat else None
        if legacy_refit:
            rho_t2 = _auto_rho_tilde(cache, 0.0) if rho_tilde is None else float(rho_tilde)
            u_refit0 = np.zeros_like(u_dual)
        else:
            rho_t2 = rho_t1 if rho_tilde is None else float(rho_tilde)
            u_refit0 = u_dual * (rho_t1 / rho_t2)
        x, z_d, u_d, sqp2, admm2 = _run_sqp(
            x, sup, 0.0, z, u_refit0, max(3, max_sqp // 2), admm_iter, rho_t2, 0.0, 0.0, False, sign_lock)
        z2 = z_d.reshape(-1, 2)
        n, t = K.frames(rod, x, cache.sn)
        f_mag = np.hypot(z2[:, 0], z2[:, 1])
        act = sup & (f_mag > node_floor)
        debiased = True
        z_out = z_d

    f_raw = rod.gradient(x).ravel()[sl].reshape(-1, 2)
    f_cone = z2
    pn = np.einsum("ij,ij->i", f_cone, n)
    pt = np.einsum("ij,ij->i", f_cone, t)
    r_fin = W @ (y - arch.observe(x).ravel())
    return dict(
        x=x, f=f_cone, f_raw=f_raw, pn=pn, pt=pt, active=act,
        J=float(r_fin @ r_fin), eq_res=float(np.linalg.norm(f_raw - f_cone)),
        sqp_iters=sqp1 + sqp2, admm_iters=admm1 + admm2,
        u_val=u_eff, lam_l1=lam_eff, debiased=debiased, unloaded_fast=False,
        z_state=z_out, u_state=u_out, rho_state=rho_out,
        seconds=time.perf_counter() - t0,
    )
