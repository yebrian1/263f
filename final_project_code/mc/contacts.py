"""Point contacts ("pins") at continuous material positions on the rod's edges.

A pin k sits at material arc length s_k (mm, measured along the natural lengths from node 0). It lies on the edge
e = (i, i+1) with s_i <= s_k < s_{i+1} and barycentric coordinate xi_k = (s_k - s_i) / lbar_e. Its force is
    f_k = p_k n(s_k) + pt_k t(s_k)           (p_k >= 0 normal push, pt_k tangential friction; n = R t, inward),
shared by the edge's two nodes with linear shape functions (consistent virtual work):
    F_i += (1 - xi_k) f_k,   F_{i+1} += xi_k f_k.
The frame t(s), n(s) of the deformed strip at the pin is one of two choices:
    frame="interp" (default)  t(s) = normalize((1 - xi) tau_i + xi tau_{i+1}), with the node tangents
                              tau_i = normalize(t_{i-1} + t_i) built from the unit edge tangents t_e. Continuous in s,
                              so the force, the shape and the misfit change continuously as a pin slides across nodes.
    frame="edge"              t(s) = t_e, the tangent of the pin's edge (the method document's eq. 11). The force
                              direction jumps by the node's turning angle when a pin crosses a node (about 2-5% of the
                              force on the arch), and the misfit jumps with it. Kept as an ablation baseline.
Derivatives used by the method (all exact, checked against finite differences in tests/test_contacts.py):
    dF/dp_k, dF/dpt_k     the same split of n and t;
    dF/ds_k               the force dipole -f_k / lbar_e at node i and +f_k / lbar_e at node i+1, plus (interp frame)
                          the turning of the frame along the edge, (1 - xi, xi) df_k/dxi / lbar_e;
    dF/dx                 the follower terms from the rotating frame (unsymmetric), for an exact Newton tangent. With
                          the interp frame they couple nodes i-1 .. i+2, still inside the half-bandwidth of 5 dofs.
All functions take arrays s, p, pt of length m (m = 0 is allowed).
"""
import numpy as np

R_INWARD = np.array([[0.0, 1.0], [-1.0, 0.0]])          # n = R t (rotation by -90 deg)


def domain(rod):
    """Allowed material positions: from the left foot (last left clamp node) to the right foot (first right clamp node)."""
    return rod.s[rod.n_clamp - 1], rod.s[rod.N - rod.n_clamp]


def locate(rod, s):
    """Edge index e and barycentric coordinate xi in [0, 1] for material positions s, clipped to the strip: only the
    edges between the two feet (the clamps' ghost edges are never used), so the right foot itself is the last strip
    edge with xi = 1."""
    lo, hi = domain(rod)
    s = np.clip(np.asarray(s, float), lo, hi)
    e = np.clip(np.searchsorted(rod.s, s, side="right") - 1, rod.n_clamp - 1, rod.N - rod.n_clamp - 1)
    return e, (s - rod.s[e]) / rod.lbar[e]


def frames(x, e):
    """Unit tangent t, inward normal n and length L of edges e in configuration x (N, 2)."""
    d = x[e + 1] - x[e]; L = np.linalg.norm(d, axis=-1)
    t = d / L[..., None]
    return t, t @ R_INWARD.T, L


def _interp_parts(x, e, xi):
    """Pieces of the interpolated frame at pins on edges e with coordinates xi: edge tangents and lengths of edges
    e-1, e, e+1, node tangents tau_e, tau_{e+1} and their unnormalized sums, the interpolated tangent and its sum."""
    tm, _, Lm = frames(x, e - 1); t0, _, L0 = frames(x, e); tp, _, Lp = frames(x, e + 1)
    na = tm + t0; nb = t0 + tp
    ta = na / np.linalg.norm(na, axis=-1)[..., None]; tb = nb / np.linalg.norm(nb, axis=-1)[..., None]
    mu = (1 - xi)[:, None] * ta + xi[:, None] * tb
    tau = mu / np.linalg.norm(mu, axis=-1)[..., None]
    return dict(tm=tm, t0=t0, tp=tp, Lm=Lm, L0=L0, Lp=Lp, na=na, nb=nb, ta=ta, tb=tb, mu=mu, tau=tau)


def pin_frames(rod, x, e, xi, frame="interp"):
    """Tangent t and inward normal n at the pins."""
    if frame == "edge":
        t, n, _ = frames(x, e)
        return t, n
    t = _interp_parts(x, e, xi)["tau"]
    return t, t @ R_INWARD.T


def _proj(v):
    """(I - u u^T) / |v| for each row v, u = v / |v|: the derivative of v / |v|."""
    L = np.linalg.norm(v, axis=-1); u = v / L[:, None]
    return (np.eye(2)[None] - u[:, :, None] * u[:, None, :]) / L[:, None, None]


def forces(rod, x, s, p, pt=None, frame="interp"):
    """Nodal contact forces F (N, 2)."""
    x = np.asarray(x, float); F = np.zeros((rod.N, 2))
    s = np.atleast_1d(s)
    if s.size == 0:
        return F
    p = np.atleast_1d(p).astype(float); pt = np.zeros_like(p) if pt is None else np.atleast_1d(pt).astype(float)
    e, xi = locate(rod, s); t, n = pin_frames(rod, x, e, xi, frame)
    f = p[:, None] * n + pt[:, None] * t
    np.add.at(F, e, (1.0 - xi)[:, None] * f)
    np.add.at(F, e + 1, xi[:, None] * f)
    return F


def force_derivatives(rod, x, s, p, pt=None, frame="interp"):
    """Derivatives of the nodal forces w.r.t. each pin's parameters, as full-length vectors (m, 2N):
    returns dF_dp, dF_dpt, dF_ds."""
    x = np.asarray(x, float); s = np.atleast_1d(s); m = s.size; N2 = 2 * rod.N
    out = [np.zeros((m, N2)) for _ in range(3)]
    if m == 0:
        return tuple(out)
    p = np.atleast_1d(p).astype(float); pt = np.zeros_like(p) if pt is None else np.atleast_1d(pt).astype(float)
    e, xi = locate(rod, s); t, n = pin_frames(rod, x, e, xi, frame)
    f = p[:, None] * n + pt[:, None] * t
    lb = rod.lbar[e][:, None]
    if frame == "edge":
        dfdxi = np.zeros_like(f)
    else:                                                               # frame turning along the edge
        q = _interp_parts(x, e, xi)
        dtau = np.einsum("kab,kb->ka", _proj(q["mu"]), q["tb"] - q["ta"])
        dfdxi = p[:, None] * (dtau @ R_INWARD.T) + pt[:, None] * dtau
    k = np.arange(m)
    for arr, vec_i, vec_j in ((out[0], (1 - xi)[:, None] * n, xi[:, None] * n),
                              (out[1], (1 - xi)[:, None] * t, xi[:, None] * t),
                              (out[2], (-f + (1 - xi)[:, None] * dfdxi) / lb, (f + xi[:, None] * dfdxi) / lb)):
        arr[k, 2 * e] += vec_i[:, 0]; arr[k, 2 * e + 1] += vec_i[:, 1]
        arr[k, 2 * e + 2] += vec_j[:, 0]; arr[k, 2 * e + 3] += vec_j[:, 1]
    return tuple(out)


def follower_entries(rod, x, s, p, pt=None, frame="interp"):
    """dF/dx of the contact forces as sparse entries (rows, cols, vals) over full dofs: the rotation of each pin's
    frame with the deformation. Unsymmetric; zero when all forces are zero."""
    x = np.asarray(x, float); s = np.atleast_1d(s)
    if s.size == 0:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    p = np.atleast_1d(p).astype(float); pt = np.zeros_like(p) if pt is None else np.atleast_1d(pt).astype(float)
    e, xi = locate(rod, s)
    A = p[:, None, None] * R_INWARD[None] + pt[:, None, None] * np.eye(2)[None]       # df/dt
    if frame == "edge":
        t, _, L = frames(x, e)
        P = (np.eye(2)[None] - t[:, :, None] * t[:, None, :]) / L[:, None, None]     # dt/dd_e
        blocks = [(e, -P), (e + 1, P)]
    else:
        q = _interp_parts(x, e, xi)
        Pm, P0, Pp = _proj(q["tm"] * q["Lm"][:, None]), _proj(q["t0"] * q["L0"][:, None]), _proj(q["tp"] * q["Lp"][:, None])
        Qa, Qb, Q = _proj(q["na"]), _proj(q["nb"]), _proj(q["mu"])
        w0, w1 = (1 - xi)[:, None, None], xi[:, None, None]
        Gm = Q @ (w0 * Qa) @ Pm                                                       # through edge e-1
        G0 = Q @ (w0 * Qa + w1 * Qb) @ P0                                             # through edge e
        Gp = Q @ (w1 * Qb) @ Pp                                                       # through edge e+1
        blocks = [(e - 1, -Gm), (e, Gm - G0), (e + 1, G0 - Gp), (e + 2, Gp)]
    rows, cols, vals = [], [], []
    for node_w, w in ((e, 1.0 - xi), (e + 1, xi)):                                   # force on node e (1-xi), e+1 (xi)
        for node_d, dt in blocks:
            blk = w[:, None, None] * (A @ dt)
            for a in range(2):
                for b in range(2):
                    rows.append(2 * node_w + a); cols.append(2 * node_d + b); vals.append(blk[:, a, b])
    return np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)