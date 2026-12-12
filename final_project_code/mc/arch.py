"""The simulated strip: a clamped prestressed arch at the nominal benchtop geometry.

Layout (as in the analysis pipeline): 35 dots, dot 0 and dot 34 at the clamp feet; `refine` rod edges per dot interval;
one ghost node `ghost` mm inside each clamp, along the clamp direction, so that the two fixed nodes at each end (ghost,
foot) set the clamp angle. With refine = 5: N = 173 nodes, 169 of them free (338 free dofs). Observed dots: 1..33
(the two feet are fixed and carry no information), so 66 observed coordinates.

The rest shape is the equilibrium with no contact (and the optional weight). Dots sit on the centreline: real data are
first corrected for the dot offsets (see the dataset's CALIBRATION.md), so this is the right observation model.
"""
from dataclasses import dataclass, field
import numpy as np

from .rod import Rod
from . import solve

DEFAULTS = dict(n_dots=35, length=172.28, refine=5, feet=((-49.6, 0.0), (49.6, 0.0)), clamp_deg=(84.6, 91.8),
                ghost=1.0, E=0.719947 * 1.31, width=25.0, thickness=3.0, plane_strain=False, weight_per_mm=0.0)


@dataclass
class Arch:
    rod: Rod
    x0: np.ndarray                 # rest equilibrium, all nodes (N, 2)
    dot_nodes: np.ndarray          # node of every dot (n_dots,)
    obs_nodes: np.ndarray          # nodes of the observed dots (n_dots - 2,)
    s_dot: np.ndarray              # material arc length of every dot
    cfg: dict = field(default_factory=dict)

    @property
    def n_obs(self):
        return len(self.obs_nodes)

    def observe(self, x):
        """Observed dot positions (n_obs, 2)."""
        return np.asarray(x)[self.obs_nodes]

    def obs_dofs(self):
        """Full-dof indices of the observed coordinates, in the order of observe(x).ravel()."""
        return np.ravel(np.column_stack([2 * self.obs_nodes, 2 * self.obs_nodes + 1]))

    def obs_free_cols(self):
        """The same coordinates as columns of the free block (observed dots are all free nodes)."""
        return self.obs_dofs() - self.rod.f0


def stiffness(cfg):
    E = cfg["E"] / (1 - 0.25) if cfg["plane_strain"] else cfg["E"]
    return E * cfg["width"] * cfg["thickness"], E * cfg["width"] * cfg["thickness"] ** 3 / 12.0


def build_arch(**overrides):
    cfg = {**DEFAULTS, **overrides}
    n, r = cfg["n_dots"], cfg["refine"]
    strip = np.full((n - 1) * r, cfg["length"] / ((n - 1) * r))
    lbar = np.r_[cfg["ghost"], strip, cfg["ghost"]]
    th = np.radians(np.asarray(cfg["clamp_deg"], float)); e = np.c_[np.cos(th), np.sin(th)]
    fL, fR = np.asarray(cfg["feet"], float)
    x_cl = np.array([fL - cfg["ghost"] * e[0], fL, fR, fR - cfg["ghost"] * e[1]])
    EA, EI = stiffness(cfg)
    rod = Rod(lbar, EA, EI, x_cl, n_clamp=2, weight_per_mm=cfg["weight_per_mm"])
    # rough start: a half-ellipse through the feet, then the rest equilibrium
    t = np.linspace(np.pi, 0.0, len(strip) + 1)
    half = 0.5 * (fR[0] - fL[0]); mid = 0.5 * (fR + fL)
    start = np.c_[mid[0] + half * np.cos(t), mid[1] + 66.0 * np.sin(t)]
    x_start = rod.full(start[1:-1].ravel())
    x0, ok, info = solve.equilibrium(rod, x_start, max_step=5.0, max_iter=200)
    if not ok:
        raise RuntimeError(f"rest shape did not converge: {info}")
    dot_nodes = 1 + r * np.arange(n)
    return Arch(rod=rod, x0=x0, dot_nodes=dot_nodes, obs_nodes=dot_nodes[1:-1], s_dot=rod.s[dot_nodes], cfg=cfg)
