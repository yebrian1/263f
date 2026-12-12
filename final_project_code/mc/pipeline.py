"""The full estimator: Stage 1-2 (coarse NNLS, centroids, linear refinement), Stage 3 (SlideGN), the count decision
(removal chain; prune-then-verify or top-down) and Stage 4 (adjoint scan, split or add).

estimate() returns the final contacts and, for evaluation and ablations from a single run, the intermediate results:
the Stage 2 seeds, the Stage 3 fit, the removal chain with both counting rules, the contacts before Stage 4 and the
Stage 4 history, with the time spent in each stage.
"""
import time
import numpy as np

from . import stage1 as S1
from . import slide as SL
from . import count as CT
from . import scan as SC


def estimate(arch, W, y, sens, grid, tau, fine, count_rule="verify", stage4=True, scan_variant="projected",
             scan_branch="distance", q0="exact", refine=True, frame="interp", count_cap=None, **slide_opts):
    """count_cap: at most this many contacts (known-count evaluation on real data); None = free count."""
    y = np.asarray(y, float).ravel(); t = {}; t0 = time.perf_counter()
    d = W @ (y - arch.observe(arch.x0).ravel())
    st2 = S1.stage2(sens, grid, d, tau, refine=refine)
    seeds = st2["contacts"]; t["stage12"] = time.perf_counter() - t0; t1 = time.perf_counter()
    if seeds:
        r3 = SL.slide_gn(arch, W, y, [c[0] for c in seeds], [c[1] for c in seeds], frame=frame, **slide_opts)
        fit3 = dict(s=r3["s"], p=r3["p"], r=r3["r"], x=r3["x"], J=r3["J"], valid=r3["valid"]); reason3 = r3["reason"]
    else:
        fit3 = CT.zero_fit(arch, W, y); reason3 = "no seeds"
    t["stage3"] = time.perf_counter() - t1; t1 = time.perf_counter()
    levels = CT.removal_chain(arch, W, y, fit3, frame=frame, **slide_opts)
    ks = CT.decide(levels, tau)
    k = ks[count_rule]
    if count_cap is not None:
        k = max([c for c in levels if c <= min(k, count_cap)], default=0)
    pre4 = levels[k]; t["count"] = time.perf_counter() - t1; t1 = time.perf_counter()
    room = 4 if count_cap is None else count_cap - len(pre4["s"])
    if stage4 and room > 0:
        final, hist4 = SC.stage4(arch, W, y, pre4, fine, tau, variant=scan_variant, branch=scan_branch, max_add=room,
                                 split_radius=3.0 * grid.h, q0=q0, frame=frame, **slide_opts)
    else:
        final, hist4 = pre4, []
    t["stage4"] = time.perf_counter() - t1; t["total"] = time.perf_counter() - t0
    contacts = lambda f: list(zip(np.asarray(f["s"]).tolist(), np.asarray(f["p"]).tolist()))
    return dict(contacts=contacts(final), J=float(final["J"]), valid=bool(final.get("valid", True)), x=final["x"],
                r=np.asarray(final.get("r", np.zeros(len(final["s"]))), float).tolist(),
                seeds=seeds, stage3=contacts(fit3), stage3_reason=reason3, chain_J={k: levels[k]["J"] for k in sorted(levels)},
                counts=dict(stage2=len(seeds), stage3=len(fit3["s"]), topdown=ks["topdown"], verify=ks["verify"], final=len(final["s"])),
                topdown=contacts(levels[ks["topdown"]]), verify=contacts(levels[ks["verify"]]), stage4=hist4, seconds=t)
