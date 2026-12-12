"""Tracking mode for video: each frame warm-starts from the previous frame's contacts and shape.

Per frame:
  cold  (first frame, or recovery): the full pipeline, Stages 1-4 with the count decision.
  warm  Stage 3 from the previous contacts and shape (no Stages 1-2, no load pre-fit), then
        - lift-off guard: if the weakest contact's linearized drop cost (its whitened signal squared) is below 2 tau,
          run the count decision (removal chain) so a lifted probe does not linger as a ghost;
        - Stage 4 (adjoint scan, split or add) for contacts that appeared or separated;
        - recovery: redo the frame cold if the warm Stage 3 fit is not valid (singular tangent, stiffness, no
          convergence), if it dropped every contact, or if it ends with no contact while the misfit per coordinate is
          above `spike` (10) noise units squared.
Every frame reports its mode and its time, split by part, so warm and cold costs can be compared.
"""
import time
import numpy as np

from . import pipeline as PL
from . import slide as SL
from . import count as CT
from . import scan as SC
from . import reselect as RS


def track_frame(arch, W, y, sens, grid, tau, fine, prev=None, count_cap=None, spike=10.0, reselect=True, y_prev=None,
                substeps=(0.25, 0.5, 0.75, 1.0), **slide_opts):
    """One frame. prev: dict(s, p, x) of the previous frame, or None. Returns dict(contacts, s, p, x, J, valid, mode,
    seconds{...}, guard, stage4)."""
    t0 = time.perf_counter(); sec = {}

    def cold(reason):
        res = PL.estimate(arch, W, y, sens, grid, tau, fine, count_cap=count_cap, reselect=reselect, **slide_opts)
        s = np.array([c[0] for c in res["contacts"]]); p = np.array([c[1] for c in res["contacts"]]); q = np.asarray(res["r"], float)
        sec_c = {f"cold_{k}": v for k, v in res["seconds"].items() if k != "total"}
        sec_c["total"] = time.perf_counter() - t0
        return dict(contacts=res["contacts"], s=s, p=p, r=q, x=res["x"], J=res["J"], valid=res["valid"], mode="cold",
                    reason=reason, seconds=sec_c, guard=False, stage4=res["stage4"])

    if prev is None:
        return cold("first frame")
    t1 = time.perf_counter()
    if len(prev["s"]):
        r = SL.slide_gn(arch, W, y, prev["s"], prev["p"], x_start=prev["x"], r_init=prev.get("r"), **{**slide_opts, "prefit": False})
        if not r["valid"] and y_prev is not None:
            # sub-step between the previous frame's shape and this one (both real shapes, so the path in between is close
            # to physical), each step warm-started: a frame-to-frame continuation instead of a cold restart
            st = dict(s=prev["s"], p=prev["p"], r=prev.get("r"), x=prev["x"]); ok_all = True
            for lam in substeps:
                y_l = np.asarray(y_prev, float) + lam * (np.asarray(y, float) - np.asarray(y_prev, float))
                r = SL.slide_gn(arch, W, y_l, st["s"], st["p"], x_start=st["x"], r_init=st["r"], **{**slide_opts, "prefit": False})
                if not r["valid"] or len(r["s"]) == 0:
                    ok_all = False
                    break
                st = dict(s=r["s"], p=r["p"], r=r["r"], x=r["x"])
            if not ok_all:
                return cold(f"warm fit and sub-steps failed: {r['reason']}")
        if not r["valid"]:
            return cold(f"warm fit failed: {r['reason']}")
        if len(r["s"]) == 0:                                 # every contact dropped while loaded before: re-detect
            return cold("warm fit dropped every contact")
        fit = dict(s=r["s"], p=r["p"], r=r["r"], x=r["x"], J=r["J"], valid=r["valid"])
    else:
        fit = CT.zero_fit(arch, W, y)
    if reselect and len(fit["s"]):                          # one bent-state re-selection pass
        fit, _ = RS.reselect(arch, W, y, fine, fit, passes=1, **slide_opts)
    sec["stage3"] = time.perf_counter() - t1; t1 = time.perf_counter()
    guard = False
    if len(fit["s"]):
        sig = CT.contact_signal(arch, W, fit["x"], fit["s"], fit["p"], r=fit.get("r") if slide_opts.get("mu", 0.0) > 0 else None)
        if float(np.min(sig) ** 2) < 2.0 * tau:
            guard = True
            levels = CT.removal_chain(arch, W, y, fit, **slide_opts)
            k = CT.decide(levels, tau)["verify"]
            fit = levels[max([c for c in levels if c <= k], default=0)]
    sec["guard"] = time.perf_counter() - t1; t1 = time.perf_counter()
    room = 4 if count_cap is None else count_cap - len(fit["s"])
    hist4 = []
    if room > 0:
        fit, hist4 = SC.stage4(arch, W, y, fit, fine, tau, max_add=room, split_radius=3.0 * grid.h, **slide_opts)
    room = 4 if count_cap is None else count_cap - len(fit["s"])
    if reselect and room > 0:
        cand, h_ = RS.reselect(arch, W, y, fine, fit, k=len(fit["s"]) + 1, tau=tau, passes=1, **slide_opts)
        if h_ and h_[0].get("accepted"):
            fit = cand
    if len(fit["s"]) == 0 and fit["J"] > spike * len(y):    # no contact left but the misfit is far above noise
        return cold("no contact but misfit far above noise")
    sec["stage4"] = time.perf_counter() - t1; sec["total"] = time.perf_counter() - t0
    s, p = np.asarray(fit["s"], float), np.asarray(fit["p"], float); q = np.asarray(fit.get("r", np.zeros(len(s))), float)
    return dict(contacts=list(zip(s.tolist(), p.tolist())), s=s, p=p, r=q, x=fit["x"], J=float(fit["J"]),
                valid=bool(fit.get("valid", True)), mode="warm", reason="", seconds=sec, guard=guard, stage4=hist4)