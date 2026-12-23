"""
Study C: is the delta correction the best use of the same expensive runs?

    python study_c.py            # both studies
    python study_c.py A

Three experiments, each run for Study A and Study B, each comparing three
predictions of the fine field at a target angle:

  raw        the coarse solve at the target angle, mapped onto the fine surface
  interp     POD of the FINE snapshots, coefficients splined in yaw, no coarse
             solve at the target angle at all
  delta      POD of (fine minus coarse), added to the coarse solve at the target

1. Leave-one-out over the seven training angles plus the two prospective
   holdouts: nine targets. 0 and 15 degrees are extrapolation, the rest are
   interpolation.                                   -> data/studyC_loo_{A,B}.json
2. Fixed expensive-run budgets of 3, 4, 5 and 7 angles spread across the
   sweep, scored at the two holdouts.               -> data/studyC_budget_{A,B}.json
3. Every subset of the training angles of size 2 to 6, scored at every angle
   not in the subset, split into interpolation and extrapolation.
                                                    -> data/studyC_subsets_{A,B}.json

Both models get the same expensive runs. The basis keeps min(5, N - 1) modes
and uses the same cubic-spline coefficient fit as the main pipeline.
"""
from __future__ import annotations

import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from svd_delta import (  # noqa: E402
    HOLDOUT_ANGLES, STUDIES, TRAIN_ANGLES, DeltaSurrogate,
    apply_map, build_map, load_surface,
)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "data")

T = [float(a) for a in TRAIN_ANGLES]
HOLD = [float(a) for a in HOLDOUT_ANGLES]
ALL = sorted(T + HOLD)
BUDGETS = {3: [T[0], T[3], T[6]],
           4: [T[0], T[2], T[4], T[6]],
           5: [T[0], T[1], T[3], T[5], T[6]],
           7: T}


def rmse(a, b):
    return float(np.sqrt(((a - b) ** 2).mean()))


def r2(pred, truth):
    return float(1 - ((pred - truth) ** 2).sum() / ((truth - truth.mean()) ** 2).sum())


def load_fields(key):
    """{psi: (fine Cp, coarse Cp mapped onto the fine surface)} for all nine angles."""
    cfg = STUDIES[key]
    pts_lf, _ = load_surface(cfg["lf_dir"], T[0])
    pts_hf, _ = load_surface(cfg["hf_dir"], T[0])
    idx, w, _ = build_map(pts_lf, pts_hf)
    cp = {}
    for psi in ALL:
        _, hf = load_surface(cfg["hf_dir"], psi)
        _, lf = load_surface(cfg["lf_dir"], psi)
        cp[psi] = (np.asarray(hf, float), apply_map(np.asarray(lf, float), idx, w))
    return cp


def three_ways(cp, train, target):
    """RMSE of raw, interp and delta at one target from one training set."""
    train = sorted(train)
    nm = min(5, len(train) - 1)
    interp = DeltaSurrogate(train, np.column_stack([cp[p][0] for p in train]), nm)
    delta = DeltaSurrogate(train, np.column_stack([cp[p][0] - cp[p][1] for p in train]), nm)
    truth, coarse = cp[target]
    return dict(raw=rmse(coarse, truth),
                pod=rmse(interp.predict_delta(target), truth),
                delta=rmse(coarse + delta.predict_delta(target), truth),
                r2_pod=r2(interp.predict_delta(target), truth),
                r2_delta=r2(coarse + delta.predict_delta(target), truth))


def leave_one_out(cp):
    rows = []
    cases = [(t, [x for x in T if x != t]) for t in T] + [(h, T) for h in HOLD]
    for target, train in cases:
        kind = "extrap" if target in (T[0], T[-1]) else "interp"
        m = three_ways(cp, train, target)
        rows.append(dict(target=target, kind=kind, raw=m["raw"], pod=m["pod"], delta=m["delta"],
                         win="delta" if m["delta"] < m["pod"] else "POD"))
    return rows


def budgets(cp):
    out = []
    for n, ang in BUDGETS.items():
        res = {h: three_ways(cp, ang, h) for h in HOLD}
        out.append(dict(N=n, angles=sorted(ang), holdouts=[dict(psi=h, **res[h]) for h in HOLD]))
    return out


def subsets(cp):
    rows = []
    for n in range(2, 7):
        for sub in itertools.combinations(T, n):
            sub = sorted(sub)
            for q in ALL:
                if q in sub:
                    continue
                kind = "interp" if sub[0] <= q <= sub[-1] else "extrap"
                m = three_ways(cp, sub, q)
                rows.append(dict(N=n, subset=sub, q=q, kind=kind,
                                 raw=m["raw"], pod=m["pod"], delta=m["delta"]))
    return rows


def summarise_subsets(rows):
    print("    %-3s %-7s %-6s %-10s %-10s %-10s %s"
          % ("N", "kind", "cases", "med interp", "med delta", "med raw", "delta wins"))
    for n in range(2, 7):
        for kind in ("interp", "extrap"):
            sel = [r for r in rows if r["N"] == n and r["kind"] == kind]
            if not sel:
                continue
            wins = sum(1 for r in sel if r["delta"] < r["pod"])
            print("    %-3d %-7s %-6d %-10.5f %-10.5f %-10.5f %d/%d"
                  % (n, kind, len(sel), np.median([r["pod"] for r in sel]),
                     np.median([r["delta"] for r in sel]), np.median([r["raw"] for r in sel]),
                     wins, len(sel)))


def run(key):
    print("=" * 78)
    print(STUDIES[key]["name"])
    cp = load_fields(key)

    print("\n  1. leave-one-out, nine targets")
    loo = leave_one_out(cp)
    print("    %-7s %-7s %-9s %-9s %-9s %s" % ("target", "kind", "raw", "interp", "delta", "winner"))
    for r in loo:
        print("    %-7.2f %-7s %-9.5f %-9.5f %-9.5f %s" % (r["target"], r["kind"], r["raw"], r["pod"], r["delta"], r["win"]))
    wins = sum(1 for r in loo if r["win"] == "delta")
    print("    delta wins %d of %d" % (wins, len(loo)))

    print("\n  2. expensive-run budgets, scored at the holdouts")
    bud = budgets(cp)
    print("    %-3s %-8s %-9s %-9s %-9s %-9s" % ("N", "psi", "raw", "interp", "delta", "winner"))
    for b in bud:
        for h in b["holdouts"]:
            print("    %-3d %-8.2f %-9.5f %-9.5f %-9.5f %s"
                  % (b["N"], h["psi"], h["raw"], h["pod"], h["delta"], "delta" if h["delta"] < h["pod"] else "interp"))

    print("\n  3. every subset of the training angles")
    sub = subsets(cp)
    summarise_subsets(sub)

    json.dump(loo, open(os.path.join(OUT, f"studyC_loo_{key}.json"), "w"), indent=1)
    json.dump(bud, open(os.path.join(OUT, f"studyC_budget_{key}.json"), "w"), indent=1)
    json.dump(sub, open(os.path.join(OUT, f"studyC_subsets_{key}.json"), "w"), indent=1)
    print(f"\n  wrote data/studyC_loo_{key}.json, studyC_budget_{key}.json, studyC_subsets_{key}.json")


if __name__ == "__main__":
    keys = [k for k in sys.argv[1:] if k in STUDIES] or ["A", "B"]
    for k in keys:
        run(k)
