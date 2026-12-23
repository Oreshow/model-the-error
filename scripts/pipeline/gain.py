"""
Does a learned correction gain beat alpha = 1?

    python gain.py            # both studies
    python gain.py A

The correction is applied as  Cp_LF + alpha * Delta_hat(psi).  The main
pipeline fixes alpha = 1. This is the scaling factor rho of Kennedy and
O'Hagan (2001) and of co-kriging (Forrester et al. 2007), so the question
"why not fit it" is a fair one.

Three parts, per study:

  oracle   at each holdout, the least-squares alpha given the true fine field:
           alpha* = <Delta_hat, Delta_true> / ||Delta_hat||^2.  A ceiling, not
           a method, because it needs the answer.
  loo      leave each training angle out, rebuild the basis on the other six,
           predict that angle, and take its alpha. Seven (psi, alpha) pairs
           that can be fitted without the holdouts.
  learned  fit alpha from the loo pairs three ways (one global value, linear
           in psi, quadratic in psi), with and without the two endpoint angles
           whose loo prediction is an extrapolation. Score each at the
           holdouts against alpha = 1.

Writes data/gain_{A,B}.json.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from svd_delta import (  # noqa: E402
    HOLDOUT_ANGLES, STUDIES, TRAIN_ANGLES, DeltaSurrogate,
    apply_map, load_study, load_surface,
)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "data")
T = [float(a) for a in TRAIN_ANGLES]
HOLD = [float(a) for a in HOLDOUT_ANGLES]


def rmse(a, b):
    return float(np.sqrt(((a - b) ** 2).mean()))


def best_alpha(d_hat, d_true):
    return float(d_hat @ d_true / (d_hat @ d_hat))


def run(key):
    cfg = STUDIES[key]
    study = load_study(key, n_modes=5, verbose=False)
    sur = study["surrogate"]
    delta = study["delta"]
    print("=" * 78)
    print(cfg["name"])

    # oracle at the holdouts
    hold = {}
    for h in HOLD:
        _, cp_hf = load_surface(cfg["hf_dir"], h)
        _, cp_lf_raw = load_surface(cfg["lf_dir"], h)
        cp_lf = apply_map(cp_lf_raw, study["map_idx"], study["map_w"])
        d_true, d_hat = cp_hf - cp_lf, sur.predict_delta(h)
        a_star = best_alpha(d_hat, d_true)
        hold[h] = dict(cp_hf=cp_hf, cp_lf=cp_lf, d_hat=d_hat,
                       alpha_star=a_star,
                       rmse_1=rmse(cp_lf + d_hat, cp_hf),
                       rmse_star=rmse(cp_lf + a_star * d_hat, cp_hf))
    print("\n  oracle gain at the holdouts")
    for h in HOLD:
        r = hold[h]
        print("    psi %5.2f  alpha* %.4f   RMSE alpha=1 %.5f   RMSE alpha* %.5f   (%.2fx)"
              % (h, r["alpha_star"], r["rmse_1"], r["rmse_star"], r["rmse_1"] / r["rmse_star"]))

    # leave-one-out gains across the training angles
    loo = []
    for i, p in enumerate(T):
        keep = [j for j in range(len(T)) if j != i]
        s = DeltaSurrogate(np.array(T)[keep], delta[:, keep], 5)
        d_hat, d_true = s.predict_delta(p), delta[:, i]
        loo.append(dict(psi=p, alpha=best_alpha(d_hat, d_true), norm=float(np.linalg.norm(d_hat)),
                        kind="extrap" if i in (0, len(T) - 1) else "interp",
                        rmse_1=rmse(d_hat, d_true), rmse_star=rmse(best_alpha(d_hat, d_true) * d_hat, d_true)))
    print("\n  leave-one-out gains")
    for r in loo:
        print("    psi %5.2f  %-6s alpha %.4f   residual RMSE alpha=1 %.5f   alpha* %.5f"
              % (r["psi"], r["kind"], r["alpha"], r["rmse_1"], r["rmse_star"]))

    # fit alpha(psi) from the loo pairs and score at the holdouts
    fits = []
    for use in ("all", "interior"):
        pts = [r for r in loo if use == "all" or r["kind"] == "interp"]
        x = np.array([r["psi"] for r in pts]); y = np.array([r["alpha"] for r in pts])
        wgt = np.array([r["norm"] for r in pts]) ** 2          # weight by correction energy
        for name, deg in (("global", 0), ("linear", 1), ("quadratic", 2)):
            c = np.polyfit(x, y, deg, w=np.sqrt(wgt))
            f = np.poly1d(c)
            score = {}
            for h in HOLD:
                r = hold[h]
                a = float(f(h))
                score[str(h)] = dict(alpha=a, rmse=rmse(r["cp_lf"] + a * r["d_hat"], r["cp_hf"]))
            fits.append(dict(points=use, form=name, coeffs=[float(v) for v in c], holdouts=score))
    print("\n  learned gain, scored at the holdouts (RMSE; alpha = 1 gives %s)"
          % ", ".join("%.5f" % hold[h]["rmse_1"] for h in HOLD))
    for f in fits:
        print("    %-9s %-10s " % (f["points"], f["form"]) +
              "   ".join("psi %.2f alpha %.3f RMSE %.5f" % (float(h), s["alpha"], s["rmse"]) for h, s in f["holdouts"].items()))

    best = min(fits, key=lambda f: sum(s["rmse"] for s in f["holdouts"].values()))
    base = sum(hold[h]["rmse_1"] for h in HOLD)
    print("    best learned form: %s / %s, summed RMSE %.5f against %.5f for alpha = 1 -> %s"
          % (best["points"], best["form"], sum(s["rmse"] for s in best["holdouts"].values()), base,
             "learned gain helps" if sum(s["rmse"] for s in best["holdouts"].values()) < base else "alpha = 1 stands"))

    out = dict(study=key,
               oracle=[dict(psi=h, alpha_star=hold[h]["alpha_star"], rmse_1=hold[h]["rmse_1"], rmse_star=hold[h]["rmse_star"]) for h in HOLD],
               loo=loo, fits=fits)
    json.dump(out, open(os.path.join(OUT, f"gain_{key}.json"), "w"), indent=1)
    print(f"  wrote data/gain_{key}.json")


if __name__ == "__main__":
    keys = [k for k in sys.argv[1:] if k in STUDIES] or ["A", "B"]
    for k in keys:
        run(k)
