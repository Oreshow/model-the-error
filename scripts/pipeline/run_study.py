"""
Run one study end to end and print its results.

    python run_study.py A          # mesh refinement
    python run_study.py B          # steady -> transient
    python run_study.py A B        # both
    python run_study.py A --modes 3

For every held-out yaw angle this reports R2 raw, R2 corrected, NRMSE and
the error cut.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from svd_delta import (  # noqa: E402
    HOLDOUT_ANGLES, STUDIES, TRAIN_ANGLES,
    evaluate_holdout, load_study,
)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "data")


def report(key: str, n_modes: int = 5) -> dict:
    cfg = STUDIES[key]
    print("=" * 78)
    print(f"{cfg['name']}")
    print(f"  question : {cfg['question']}")
    print(f"  Delta    : {cfg['delta_absorbs']}")
    print("=" * 78)

    study = load_study(key, n_modes=n_modes)
    sur = study["surrogate"]

    # ---- how compressible is the discrepancy? ----------------------------
    print("\n  singular values of the mean-subtracted Delta")
    print("    mode      sigma    cumulative energy")
    for i, (sv, en) in enumerate(zip(sur.sigma, sur.energy), 1):
        mark = "  <- basis truncated here" if i == sur.n_modes else ""
        print(f"    {i:4d} {sv:10.4f} {100 * en:14.2f}%{mark}")

    # ---- how big is the discrepancy, angle by angle? ---------------------
    print("\n  Delta magnitude across the training sweep")
    print(f"    {'psi':>6} {'RMS':>9} {'||D||/||Cp_HF||':>17} {'min':>9} {'max':>9}")
    for j, a in enumerate(TRAIN_ANGLES):
        d = study["delta"][:, j]
        frac = np.linalg.norm(d) / np.linalg.norm(study["cp_hf"][:, j])
        print(f"    {a:6.2f} {np.sqrt((d ** 2).mean()):9.4f} {100 * frac:16.2f}% "
              f"{d.min():+9.3f} {d.max():+9.3f}")

    # ---- the prospective test -------------------------------------------
    print("\n  PROSPECTIVE HOLDOUT — angles never seen by the basis or the splines")
    hdr = (f"    {'psi':>6} {'R2 raw':>9} {'R2 corr':>9} {'NRMSE raw':>11} "
           f"{'NRMSE corr':>11} {'RMSE raw':>10} {'RMSE corr':>10} {'cut':>8}")
    print(hdr)
    print("    " + "-" * (len(hdr) - 4))

    rows = []
    for psi in HOLDOUT_ANGLES:
        r = evaluate_holdout(study, float(psi))
        print(f"    {r['psi']:6.2f} {r['raw']['r2']:9.4f} {r['corrected']['r2']:9.4f} "
              f"{100 * r['raw']['nrmse']:10.2f}% {100 * r['corrected']['nrmse']:10.2f}% "
              f"{r['raw']['rmse']:10.4f} {r['corrected']['rmse']:10.4f} "
              f"{100 * r['cut']:7.1f}%")
        rows.append(dict(
            psi=r["psi"],
            r2_raw=r["raw"]["r2"], r2_corrected=r["corrected"]["r2"],
            nrmse_raw=r["raw"]["nrmse"], nrmse_corrected=r["corrected"]["nrmse"],
            rmse_raw=r["raw"]["rmse"], rmse_corrected=r["corrected"]["rmse"],
            max_abs_corrected=r["corrected"]["max_abs"],
            cut=r["cut"],
        ))

    # ---- did we hit the targets set in the plan? -------------------------
    worst_r2 = min(x["r2_corrected"] for x in rows)
    worst_nrmse = max(x["nrmse_corrected"] for x in rows)
    print(f"\n    target R2 > 0.99      -> worst corrected R2    = {worst_r2:.4f}  "
          f"{'PASS' if worst_r2 > 0.99 else 'FAIL'}")
    print(f"    target NRMSE < 1%     -> worst corrected NRMSE = {100 * worst_nrmse:.2f}%  "
          f"{'PASS' if worst_nrmse < 0.01 else 'FAIL'}")

    # ---- cost ------------------------------------------------------------
    speedup = cfg["hf_wall_s"] / cfg["lf_wall_s"]
    print(f"\n  cost: LF {cfg['lf_wall_s']:.0f} s/angle vs HF {cfg['hf_wall_s']:.0f} s/angle "
          f"-> {speedup:.1f}x  (reconstruction is < 0.1 s)")

    payload = dict(
        study=key, name=cfg["name"], question=cfg["question"],
        lf=cfg["lf_label"], hf=cfg["hf_label"],
        n_modes=sur.n_modes, captured_energy=sur.captured_energy,
        singular_values=sur.sigma.tolist(), energy=sur.energy.tolist(),
        train_angles=TRAIN_ANGLES.tolist(),
        map_mean_nn_mm=float(1000 * study["map_dist"][:, 0].mean()),
        lf_wall_s=cfg["lf_wall_s"], hf_wall_s=cfg["hf_wall_s"], speedup=speedup,
        holdouts=rows,
    )
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"study{key}_results.json")
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"\n  wrote {os.path.relpath(path, ROOT)}\n")
    return payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("studies", nargs="*", default=["A", "B"],
                    help="which studies to run (default: A B)")
    ap.add_argument("--modes", type=int, default=5)
    args = ap.parse_args()

    for key in args.studies:
        if key not in STUDIES:
            raise SystemExit(f"unknown study '{key}' (have {list(STUDIES)})")
        report(key, n_modes=args.modes)


if __name__ == "__main__":
    main()
