"""
Does the SVD earn its keep, or is the correction mostly a constant offset?

    python ablation.py

Background
----------
The basis is built on the MEAN-SUBTRACTED discrepancy: for each surface point
we take the average Delta across the seven training angles, subtract it, and
decompose what is left. The mean is added back at reconstruction time.

That is standard POD practice, but it has a consequence worth being explicit
about: the mean field carries ~82% of Delta's total energy. So the reported
"5 modes hold 99.4% of the energy" refers to 99.4% of the *fluctuating* part,
not of the full discrepancy.

Which invites the obvious challenge: if the mean is most of it, why not just
add the mean and skip the SVD entirely? This script answers that by evaluating
the holdouts with 0 modes (mean only) through to the full basis.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from svd_delta import (  # noqa: E402
    HOLDOUT_ANGLES, STUDIES, apply_map, error_cut, load_study, load_surface, metrics,
)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def energy_split(delta: np.ndarray) -> dict:
    """How much of Delta is the yaw-independent mean vs the part modes describe."""
    mu = delta.mean(1)
    fluc = delta - mu[:, None]
    e_tot = float(np.sum(delta ** 2))
    e_mean = float(np.sum(np.repeat(mu[:, None], delta.shape[1], 1) ** 2))
    e_fluc = float(np.sum(fluc ** 2))
    return dict(
        total=e_tot, mean=e_mean, fluctuation=e_fluc,
        mean_frac=e_mean / e_tot, fluc_frac=e_fluc / e_tot,
        mean_rms=float(np.sqrt((mu ** 2).mean())),
        fluc_rms=float(np.sqrt((fluc ** 2).mean())),
    )


def run(key: str) -> dict:
    cfg = STUDIES[key]
    study = load_study(key, n_modes=6, verbose=False)
    sur = study["surrogate"]

    print("=" * 74)
    print(f"{cfg['name']}")
    print("=" * 74)

    split = energy_split(study["delta"])
    print("\n  Where the discrepancy's energy actually lives")
    print(f"    yaw-independent mean field : {100 * split['mean_frac']:5.2f}%   "
          f"(RMS {split['mean_rms']:.4f})")
    print(f"    yaw-varying fluctuation    : {100 * split['fluc_frac']:5.2f}%   "
          f"(RMS {split['fluc_rms']:.4f})")
    print(f"\n    -> the reported '{100 * sur.captured_energy:.2f}% energy' is "
          f"{sur.n_modes} modes of the FLUCTUATING part only")

    print("\n  Holdout accuracy vs number of modes retained")
    print(f"    {'psi':>6} {'basis':>7} {'R2':>9} {'NRMSE':>9} {'RMSE':>9} {'cut':>8}")
    print("    " + "-" * 54)

    rows = []
    for psi in HOLDOUT_ANGLES:
        _, lf_raw = load_surface(cfg["lf_dir"], float(psi))
        _, hf = load_surface(cfg["hf_dir"], float(psi))
        lf = apply_map(lf_raw, study["map_idx"], study["map_w"])
        m_raw = metrics(lf, hf)
        print(f"    {psi:6.2f} {'raw LF':>7} {m_raw['r2']:9.4f} "
              f"{100 * m_raw['nrmse']:8.2f}% {m_raw['rmse']:9.4f} {'-':>8}")

        per_psi = []
        for r in range(0, sur.n_modes + 1):
            if r == 0:
                delta_pred = sur.mean
            else:
                modal = np.array([sur.splines[k](float(psi)) for k in range(r)])
                delta_pred = sur.U[:, :r] @ modal + sur.mean
            m = metrics(lf + delta_pred, hf)
            cut = error_cut(m_raw["rmse"], m["rmse"])
            label = "mean" if r == 0 else f"+{r} mode" + ("s" if r > 1 else "")
            print(f"    {'':>6} {label:>7} {m['r2']:9.4f} {100 * m['nrmse']:8.2f}% "
                  f"{m['rmse']:9.4f} {100 * cut:7.1f}%")
            per_psi.append(dict(modes=r, r2=m["r2"], nrmse=m["nrmse"],
                                rmse=m["rmse"], cut=cut))

        mean_only = per_psi[0]
        five = per_psi[5] if len(per_psi) > 5 else per_psi[-1]
        gain = mean_only["rmse"] / five["rmse"]
        print(f"    {'':>6} {'':>7} -> modes cut the residual a further "
              f"{gain:.1f}x beyond the constant offset\n")

        rows.append(dict(psi=float(psi), raw=m_raw, sweep=per_psi,
                         mode_gain_over_mean=gain))

    return dict(study=key, name=cfg["name"], energy_split=split, holdouts=rows)


def main():
    out = [run(k) for k in ("A", "B")]

    print("=" * 74)
    print("Summary — what the modes add on top of a plain bias correction")
    print("=" * 74)
    print(f"  {'study':>6} {'psi':>6} {'mean only':>11} {'5 modes':>10} {'gain':>8}")
    for o in out:
        for h in o["holdouts"]:
            mo = h["sweep"][0]
            fv = h["sweep"][5] if len(h["sweep"]) > 5 else h["sweep"][-1]
            print(f"  {o['study']:>6} {h['psi']:6.2f} {100 * mo['cut']:10.1f}% "
                  f"{100 * fv['cut']:9.1f}% {h['mode_gain_over_mean']:7.1f}x")

    path = os.path.join(ROOT, "data", "ablation_results.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\n  wrote {os.path.relpath(path, ROOT)}")


if __name__ == "__main__":
    main()
