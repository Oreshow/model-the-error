"""
How much error does the LF-to-HF mesh mapping itself introduce?

    python map_check.py

The discrepancy is formed on the HF point set after the LF field is resampled
onto it by inverse-distance weighting over four neighbours. If that resampling
were rough, part of the "discrepancy" would be interpolation error rather than
solver error. Two checks, per study and per training angle:

  round trip   map the HF field onto the LF points and back onto the HF
               points with the same IDW scheme, and compare with the original.
               Two resamplings, so an upper bound on one.
  smoothness   the RMS of the mapped LF field's difference from a second
               mapping with k = 8 neighbours. Sensitivity of Delta to the
               choice of k.

Both are reported as RMSE in Cp and as a fraction of the discrepancy RMS at
the same angle. Writes data/map_check.json.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from svd_delta import STUDIES, TRAIN_ANGLES, apply_map, build_map, load_surface  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "data")


def rms(a):
    return float(np.sqrt((a ** 2).mean()))


def main():
    out = []
    for key in "AB":
        cfg = STUDIES[key]
        pts_lf, _ = load_surface(cfg["lf_dir"], 0.0)
        pts_hf, _ = load_surface(cfg["hf_dir"], 0.0)
        idx_lh, w_lh, _ = build_map(pts_lf, pts_hf)          # LF points -> HF points (the pipeline's map)
        idx_hl, w_hl, _ = build_map(pts_hf, pts_lf)          # HF points -> LF points
        idx8, w8, _ = build_map(pts_lf, pts_hf, k=8)
        rows = []
        for psi in TRAIN_ANGLES:
            _, hf = load_surface(cfg["hf_dir"], float(psi))
            _, lf = load_surface(cfg["lf_dir"], float(psi))
            lf_on_hf = apply_map(lf, idx_lh, w_lh)
            delta = hf - lf_on_hf
            trip = apply_map(apply_map(hf, idx_hl, w_hl), idx_lh, w_lh)
            rt = rms(trip - hf)
            # one way: the HF field sampled at the nearest HF point to each LF point (no
            # smoothing on the way down), then mapped onto the HF points once by the
            # pipeline's IDW. A field sharper than any LF field can be, so an upper bound
            # on the single resampling the pipeline performs.
            one = apply_map(hf[idx_hl[:, 0]], idx_lh, w_lh)
            ow = rms(one - hf)
            k8 = rms(apply_map(lf, idx8, w8) - lf_on_hf)
            rows.append(dict(psi=float(psi), delta_rms=rms(delta), roundtrip_rmse=rt, oneway_rmse=ow, k8_rmse=k8,
                             roundtrip_frac=rt / rms(delta), oneway_frac=ow / rms(delta), k8_frac=k8 / rms(delta)))
        print("%s: one-way bound %.4f to %.4f Cp (%.0f to %.0f %% of Delta RMS); round trip %.4f to %.4f (%.0f to %.0f %%); k=8 sensitivity %.4f to %.4f (%.0f to %.0f %%)"
              % (cfg["name"], min(r["oneway_rmse"] for r in rows), max(r["oneway_rmse"] for r in rows),
                 100 * min(r["oneway_frac"] for r in rows), 100 * max(r["oneway_frac"] for r in rows),
                 min(r["roundtrip_rmse"] for r in rows), max(r["roundtrip_rmse"] for r in rows),
                 100 * min(r["roundtrip_frac"] for r in rows), 100 * max(r["roundtrip_frac"] for r in rows),
                 min(r["k8_rmse"] for r in rows), max(r["k8_rmse"] for r in rows),
                 100 * min(r["k8_frac"] for r in rows), 100 * max(r["k8_frac"] for r in rows)))
        out.append(dict(study=key, rows=rows))
    json.dump(out, open(os.path.join(OUT, "map_check.json"), "w"), indent=1)
    print("wrote data/map_check.json")


if __name__ == "__main__":
    main()
