"""
The one-number diagnostic: which is simpler, the expensive field or its error?

    python compressibility.py

For each study, take the seven training snapshots of the fine field and of
the discrepancy, subtract each matrix's own mean column, and report the share
of the centred energy held by the first singular vector, then the cumulative
share for 1 to 6 modes. The side with the larger mode-1 share is the easier
one to interpolate with a handful of patterns.

Also reports how much of the UNcentred discrepancy energy sits in the mean
column, since "5 modes hold 99 %" refers to the centred part only.

Writes data/compressibility.json.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from svd_delta import STUDIES, load_study  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "data")


def spectrum(snaps):
    mu = snaps.mean(1, keepdims=True)
    s = np.linalg.svd(snaps - mu, compute_uv=False)
    e = s ** 2
    return dict(mode1=float(e[0] / e.sum()),
                cumulative=[float(v) for v in np.cumsum(e) / e.sum()],
                mean_share_of_total=float((mu ** 2).sum() * snaps.shape[1] / (snaps ** 2).sum()))


def main():
    out = []
    for key in ("A", "B"):
        st = load_study(key, n_modes=5, verbose=False)
        f, d, c = spectrum(st["cp_hf"]), spectrum(st["delta"]), spectrum(st["cp_lf_mapped"])
        print("%s  fine field mode 1 %.1f %%   discrepancy mode 1 %.1f %%   coarse field mode 1 %.1f %%"
              % (STUDIES[key]["name"], 100 * f["mode1"], 100 * d["mode1"], 100 * c["mode1"]))
        print("    discrepancy: mean column holds %.1f %% of total energy; centred cumulative %s"
              % (100 * d["mean_share_of_total"], ", ".join("%.1f" % (100 * v) for v in d["cumulative"][:6])))
        out.append(dict(study=key, fine=f, discrepancy=d, coarse=c))
    json.dump(out, open(os.path.join(OUT, "compressibility.json"), "w"), indent=1)
    print("wrote data/compressibility.json")


if __name__ == "__main__":
    main()
