"""
The edge of the sweep, and the symmetry fix.

    python reflection.py            # both studies
    python reflection.py A

Hold 0 degrees out and predict it from the six angles 2.5 to 15. The target is
then outside the training range and the correction extrapolates. Then mirror
every training discrepancy field left to right: a body at -psi is the mirror
image of the body at +psi, so each solved field is a free sample on the far
side of zero, six angles become twelve, and zero sits in the middle.

Reports, per study, the RMSE at 0 degrees for: no correction, the correction
trained on 2.5 to 15, the correction with the mirrored set, and the same two
for the single-fidelity interpolation baseline. Also the symmetry floor: the
RMSE between the fine solve at 0 degrees and its own mirror image, which no
mirrored method can beat.

Writes data/reflection_{A,B}.json and figures/study{A,B}/14_reflection_psi0_five_modes.png.
The basis keeps 5 modes throughout, as in the main pipeline.
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from svd_delta import (  # noqa: E402
    STUDIES, TRAIN_ANGLES, DeltaSurrogate, apply_map, build_map, load_surface,
)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "data")
FIG = os.path.join(ROOT, "figures")
SURF, INK, INK2 = "white", "#0b0b0b", "#52514e"
T = [float(a) for a in TRAIN_ANGLES]


def rmse(a, b):
    return float(np.sqrt(((a - b) ** 2).mean()))


def basis(angles, snaps):
    order = np.argsort(angles)
    return DeltaSurrogate(np.asarray(angles, float)[order], snaps[:, order], 5)


def topview(ax, pts, vals, vmin, vmax, title):
    o = np.argsort(pts[:, 2])
    sc = ax.scatter(pts[o, 0], pts[o, 1], c=vals[o], cmap="coolwarm", vmin=vmin, vmax=vmax,
                    s=3, marker="s", lw=0)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, loc="left", fontsize=7.5, color=INK, pad=4)
    return sc


def run(key):
    cfg = STUDIES[key]
    pts_lf, _ = load_surface(cfg["lf_dir"], T[0])
    pts_hf, _ = load_surface(cfg["hf_dir"], T[0])
    idx, w, _ = build_map(pts_lf, pts_hf)
    pts = np.asarray(pts_hf, float)

    hi, lo = {}, {}
    for p in T:
        _, h = load_surface(cfg["hf_dir"], p)
        _, l = load_surface(cfg["lf_dir"], p)
        hi[p] = np.asarray(h, float)
        lo[p] = apply_map(np.asarray(l, float), idx, w)

    # left-right mirror of the fine point set, by nearest neighbour
    mm = pts.copy(); mm[:, 1] *= -1.0
    mdist, mir = cKDTree(pts).query(mm, k=1)

    train = [p for p in T if p != 0.0]
    d_plain = basis(train, np.column_stack([hi[p] - lo[p] for p in train]))
    f_plain = basis(train, np.column_stack([hi[p] for p in train]))
    ang_r = train + [-p for p in train]
    d_refl = basis(ang_r, np.column_stack([hi[p] - lo[p] for p in train] + [(hi[p] - lo[p])[mir] for p in train]))
    f_refl = basis(ang_r, np.column_stack([hi[p] for p in train] + [hi[p][mir] for p in train]))

    truth, coarse = hi[0.0], lo[0.0]
    c_plain = coarse + d_plain.predict_delta(0.0)
    c_refl = coarse + d_refl.predict_delta(0.0)
    res = dict(
        study=key,
        mirror_match_mm=dict(mean=float(1000 * mdist.mean()), max=float(1000 * mdist.max())),
        raw=rmse(coarse, truth),
        delta_extrapolated=rmse(c_plain, truth),
        delta_reflected=rmse(c_refl, truth),
        interp_extrapolated=rmse(f_plain.predict_delta(0.0), truth),
        interp_reflected=rmse(f_refl.predict_delta(0.0), truth),
        symmetry_floor=rmse(truth, truth[mir]),
    )
    print("=" * 78)
    print(cfg["name"] + ", psi = 0 held out")
    print("  mirror point match: mean %.3f mm, max %.3f mm" % (res["mirror_match_mm"]["mean"], res["mirror_match_mm"]["max"]))
    print("  no correction            %.4f" % res["raw"])
    print("  delta, trained 2.5 to 15 %.4f" % res["delta_extrapolated"])
    print("  delta, mirrored set      %.4f   (%.1fx lower)" % (res["delta_reflected"], res["delta_extrapolated"] / res["delta_reflected"]))
    print("  interp, trained 2.5 to 15 %.4f" % res["interp_extrapolated"])
    print("  interp, mirrored set     %.4f" % res["interp_reflected"])
    print("  symmetry floor           %.4f" % res["symmetry_floor"])
    json.dump(res, open(os.path.join(OUT, f"reflection_{key}.json"), "w"), indent=1)

    V = 0.32
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 1.75), dpi=300); fig.patch.set_facecolor(SURF)
    panels = ((coarse - truth, "no correction\nRMSE %.3f" % res["raw"]),
              (c_plain - truth, "trained on 2.5° to 15°\nRMSE %.3f" % res["delta_extrapolated"]),
              (c_refl - truth, "mirrored training set\nRMSE %.3f" % res["delta_reflected"]))
    for ax, (v, t) in zip(axes, panels):
        sc = topview(ax, pts, v, -V, V, t)
    cb = fig.colorbar(sc, ax=axes, fraction=0.02, pad=0.05)
    cb.set_label("ΔCp", color=INK2, fontsize=7.5); cb.outline.set_visible(False); cb.ax.tick_params(colors=INK2, length=0, labelsize=7)
    fig.text(0.01, 1.04, "Study %s · ψ = 0° held out · top view, one scale" % key, ha="left", va="bottom", fontsize=8.5, color=INK)
    out = os.path.join(FIG, f"study{key}", "14_reflection_psi0_five_modes.png")
    fig.savefig(out, facecolor=SURF, bbox_inches="tight"); plt.close(fig)
    print(f"  wrote data/reflection_{key}.json and {os.path.relpath(out, ROOT)}")


if __name__ == "__main__":
    keys = [k for k in sys.argv[1:] if k in STUDIES] or ["A", "B"]
    for k in keys:
        run(k)
