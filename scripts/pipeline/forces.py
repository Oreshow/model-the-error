"""
Integrate the surface pressure field into lift and drag coefficients.

    python forces.py            # both studies
    python forces.py A

At every angle in the sweep the fine (truth) field, the mapped coarse field,
and the corrected field are integrated on the fine surface. At the two
holdouts the single-fidelity interpolation of the fine solves (Study C's
baseline) is integrated as well.

Pressure forces only. The surface exports carry no wall shear stress, so skin
friction is absent and the absolute drag sits below the force-function-object
values in data/manifests. Every curve here is computed the same way, so the
comparison between them is fair. Cell Cp is the average of the point values on
each face (point_data_to_cell_data), which handles the mixed polygon surface.

Writes data/forces_{A,B}.json.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pyvista as pv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from svd_delta import (  # noqa: E402
    AREF, HOLDOUT_ANGLES, STUDIES, TRAIN_ANGLES, DeltaSurrogate,
    _index_surface_dir, apply_map, load_study, load_surface,
)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "data")
ALL = [float(a) for a in np.sort(np.concatenate([TRAIN_ANGLES, HOLDOUT_ANGLES]))]
T = [float(a) for a in TRAIN_ANGLES]


def cell_geometry(path):
    """Outward unit normals and areas per cell of the fine surface."""
    m = pv.read(path)
    m = m.compute_normals(cell_normals=True, point_normals=False,
                          auto_orient_normals=True, consistent_normals=True)
    sizes = m.compute_cell_sizes(length=False, area=True, volume=False)
    return m, np.asarray(m.cell_data["Normals"], float), np.asarray(sizes.cell_data["Area"], float)


def coeffs(cp_pts, mesh, n, a, psi_deg):
    """(CL, CD, CS) from a point-wise Cp field on the surface."""
    mesh.point_data["_cp"] = np.asarray(cp_pts, float)
    cp_cell = np.asarray(mesh.point_data_to_cell_data().cell_data["_cp"], float)
    f = -(cp_cell[:, None] * n * a[:, None]).sum(axis=0) / AREF   # pressure acts along -n
    psi = np.radians(psi_deg)
    drag_dir = np.array([np.cos(psi), np.sin(psi), 0.0])
    side_dir = np.array([-np.sin(psi), np.cos(psi), 0.0])
    return float(f[2]), float(f @ drag_dir), float(f @ side_dir)


def run(key):
    cfg = STUDIES[key]
    study = load_study(key, n_modes=5, verbose=False)
    sur = study["surrogate"]
    hf_dir, lf_dir = cfg["hf_dir"], cfg["lf_dir"]

    m, n, a = cell_geometry(_index_surface_dir(hf_dir)[T[0]])
    print("=" * 78)
    print(f"{cfg['name']}: fine surface {len(a):,} cells, area {a.sum():.4f} m^2, Aref {AREF:.6f} m^2")

    interp = DeltaSurrogate(T, study["cp_hf"], 5)          # Study C baseline, 7 fine solves

    rows = []
    for psi in ALL:
        _, cp_hf = load_surface(hf_dir, psi)
        _, cp_lf_raw = load_surface(lf_dir, psi)
        cp_lf = apply_map(cp_lf_raw, study["map_idx"], study["map_w"])
        cp_cor = cp_lf + sur.predict_delta(psi)
        held = psi in HOLDOUT_ANGLES
        row = dict(psi=psi, held=bool(held))
        for tag, fld in (("truth", cp_hf), ("raw", cp_lf), ("corrected", cp_cor)):
            cl, cd, cs = coeffs(fld, m, n, a, psi)
            row[tag] = dict(cl=cl, cd=cd, cs=cs)
        if held:
            cl, cd, cs = coeffs(interp.predict_delta(psi), m, n, a, psi)
            row["interp"] = dict(cl=cl, cd=cd, cs=cs)
        rows.append(row)

    print("  %-6s %-4s | %-26s | %-26s" % ("psi", "held", "CL truth / raw / corr", "CD truth / raw / corr"))
    for r in rows:
        print("  %-6.2f %-4s | %8.4f %8.4f %8.4f | %8.4f %8.4f %8.4f"
              % (r["psi"], "yes" if r["held"] else "", r["truth"]["cl"], r["raw"]["cl"], r["corrected"]["cl"],
                 r["truth"]["cd"], r["raw"]["cd"], r["corrected"]["cd"]))
        if r["held"]:
            print("  %-6s %-4s | interp %8.4f          | interp %8.4f"
                  % ("", "", r["interp"]["cl"], r["interp"]["cd"]))

    json.dump(rows, open(os.path.join(OUT, f"forces_{key}.json"), "w"), indent=1)
    print(f"  wrote data/forces_{key}.json")


if __name__ == "__main__":
    keys = [k for k in sys.argv[1:] if k in STUDIES] or ["A", "B"]
    for k in keys:
        run(k)
