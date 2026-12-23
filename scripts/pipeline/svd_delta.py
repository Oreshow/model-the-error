"""
Multi-fidelity SVD Delta-correction surrogate — core library.

The idea in one paragraph
-------------------------
A cheap CFD solve is wrong in a *structured* way. Run a cheap (LF) and an
expensive (HF) solve at the same yaw angle, subtract the surface pressure
fields, and you get a discrepancy field Delta = Cp_HF - Cp_LF. Do that at
several yaw angles, stack the Deltas into a matrix, and take its SVD. If the
solver's error is coherent rather than random, a handful of modes will capture
almost all of it. Fit each modal coefficient as a smooth function of yaw, and
you have a surrogate: at a brand-new angle, run only the cheap solve, evaluate
the fitted coefficients, reconstruct Delta, and add it back.

This is NOT field interpolation between solved cases (Riveiro's ROM). It models
the *discrepancy between two fidelities*, which makes it a learned correction
operator for a cheap solver rather than an interpolator.

Everything here reads the exported surface .vtp files in cfd/surfaces/, so this
runs without an OpenFOAM installation or the 20 GB case tree.
"""
from __future__ import annotations

import glob
import os
import re

import numpy as np
import pyvista as pv
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SURF = os.path.join(ROOT, "cfd", "surfaces")

# Freestream dynamic pressure. U_inf = 40 m/s, incompressible so p is kinematic
# (p/rho), hence q = 0.5 * U^2 with no density factor.
QINF = 0.5 * 40.0 ** 2

# The seven angles the basis is built from, and the two interior angles held
# out for prospective validation. The holdouts never enter the basis or the
# spline knots — that is what makes the test prospective rather than
# leave-one-out.
TRAIN_ANGLES = np.array([0.0, 2.5, 5.0, 7.5, 10.0, 12.5, 15.0])
HOLDOUT_ANGLES = np.array([6.25, 8.75])

# Ahmed 1984 experimental reference, for context in the reports.
AHMED_CD = 0.285
AHMED_CL = 0.345
AREF = 0.112032

STUDIES = {
    "A": dict(
        name="Study A — mesh refinement",
        lf_dir="L2_steady",
        hf_dir="L3_steady",
        lf_label="L2 steady (214,660 cells)",
        hf_label="L3 steady (1,435,968 cells)",
        question="Can the SVD learn the error a coarse mesh makes, and correct "
                 "a cheap coarse solve up to fine-mesh accuracy?",
        delta_absorbs="mesh-refinement error only (physics identical on both sides)",
        lf_wall_s=143.0,
        hf_wall_s=2050.0,
        colour="#1f6feb",
    ),
    "B": dict(
        name="Study B — steady to transient",
        lf_dir="L3_steady",
        hf_dir="L2_transient",
        lf_label="L3 steady (1,435,968 cells)",
        hf_label="L2 transient URANS (214,660 cells, pMean over 1.7 s)",
        question="Can the same machinery carry a steady-RANS solve to "
                 "transient-averaged physics — the pressure-field analogue of "
                 "the steady-vs-transient Cl-alpha delta?",
        delta_absorbs="mesh coarsening AND steady-to-transient, acting in opposing directions",
        lf_wall_s=2050.0,
        hf_wall_s=2500.0,
        colour="#c2571a",
    ),
}


# --------------------------------------------------------------------------
# Loading surfaces
# --------------------------------------------------------------------------

def _index_surface_dir(fidelity_dir: str) -> dict[float, str]:
    """Map yaw angle -> .vtp path for one fidelity, parsed from filenames."""
    out = {}
    for path in glob.glob(os.path.join(SURF, fidelity_dir, "psi_*.vtp")):
        m = re.search(r"psi_([0-9.]+)\.vtp$", os.path.basename(path))
        if m:
            out[float(m.group(1))] = path
    if not out:
        raise SystemExit(f"no surfaces found under {os.path.join(SURF, fidelity_dir)}")
    return out


def load_surface(fidelity_dir: str, psi: float, field: str = "pMean"):
    """Return (points, Cp) for one fidelity at one yaw angle.

    Cp is built from pMean, never the instantaneous p. At 25 deg slant the
    Ahmed body is bistable and neither the steady lift nor the transient
    instantaneous pressure ever settles; using an averaged field is what makes
    Delta a deterministic function of yaw instead of a function of iteration
    or timestep phase.
    """
    idx = _index_surface_dir(fidelity_dir)
    key = min(idx, key=lambda k: abs(k - psi))
    if abs(key - psi) > 1e-6:
        raise SystemExit(f"{fidelity_dir}: no surface at psi={psi} (have {sorted(idx)})")
    mesh = pv.read(idx[key])
    if field not in mesh.point_data:
        mesh = mesh.cell_data_to_point_data()
    if field not in mesh.point_data:
        raise SystemExit(f"{idx[key]}: '{field}' absent — fieldAverage may not have run")
    return np.asarray(mesh.points), np.asarray(mesh.point_data[field], float) / QINF


# --------------------------------------------------------------------------
# Mesh mapping
# --------------------------------------------------------------------------

def build_map(pts_from: np.ndarray, pts_to: np.ndarray, k: int = 4):
    """Inverse-distance weights over the k nearest source points, per target point.

    LF and HF live on different meshes, so one field has to be resampled onto
    the other's point set before they can be subtracted. This is the crux step
    of the whole pipeline: get it wrong and the 'discrepancy' is really an
    interpolation artefact.

    Returns (idx, w, dist) so callers can report the mapping quality — always
    check the mean nearest-neighbour distance against the body length (1044 mm)
    before trusting a Delta built on it.
    """
    dist, idx = cKDTree(pts_from).query(pts_to, k=k)
    w = 1.0 / np.maximum(dist, 1e-12)
    return idx, w / w.sum(1, keepdims=True), dist


def apply_map(values: np.ndarray, idx: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Resample a field (1-D or column-stacked 2-D) through an IDW map."""
    if values.ndim == 1:
        return (w * values[idx]).sum(1)
    return np.einsum("ij,ijk->ik", w, values[idx])


# --------------------------------------------------------------------------
# The surrogate
# --------------------------------------------------------------------------

class DeltaSurrogate:
    """SVD basis over the LF->HF discrepancy, with yaw-interpolated coefficients."""

    def __init__(self, angles: np.ndarray, delta: np.ndarray, n_modes: int = 5):
        self.angles = np.asarray(angles, float)
        self.n_modes = min(n_modes, delta.shape[1] - 1)

        # Subtract the mean discrepancy before decomposing. The mean is the
        # yaw-independent part of the solver's bias; the modes then only have
        # to describe how that bias *changes* with yaw.
        self.mean = delta.mean(1)
        U, s, Vt = np.linalg.svd(delta - self.mean[:, None], full_matrices=False)

        self.U = U[:, : self.n_modes]
        self.sigma = s
        self.energy = np.cumsum(s ** 2) / (s ** 2).sum()

        # Modal coefficients vs yaw, then a cubic spline through each.
        coeffs = np.diag(s[: self.n_modes]) @ Vt[: self.n_modes]
        self.coeffs = coeffs
        self.splines = [CubicSpline(self.angles, coeffs[k]) for k in range(self.n_modes)]

    @property
    def captured_energy(self) -> float:
        return float(self.energy[self.n_modes - 1])

    def predict_delta(self, psi: float) -> np.ndarray:
        """Reconstruct the discrepancy field at an arbitrary yaw angle."""
        modal = np.array([sp(float(psi)) for sp in self.splines])
        return self.U @ modal + self.mean

    def correct(self, cp_lf_on_hf_surface: np.ndarray, psi: float) -> np.ndarray:
        """The whole point: cheap field in, corrected field out."""
        return cp_lf_on_hf_surface + self.predict_delta(psi)


# --------------------------------------------------------------------------
# Metrics — the four numbers reported for every held-out reconstruction
# --------------------------------------------------------------------------

def metrics(pred: np.ndarray, truth: np.ndarray) -> dict:
    resid = pred - truth
    ss_tot = np.sum((truth - truth.mean()) ** 2)
    rng = float(truth.max() - truth.min())
    return dict(
        r2=float(1.0 - np.sum(resid ** 2) / ss_tot),
        rmse=float(np.sqrt(np.mean(resid ** 2))),
        # NRMSE normalises by the field's range so it is dimensionless and
        # comparable across quantities. Target < 1%.
        nrmse=float(np.sqrt(np.mean(resid ** 2)) / rng),
        max_abs=float(np.abs(resid).max()),
    )


def error_cut(rmse_raw: float, rmse_corrected: float) -> float:
    """Fractional reduction in error norm. The headline 'value added' number.

    Note this metric rewards a large raw error: a solver that was already
    nearly right cannot score highly here even with a perfect correction.
    Always read it alongside the corrected R2 and NRMSE.
    """
    return 1.0 - rmse_corrected / rmse_raw


# --------------------------------------------------------------------------
# Convenience: assemble a whole study
# --------------------------------------------------------------------------

def load_study(key: str, n_modes: int = 5, verbose: bool = True):
    """Build the basis for one study and return everything needed downstream."""
    cfg = STUDIES[key]

    pts_lf, _ = load_surface(cfg["lf_dir"], TRAIN_ANGLES[0])
    pts_hf, _ = load_surface(cfg["hf_dir"], TRAIN_ANGLES[0])
    idx, w, dist = build_map(pts_lf, pts_hf)

    if verbose:
        print(f"{cfg['name']}")
        print(f"  LF {cfg['lf_label']}  {pts_lf.shape[0]:,} surface pts")
        print(f"  HF {cfg['hf_label']}  {pts_hf.shape[0]:,} surface pts")
        print(f"  IDW map (k=4): mean nn {1000 * dist[:, 0].mean():.2f} mm, "
              f"max {1000 * dist[:, 0].max():.2f} mm  (body is 1044 mm long)")

    cp_lf = np.column_stack([load_surface(cfg["lf_dir"], a)[1] for a in TRAIN_ANGLES])
    cp_hf = np.column_stack([load_surface(cfg["hf_dir"], a)[1] for a in TRAIN_ANGLES])
    cp_lf_mapped = apply_map(cp_lf, idx, w)
    delta = cp_hf - cp_lf_mapped

    surrogate = DeltaSurrogate(TRAIN_ANGLES, delta, n_modes=n_modes)

    if verbose:
        print(f"  basis: {len(TRAIN_ANGLES)} training angles, {surrogate.n_modes} modes, "
              f"{100 * surrogate.captured_energy:.2f}% of Delta energy")

    return dict(
        cfg=cfg, key=key,
        pts_lf=pts_lf, pts_hf=pts_hf,
        map_idx=idx, map_w=w, map_dist=dist,
        cp_lf_mapped=cp_lf_mapped, cp_hf=cp_hf, delta=delta,
        surrogate=surrogate,
    )


def evaluate_holdout(study: dict, psi: float) -> dict:
    """Prospective test: cheap solve at an unseen angle -> corrected field."""
    cfg = study["cfg"]
    _, cp_lf_raw = load_surface(cfg["lf_dir"], psi)
    _, cp_hf_true = load_surface(cfg["hf_dir"], psi)

    cp_lf = apply_map(cp_lf_raw, study["map_idx"], study["map_w"])
    cp_corrected = study["surrogate"].correct(cp_lf, psi)

    m_raw = metrics(cp_lf, cp_hf_true)
    m_cor = metrics(cp_corrected, cp_hf_true)
    return dict(
        psi=psi,
        cp_lf=cp_lf, cp_corrected=cp_corrected, cp_hf=cp_hf_true,
        raw=m_raw, corrected=m_cor,
        cut=error_cut(m_raw["rmse"], m_cor["rmse"]),
    )
