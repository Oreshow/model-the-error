"""
Build the figures that come from integrated force coefficients rather than
surface fields: the yaw-sweep comparison and the cost chart, for each study.

    python make_figures.py

Reads the three run manifests, writes a single tidy coefficients table
(data/coefficients.csv) and the per-study sweep + cost figures.
"""
from __future__ import annotations

import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from svd_delta import AHMED_CD, AHMED_CL, HOLDOUT_ANGLES, STUDIES  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MAN = os.path.join(ROOT, "data", "manifests")
FIG = os.path.join(ROOT, "figures")

# manifest file -> (fidelity key, row filter)
SOURCES = [
    ("sweep_manifest.csv",   "L2_steady",    lambda r: r.get("fidelity") == "LF"),
    ("sweep_manifest.csv",   "L3_steady",    lambda r: r.get("fidelity") == "HF"),
    ("holdout_manifest.csv", "L2_steady",    lambda r: r.get("fidelity") == "LF"),
    ("holdout_manifest.csv", "L3_steady",    lambda r: r.get("fidelity") == "HF"),
    ("tr_l2_manifest.csv",   "L2_transient", lambda r: True),
]

LABEL = {
    "L2_steady": "L2 steady (214k cells)",
    "L3_steady": "L3 steady (1.44M cells)",
    "L2_transient": "L2 transient URANS (214k cells)",
}
COLOUR = {"L2_steady": "#1f6feb", "L3_steady": "#17794c", "L2_transient": "#c2571a"}


def load_coefficients() -> dict[str, dict[float, dict]]:
    """fidelity -> {yaw: {Cd, Cl, Cs, CmYaw, wall_s}}"""
    data: dict[str, dict[float, dict]] = {k: {} for k in LABEL}
    for fname, fidelity, keep in SOURCES:
        path = os.path.join(MAN, fname)
        if not os.path.exists(path):
            print(f"  (skip missing {fname})")
            continue
        with open(path, newline="") as fh:
            for row in csv.DictReader(fh):
                if not row.get("yaw_deg") or not keep(row):
                    continue
                if row.get("status") not in (None, "", "ok"):
                    continue
                wall = row.get("wall_s") or row.get("solve_s") or ""
                try:
                    data[fidelity][float(row["yaw_deg"])] = dict(
                        Cd=float(row["Cd"]), Cl=float(row["Cl"]),
                        Cs=float(row["Cs"]), CmYaw=float(row["CmYaw"]),
                        wall_s=float(wall) if wall else float("nan"),
                    )
                except (ValueError, KeyError):
                    continue
    for k, v in data.items():
        print(f"  {k:<14} {len(v)} angles")
    return data


def write_tidy(data) -> None:
    path = os.path.join(ROOT, "data", "coefficients.csv")
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["fidelity", "yaw_deg", "role", "Cd", "Cl", "Cs", "CmYaw", "wall_s"])
        for fid in LABEL:
            for yaw in sorted(data[fid]):
                d = data[fid][yaw]
                role = "holdout" if np.any(np.isclose(HOLDOUT_ANGLES, yaw)) else "train"
                w.writerow([fid, yaw, role, d["Cd"], d["Cl"], d["Cs"], d["CmYaw"], d["wall_s"]])
    print(f"  wrote {os.path.relpath(path, ROOT)}")


def sweep_figure(data, key: str) -> None:
    cfg = STUDIES[key]
    lf, hf = cfg["lf_dir"], cfg["hf_dir"]

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    panels = [("Cd", "drag $C_d$"), ("Cl", "lift $C_l$"),
              ("Cs", "side force $C_s$"), ("CmYaw", "yaw moment $C_{mYaw}$")]

    for ax, (coef, title) in zip(axes.ravel(), panels):
        for fid in (lf, hf):
            angles = sorted(data[fid])
            if not angles:
                continue
            vals = [data[fid][a][coef] for a in angles]
            tr = [not np.any(np.isclose(HOLDOUT_ANGLES, a)) for a in angles]
            ax.plot(angles, vals, "-", lw=1.6, color=COLOUR[fid],
                    label=f"{LABEL[fid]}", zorder=2)
            ax.scatter([a for a, t in zip(angles, tr) if t],
                       [v for v, t in zip(vals, tr) if t],
                       s=32, color=COLOUR[fid], zorder=3)
            ax.scatter([a for a, t in zip(angles, tr) if not t],
                       [v for v, t in zip(vals, tr) if not t],
                       s=90, facecolors="none", edgecolors=COLOUR[fid],
                       linewidths=2, zorder=4)
        if coef == "Cd":
            ax.axhline(AHMED_CD, color="k", ls=":", lw=1.2, alpha=0.7,
                       label="Ahmed 1984 experiment")
        if coef == "Cl":
            ax.axhline(AHMED_CL, color="k", ls=":", lw=1.2, alpha=0.7)
        ax.set_xlabel(r"yaw $\psi$ [deg]")
        ax.set_ylabel(title)
        ax.grid(alpha=0.3)
        ax.set_title(title)

    axes[0, 0].legend(fontsize=8, loc="upper left")
    fig.suptitle(
        f"{cfg['name']} — integrated coefficients across the yaw sweep\n"
        f"filled = training angles, hollow = prospective holdouts (6.25$^\\circ$, 8.75$^\\circ$)",
        fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = os.path.join(FIG, f"study{key}", "01_sweep_coefficients.png")
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {os.path.relpath(out, ROOT)}")


def cost_figure(key: str) -> None:
    cfg = STUDIES[key]
    lf_s, hf_s = cfg["lf_wall_s"], cfg["hf_wall_s"]

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    labels = [f"LF\n{cfg['lf_label'].split('(')[0].strip()}",
              f"HF\n{cfg['hf_label'].split('(')[0].strip()}",
              "LF + SVD\ncorrection"]
    vals = [lf_s, hf_s, lf_s + 0.1]
    colours = ["#1f6feb", "#17794c", cfg["colour"]]
    bars = ax.bar(labels, vals, color=colours, width=0.55)
    ax.set_yscale("log")
    ax.set_ylabel("wall-clock per yaw angle [s]  (log scale)")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.08, f"{v:,.0f} s",
                ha="center", fontsize=10)
    ax.grid(alpha=0.3, axis="y")
    speed = hf_s / lf_s
    ax.set_title(f"{cfg['name']} — cost per angle\n"
                 f"surrogate delivers HF-accuracy surface pressure at {speed:.1f}$\\times$ less cost",
                 fontsize=11)
    fig.tight_layout()
    out = os.path.join(FIG, f"study{key}", "07_cost.png")
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {os.path.relpath(out, ROOT)}")


def spectrum_figure(key: str) -> None:
    """Singular values and cumulative energy of the study's own Delta matrix.

    Generated here rather than copied in, so the figure always matches the
    basis the pipeline actually builds.
    """
    from svd_delta import load_study  # local import: needs pyvista

    cfg = STUDIES[key]
    study = load_study(key, verbose=False)
    sur = study["surrogate"]
    # Mean-subtracting a 7-column matrix drops its rank to 6, so the last
    # singular value is numerically zero. Plotting it stretches the log axis
    # over 14 decades and flattens the structure that matters — drop it.
    keep = sur.sigma > 1e-10 * sur.sigma[0]
    s, en = sur.sigma[keep], sur.energy[keep]
    n = np.arange(1, len(s) + 1)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].semilogy(n, s, "o-", lw=1.6, color=cfg["colour"])
    ax[0].set_xlabel("mode"), ax[0].set_ylabel(r"$\sigma_i$")
    ax[0].grid(alpha=0.3)
    ax[0].set_title(r"Singular values of $\Delta = C_{p,HF} - C_{p,LF}$")

    ax[1].plot(n, 100 * en, "o-", lw=1.6, color=cfg["colour"])
    ax[1].axhline(99, color="k", ls=":", lw=1.1, alpha=0.6, label="99%")
    ax[1].axhline(95, color="k", ls="--", lw=1.1, alpha=0.3, label="95%")
    ax[1].axvline(sur.n_modes, color=cfg["colour"], ls="-.", lw=1.2, alpha=0.6,
                  label=f"basis: {sur.n_modes} modes")
    ax[1].set_xlabel("modes kept"), ax[1].set_ylabel("cumulative energy [%]")
    ax[1].set_ylim(60, 101), ax[1].grid(alpha=0.3)
    ax[1].legend(loc="lower right", fontsize=9)
    ax[1].set_title("Cumulative energy")

    fig.suptitle(f"{cfg['name']} — is the discrepancy low-rank?\n"
                 f"{sur.n_modes} modes hold {100 * sur.captured_energy:.2f}% "
                 f"of the LF$\\rightarrow$HF discrepancy across 7 yaw angles",
                 fontsize=12, y=1.03)
    fig.tight_layout()
    out = os.path.join(FIG, f"study{key}", "02_svd_spectrum.png")
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {os.path.relpath(out, ROOT)}")


def main():
    print("loading manifests")
    data = load_coefficients()
    write_tidy(data)
    for key in ("A", "B"):
        print(f"\nStudy {key}")
        sweep_figure(data, key)
        cost_figure(key)
        spectrum_figure(key)


if __name__ == "__main__":
    main()
