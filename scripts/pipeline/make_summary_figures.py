# -*- coding: utf-8 -*-
"""
Summary figures for both studies, drawn at print size in one style.

    python scripts/pipeline/make_summary_figures.py        # run from the repo root

Writes figures/summary/*.png at 300 dpi on a white surface, every figure sized so
that it reads at a 6.5 inch text width with no text under 7 pt. coolwarm for Cp
and dCp fields, blue for the correction and Study A, orange for interpolation
and Study B, gray for the uncorrected solve.
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
from scipy.interpolate import griddata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from svd_delta import (  # noqa: E402
    HOLDOUT_ANGLES, STUDIES, TRAIN_ANGLES, evaluate_holdout, load_study, load_surface,
)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "figures", "summary")
os.makedirs(OUT, exist_ok=True)

BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#898781"
INK, INK2, GRID, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
DPI = 300
W = 6.5                                   # text width in inches
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5,
                     "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", os.path.relpath(path, ROOT))


def tidy(ax):
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def topview(ax, pts, vals, vmin, vmax, title, s=3):
    """The body from above, upper surface drawn last so it is what you see."""
    o = np.argsort(pts[:, 2])
    sc = ax.scatter(pts[o, 0], pts[o, 1], c=vals[o], cmap="coolwarm", vmin=vmin, vmax=vmax,
                    s=s, marker="s", lw=0)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, loc="left", fontsize=8.5, color=INK, pad=4)
    return sc


def colorbar(fig, sc, axes, label):
    cb = fig.colorbar(sc, ax=axes, fraction=0.03, pad=0.02)
    cb.set_label(label, color=INK2); cb.outline.set_visible(False); cb.ax.tick_params(colors=INK2, length=0, labelsize=7.5)


studies = {k: load_study(k, n_modes=5, verbose=False) for k in "AB"}
points = {k: np.asarray(load_surface(STUDIES[k]["hf_dir"], 0.0)[0], float) for k in "AB"}
marker = {"A": 3, "B": 9}                 # the coarse surface has fewer points, so bigger squares

# ------------------------------------------------------------------ fig02 method schematic
fig, ax = plt.subplots(figsize=(W, 2.1), dpi=DPI)
ax.set_xlim(0, 100); ax.set_ylim(0, 30); ax.axis("off")


def box(x, y, w, h, text, fc="white", ec=AXIS, fs=8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, linespacing=1.25)


def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, color=INK2, lw=0.9, shrinkA=1, shrinkB=1))


box(1, 17, 15, 10, "HF solve\nat 7 angles", fc="#eef3fb")
box(1, 3, 15, 10, "LF solve\nat 7 angles", fc="#fbf1ec")
box(22, 3, 14, 10, "map onto\nHF points\n(IDW, k = 4)")
box(42, 10, 14, 10, "Δ = HF − LF\n7 snapshots")
box(62, 10, 16, 10, "centre, SVD,\nkeep 5 modes,\nspline the\ncoefficients")
arrow(16, 8, 22, 8); arrow(36, 8, 42, 13); arrow(16, 22, 42, 17); arrow(56, 15, 62, 15)
box(84, 17, 15, 10, "new angle ψ*:\nLF solve only", fc="#fbf1ec")
box(84, 3, 15, 10, "LF + Δ̂(ψ*)\n≈ HF", fc="#eef3fb")
arrow(78, 15, 84, 8)
ax.text(70, 5.5, "Δ̂(ψ*) from equation (1),\nunder 0.1 s", ha="center", va="center", fontsize=7.5, color=INK2)
arrow(91.5, 17, 91.5, 13)
ax.text(1, 29, "training: 7 HF + 7 LF solves", fontsize=8, color=INK2, va="center")
ax.text(84, 29, "prediction", fontsize=8, color=INK2, va="center")
save(fig, "method.png")

# ------------------------------------------------------------------ fig03 the discrepancy at 0 deg
fig = plt.figure(figsize=(W, 3.6), dpi=DPI)
gs = fig.add_gridspec(2, 7, width_ratios=[1, 0.04, 0.22, 1, 0.04, 0.45, 1.1], wspace=0.08, hspace=0.45)
axes = np.array([[fig.add_subplot(gs[r, c]) for c in (0, 3, 6)] for r in range(2)])
for row, k in enumerate("AB"):
    st, pts = studies[k], points[k]
    hf = st["cp_hf"][:, 0]; d = st["delta"][:, 0]
    sc1 = topview(axes[row, 0], pts, hf, -1.0, 1.0, "Study %s · HF Cp\nψ = 0°" % k, s=marker[k])
    sc2 = topview(axes[row, 1], pts, d, -0.5, 0.5, "Δ = HF − LF", s=marker[k])
    # centreline cut along the upper surface
    m = (np.abs(pts[:, 1]) < 0.012) & (pts[:, 2] > 0.16)
    o = np.argsort(pts[m, 0])
    ax = axes[row, 2]
    ax.plot(pts[m, 0][o], d[m][o], color=BLUE, lw=1.0)
    ax.axhline(0, color=AXIS, lw=0.6)
    ax.axvline(0.944 - 0.222, color=AXIS, lw=0.8, ls=(0, (3, 2)))
    ax.text(0.944 - 0.222, ax.get_ylim()[1] * 0.92, " slant", fontsize=7, color=INK2, va="top")
    ax.set_xlabel("x along the body (m)", fontsize=7.5)
    ax.tick_params(labelsize=7)
    ax.set_title("ΔCp on the upper-surface centreline", loc="left", fontsize=8.5, color=INK)
    tidy(ax)
cb1 = fig.colorbar(sc1, cax=fig.add_subplot(gs[:, 1]), ticks=[-1, -0.5, 0, 0.5, 1])
cb2 = fig.colorbar(sc2, cax=fig.add_subplot(gs[:, 4]), ticks=[-0.5, -0.25, 0, 0.25, 0.5])
for cb, lab in ((cb1, "Cp"), (cb2, "ΔCp")):
    cb.set_label(lab, color=INK2, fontsize=7.5); cb.outline.set_visible(False); cb.ax.tick_params(colors=INK2, length=0, labelsize=7)
save(fig, "delta.png")

# ------------------------------------------------------------------ fig04 spectrum and fig05 coefficients
comp = {c["study"]: c for c in json.load(open(os.path.join(DATA, "compressibility.json")))}
res = {k: json.load(open(os.path.join(DATA, f"study{k}_results.json"))) for k in "AB"}
fig, axes = plt.subplots(1, 2, figsize=(W, 2.4), dpi=DPI)
for ax, (k, col) in zip(axes, (("A", BLUE), ("B", ORANGE))):
    s = np.array(res[k]["singular_values"][:6]); e = np.array(res[k]["energy"][:6]) * 100
    x = np.arange(1, 7)
    ax.bar(x, s / s[0], color=col, width=0.55, lw=0)
    ax.set_xlabel("mode"); ax.set_ylabel(r"$\sigma_k / \sigma_1$")
    ax.set_xticks(x); ax.set_ylim(0, 1.08)
    for xi, ei in zip(x, e):
        ax.text(xi, s[xi - 1] / s[0] + 0.03, "%.1f %%" % ei, ha="center", va="bottom", fontsize=7, color=INK2)
    ax.axvline(5.5, color=AXIS, lw=0.8, ls=(0, (3, 2)))
    ax.set_title("Study %s" % k, loc="left", fontsize=8.5, color=INK)
    ax.text(0.98, 0.95, "mean column: %.1f %%\nof total Δ energy" % (100 * comp[k]["discrepancy"]["mean_share_of_total"]),
            transform=ax.transAxes, ha="right", va="top", fontsize=7, color=INK2)
    tidy(ax)
axes[0].text(0.98, 0.70, "labels: cumulative share\nof centred energy", transform=axes[0].transAxes, ha="right", va="top", fontsize=7, color=INK2)
save(fig, "spectrum.png")

fig, axes = plt.subplots(1, 2, figsize=(W, 2.5), dpi=DPI)
T = np.array(TRAIN_ANGLES, float); fine = np.linspace(0, 15, 151)
shades = {"A": ["#1b4f99", "#2a78d6", "#5b9be6", "#8fbcee", "#bcd6f5"], "B": ["#9a3a12", "#eb6834", "#f08c63", "#f5b096", "#f9d1c1"]}
for ax, k in zip(axes, "AB"):
    sur = studies[k]["surrogate"]
    for j in range(5):
        ax.plot(fine, [sur.splines[j](v) for v in fine], color=shades[k][j], lw=1.4, label=r"$a_%d$" % (j + 1))
        ax.scatter(T, sur.coeffs[j], color=shades[k][j], s=14, zorder=3, edgecolor="white", lw=0.6)
    for h in HOLDOUT_ANGLES:
        ax.axvline(h, color=AXIS, lw=0.8, ls=(0, (3, 2)))
    ax.text(7.5, ax.get_ylim()[1], "holdouts", fontsize=7, color=INK2, ha="center", va="top")
    ax.set_xlim(-0.5, 15.5); ax.set_xlabel("yaw ψ (deg)")
    ax.set_title("Study %s · modal coefficients" % k, loc="left", fontsize=8.5, color=INK)
    ax.legend(frameon=False, fontsize=7, loc="upper right" if k == "A" else "upper left")
    tidy(ax)
axes[0].set_ylabel(r"$a_k(\psi)$")
save(fig, "coefficients.png")

# ------------------------------------------------------------------ fig06 the 6.25 deg holdout, both studies
fig = plt.figure(figsize=(W, 2.9), dpi=DPI)
gs = fig.add_gridspec(2, 7, width_ratios=[1, 0.04, 0.22, 1, 1, 0.04, 0.2], wspace=0.1, hspace=0.4)
axes = np.array([[fig.add_subplot(gs[r, c]) for c in (0, 3, 4)] for r in range(2)])
for row, k in enumerate("AB"):
    st, pts = studies[k], points[k]
    r = evaluate_holdout(st, 6.25)
    sc1 = topview(axes[row, 0], pts, r["cp_hf"], -1.0, 1.0, "Study %s · HF Cp\nψ = 6.25°" % k, s=marker[k])
    sc2 = topview(axes[row, 1], pts, r["cp_lf"] - r["cp_hf"], -0.3, 0.3, "before: LF − HF\nRMSE %.3f" % r["raw"]["rmse"], s=marker[k])
    topview(axes[row, 2], pts, r["cp_corrected"] - r["cp_hf"], -0.3, 0.3, "after: corrected − HF\nRMSE %.4f" % r["corrected"]["rmse"], s=marker[k])
cb1 = fig.colorbar(sc1, cax=fig.add_subplot(gs[:, 1]), ticks=[-1, -0.5, 0, 0.5, 1])
cb2 = fig.colorbar(sc2, cax=fig.add_subplot(gs[:, 5]), ticks=[-0.3, -0.15, 0, 0.15, 0.3])
for cb, lab in ((cb1, "Cp"), (cb2, "error in Cp")):
    cb.set_label(lab, color=INK2, fontsize=7.5); cb.outline.set_visible(False); cb.ax.tick_params(colors=INK2, length=0, labelsize=7)
save(fig, "holdout.png")

# ------------------------------------------------------------------ fig07 ablation
abl = {a["study"]: a for a in json.load(open(os.path.join(DATA, "ablation_results.json")))}
fig, ax = plt.subplots(figsize=(4.0, 2.6), dpi=DPI)
for k, col in (("A", BLUE), ("B", ORANGE)):
    for h, ls in zip(abl[k]["holdouts"], ("-", (0, (4, 2)))):
        m = [r["modes"] for r in h["sweep"]]; cut = [100 * r["cut"] for r in h["sweep"]]
        ax.plot(m, cut, color=col, ls=ls, lw=1.6, marker="o", ms=3.5, mec="white", mew=0.6, label="Study %s, ψ = %.2f°" % (k, h["psi"]))
ax.axvline(5, color=AXIS, lw=0.8, ls=(0, (3, 2)))
ax.set_xlabel("modes added to the mean"); ax.set_ylabel("error removed (%)")
ax.set_xticks(range(0, 7)); ax.set_ylim(70, 100)
ax.legend(frameon=False, fontsize=7, loc="lower right")
tidy(ax)
save(fig, "ablation.png")

# ------------------------------------------------------------------ fig08 Study C, nine targets per study
fig, axes = plt.subplots(1, 2, figsize=(W, 2.7), dpi=DPI, sharey=True)
for ax, k in zip(axes, "AB"):
    rows = sorted(json.load(open(os.path.join(DATA, f"studyC_loo_{k}.json"))), key=lambda r: r["target"])
    x = np.arange(len(rows)); ang = [r["target"] for r in rows]
    raw = np.array([r["raw"] for r in rows]); pod = np.array([r["pod"] for r in rows]); dlt = np.array([r["delta"] for r in rows])
    for i, r in enumerate(rows):
        if r["kind"] == "extrap":
            ax.axvspan(i - 0.5, i + 0.5, color="#f0efec", lw=0, zorder=0)
        ax.plot([i, i], [pod[i], dlt[i]], color=AXIS, lw=1.2, zorder=1)
    ax.scatter(x, raw, s=90, marker="_", color=GRAY, lw=2, zorder=2, label="coarse solve, no correction")
    ax.scatter(x, dlt, s=45, color=BLUE, zorder=3, label="delta correction", edgecolor="white", lw=1.0)
    ax.scatter(x, pod, s=45, color=ORANGE, zorder=3, label="interpolate the fine solves", edgecolor="white", lw=1.0)
    ax.set_yscale("log"); ax.set_ylim(1e-3, 2e-1)
    ax.set_xticks(x); ax.set_xticklabels(["%g°" % a for a in ang], fontsize=6.5, rotation=35)
    ax.set_xlabel("test angle, yaw ψ")
    ax.set_title("Study %s" % k, loc="left", fontsize=8.5, color=INK)
    tidy(ax)
axes[0].set_ylabel("RMSE of the field error (Cp)")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, frameon=False, fontsize=7.5, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.17))
save(fig, "studyC.png")

# ------------------------------------------------------------------ fig09 training-set size
fig, axes = plt.subplots(1, 2, figsize=(W, 2.5), dpi=DPI, sharey=True)
for ax, k in zip(axes, "AB"):
    rows = json.load(open(os.path.join(DATA, f"studyC_subsets_{k}.json")))
    Ns = list(range(2, 7))
    for key, col, lab in (("pod", ORANGE, "interpolate the fine solves"), ("delta", BLUE, "delta correction"), ("raw", GRAY, "coarse solve, no correction")):
        sel = lambda n: [r[key] for r in rows if r["N"] == n and r["kind"] == "interp"]  # noqa: E731
        med = [np.median(sel(n)) for n in Ns]
        if key != "raw":
            ax.fill_between(Ns, [np.percentile(sel(n), 25) for n in Ns], [np.percentile(sel(n), 75) for n in Ns], color=col, alpha=0.15, lw=0)
        ax.plot(Ns, med, color=col, lw=1.6, marker="o", ms=3.5, mec="white", mew=0.6, label=lab)
    ax.set_yscale("log"); ax.set_xticks(Ns)
    ax.set_xlabel("fine angles in the basis, N")
    ax.set_title("Study %s · every N-subset, interior targets" % k, loc="left", fontsize=8.5, color=INK)
    tidy(ax)
axes[0].set_ylabel("RMSE (Cp), median and quartiles")
axes[0].legend(frameon=False, fontsize=7, loc="lower left")
save(fig, "subsets.png")

# ------------------------------------------------------------------ fig11 Study A residual at the two holdouts
fig, axes = plt.subplots(1, 2, figsize=(W, 2.0), dpi=DPI)
for ax, psi in zip(axes, HOLDOUT_ANGLES):
    r = evaluate_holdout(studies["A"], float(psi))
    sc = topview(ax, points["A"], r["cp_corrected"] - r["cp_hf"], -0.08, 0.08, "Study A · ψ = %.2f°\ncorrected − HF, RMSE %.4f" % (psi, r["corrected"]["rmse"]))
colorbar(fig, sc, axes, "error in Cp")
save(fig, "residual_A.png")

# ------------------------------------------------------------------ fig12 both residuals at 6.25
fig, axes = plt.subplots(1, 2, figsize=(W, 2.0), dpi=DPI)
for ax, k in zip(axes, "AB"):
    r = evaluate_holdout(studies[k], 6.25)
    sc = topview(ax, points[k], r["cp_corrected"] - r["cp_hf"], -0.08, 0.08, "Study %s · ψ = 6.25°\ncorrected − HF, RMSE %.4f" % (k, r["corrected"]["rmse"]), s=marker[k])
colorbar(fig, sc, axes, "error in Cp")
save(fig, "residuals_625.png")

# ------------------------------------------------------------------ fig14 the pictures, Study A slant
stA, surA, ptsA = studies["A"], studies["A"]["surrogate"], points["A"]
mask = (ptsA[:, 0] >= 0.944 - 0.222) & (ptsA[:, 2] > 0.16)
P = ptsA[mask]
xi = np.linspace(P[:, 0].min(), P[:, 0].max(), 90); yi = np.linspace(P[:, 1].min(), P[:, 1].max(), 150)
X, Y2 = np.meshgrid(xi, yi)


def slant(ax, vals, vmin, vmax, title):
    Z = griddata(P[:, :2], vals[mask], (X, Y2), method="linear")
    ax.imshow(Z, origin="lower", extent=(xi[0], xi[-1], yi[0], yi[-1]), cmap="coolwarm", vmin=vmin, vmax=vmax, aspect="equal", interpolation="bilinear")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(AXIS); sp.set_linewidth(0.5)
    ax.set_title(title, fontsize=8, color=INK, pad=2)


fig = plt.figure(figsize=(W, 2.6), dpi=DPI)
gs = fig.add_gridspec(2, 14, height_ratios=[1, 0.55], wspace=0.25, hspace=0.02)
V = 0.5
for j, a in enumerate(TRAIN_ANGLES):
    slant(fig.add_subplot(gs[0, j]), stA["delta"][:, j], -V, V, "%g°" % a)
ax = fig.add_subplot(gs[0, 7]); ax.axis("off"); ax.text(0.5, 0.5, "=", ha="center", va="center", fontsize=16, color=INK)
slant(fig.add_subplot(gs[0, 8]), surA.mean, -V, V, "mean")
ax = fig.add_subplot(gs[0, 9]); ax.axis("off"); ax.text(0.5, 0.5, "+", ha="center", va="center", fontsize=16, color=INK)
VU = float(np.abs(surA.U[:, :5]).max())
for k in range(4):
    slant(fig.add_subplot(gs[0, 10 + k]), surA.U[:, k], -VU, VU, r"$\mathbf{u}_%d$" % (k + 1))
fine = np.linspace(0, 15, 61)
ax = fig.add_subplot(gs[1, 0:7]); ax.axis("off")
ax.text(0.45, 0.80, "the seven discrepancy fields Δ(ψ) on the rear slant,", ha="center", va="center", fontsize=8.5, color=INK2, transform=ax.transAxes)
ax.text(0.45, 0.58, "one per training angle, each a column of D", ha="center", va="center", fontsize=8.5, color=INK2, transform=ax.transAxes)
ax.text(0.45, 0.22, r"$\Delta(\psi) \approx \bar\Delta + a_1(\psi)\,\mathbf{u}_1 + a_2(\psi)\,\mathbf{u}_2 + \cdots + a_5(\psi)\,\mathbf{u}_5$", ha="center", va="center", fontsize=9.5, color=INK, transform=ax.transAxes)
ax = fig.add_subplot(gs[1, 8]); ax.axis("off")
ax.text(0.5, 0.78, "the same at\nevery angle", ha="center", va="center", fontsize=7.5, color=INK2, transform=ax.transAxes)
for k in range(4):
    ax = fig.add_subplot(gs[1, 10 + k])
    ax.plot(fine, [surA.splines[k](v) for v in fine], color=BLUE, lw=1.2)
    ax.scatter(TRAIN_ANGLES, surA.coeffs[k], color=BLUE, s=6, zorder=3)
    ax.axhline(0, color=AXIS, lw=0.5)
    ax.set_xticks([0, 15]); ax.set_yticks([]); ax.tick_params(labelsize=7, length=0)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_edgecolor(AXIS)
    ax.set_title(r"$a_%d(\psi)$" % (k + 1), fontsize=7.5, color=INK2, pad=1)
fig.text(0.86, -0.03, "the fifth pattern and its curve are omitted for space", ha="center", fontsize=7, color=INK2)
save(fig, "pictures.png")
