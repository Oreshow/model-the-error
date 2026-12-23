# -*- coding: utf-8 -*-
"""Study C figures. Run from the repo root.

Study C figures: interpolation against the delta correction, per test angle.

Form: two categorical series on a log axis (values span 40x), one gray context
series. Dots joined by a thin connector so the gap reads at each angle; bars are
wrong on a log scale (no baseline). Extrapolation angles get a shaded column and
a direct label; everything else is carried by the axis and legend.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#898781"
INK, INK2, GRID, AXIS, SURF, SHADE = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7", "#fcfcfb", "#f0efec"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5})


def rows_of(path, key=None):
    d = json.load(open(path))
    r = d[key] if key else d
    return sorted(r, key=lambda x: x["target"])


def plot(rows, title, out):
    fig, ax = plt.subplots(figsize=(9.2, 4.8), dpi=200)
    fig.patch.set_facecolor(SURF); ax.set_facecolor(SURF)
    x = np.arange(len(rows))
    ang = [r["target"] for r in rows]
    raw = np.array([r["raw"] for r in rows])
    pod = np.array([r["pod"] for r in rows])
    dlt = np.array([r["delta"] for r in rows])
    ext = [r["kind"] == "extrap" for r in rows]

    for i, e in enumerate(ext):
        if e:
            ax.axvspan(i - 0.5, i + 0.5, color=SHADE, lw=0, zorder=0)
            ax.text(i, 1.15e-3, "outside the\nsampled range", ha="center", va="bottom",
                    fontsize=7.5, color=INK2, linespacing=1.15)
    for i in x:
        ax.plot([i, i], [pod[i], dlt[i]], color=AXIS, lw=1.5, zorder=1, solid_capstyle="round")

    ax.scatter(x, raw, s=110, marker="_", color=GRAY, lw=2, zorder=2, label="coarse solve, no correction")
    ax.scatter(x, dlt, s=70, color=BLUE, zorder=3, label="delta correction", edgecolor=SURF, lw=1.5)
    ax.scatter(x, pod, s=70, color=ORANGE, zorder=3, label="interpolate the fine solves", edgecolor=SURF, lw=1.5)

    # direct labels only where the story is: the two ends, where correction exceeds "no correction"
    for i, e in enumerate(ext):
        if e:
            ax.annotate("%.3f" % dlt[i], (i, dlt[i]), xytext=(9, 0), textcoords="offset points",
                        fontsize=8, color=BLUE, va="center")
            ax.annotate("%.3f" % pod[i], (i, pod[i]), xytext=(9, 0), textcoords="offset points",
                        fontsize=8, color=ORANGE, va="center")

    ax.set_yscale("log"); ax.set_ylim(1e-3, 2e-1)
    ax.set_xticks(x); ax.set_xticklabels(["%g°" % a for a in ang])
    ax.set_ylabel("field error, RMSE of ΔCp  (log scale)", color=INK2)
    ax.set_xlabel("test angle, yaw ψ", color=INK2)
    ax.tick_params(colors=INK2, length=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_title(title, loc="left", color=INK, fontsize=11.5, pad=14)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.16),
              handletextpad=0.4, columnspacing=1.6)
    fig.tight_layout()
    fig.savefig(out, facecolor=SURF); plt.close(fig)
    print("wrote", out)


os.makedirs("figures/studyC", exist_ok=True)
plot(rows_of("data/studyC_loo_A.json"),
     "Study A · error at each held-out angle, interpolation against the correction",
     "figures/studyC/01_A_interpolation_vs_correction.png")
plot(rows_of("data/studyC_loo_B.json"),
     "Study B · error at each held-out angle, interpolation against the correction",
     "figures/studyC/02_B_interpolation_vs_correction.png")
