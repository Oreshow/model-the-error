"""
Surface-field figures: the Delta map and the five-panel holdout comparison.

    python make_field_figures.py            # both studies, 200 dpi
    python make_field_figures.py --dpi 300

Self-contained: reads the .vtp exports in cfd/surfaces/, so it does not need
OpenFOAM or the original case tree.
"""
from __future__ import annotations

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from svd_delta import (  # noqa: E402
    HOLDOUT_ANGLES, STUDIES, apply_map, error_cut, evaluate_holdout,
    load_study, metrics,
)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FIG = os.path.join(ROOT, "figures")
SLANT_X0 = 0.944 - 0.222          # where the 25 deg slant starts


def tag(y: float) -> str:
    return str(y).replace(".0", "").replace(".", "")


def smooth_field(ax, u, v, val, cmap, lo, hi, nlev=200):
    """Continuous colour field from scattered surface points.

    A scatter plot draws one marker per mesh node and reads as 'mesh markings'.
    Delaunay triangulating the projected points and filling contours gives a
    genuinely smooth field instead.

    These views flatten a 3-D surface to 2-D, so nodes from different faces can
    land on the same spot; duplicates are collapsed first (keeping the mean) or
    the triangulation degenerates. Long thin triangles bridging concave gaps --
    across the wheel-stilt cut-outs, say -- are dropped so the field does not
    bleed across holes.
    """
    key = np.round(np.c_[u, v], 9)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    uu, vv = u[first], v[first]
    acc = np.bincount(inv, weights=val, minlength=len(first))
    cnt = np.bincount(inv, minlength=len(first))
    vals = acc / np.maximum(cnt, 1)

    if len(uu) < 3:
        return ax.scatter(u, v, c=val, cmap=cmap, vmin=lo, vmax=hi, s=4, linewidths=0)

    tri = mtri.Triangulation(uu, vv)
    t = tri.triangles
    su, sv = uu[t], vv[t]
    side = np.sqrt(np.diff(su[:, [0, 1, 2, 0]], axis=1) ** 2
                   + np.diff(sv[:, [0, 1, 2, 0]], axis=1) ** 2)
    tri.set_mask(side.max(axis=1) > max(6.0 * np.median(side.max(axis=1)), 1e-12))

    cs = ax.tricontourf(tri, np.clip(vals, lo, hi),
                        levels=np.linspace(lo, hi, nlev), cmap=cmap, extend="both")
    try:
        cs.set_edgecolor("face")            # kill hairline seams between bands
    except AttributeError:
        for c in getattr(cs, "collections", []):
            c.set_edgecolor("face")
    return cs


def regions(pts):
    """The five faces of the body, each with its own 2-D projection."""
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    return [
        ("roof",                (z > 0.26) & (x < SLANT_X0 + 0.01), x, y, "x [m]", "y [m]"),
        ("slant 25$^\\circ$",   (x >= SLANT_X0 - 0.01) & (z > 0.16), x, y, "x [m]", "y [m]"),
        ("base",                (x > 0.936), y, z, "y [m]", "z [m]"),
        ("side",                (np.abs(y) > 0.185) & (x <= 0.936), x, z, "x [m]", "z [m]"),
        ("underbody",           (z < 0.06) & (x <= 0.936), x, y, "x [m]", "y [m]"),
    ]


def holdout_figure(study, psi: float, dpi: int) -> str:
    cfg = study["cfg"]
    r = evaluate_holdout(study, psi)
    pts = study["pts_hf"]
    lf, corr, hf = r["cp_lf"], r["cp_corrected"], r["cp_hf"]
    err_lf, err = lf - hf, corr - hf

    allv = np.concatenate([lf, corr, hf])
    vmin, vmax = np.percentile(allv, 0.5), np.percentile(allv, 99.5)
    # Both error panels share ONE scale, set by the larger (raw LF) error.
    # Autoscaling the corrected panel to its own range makes a residual 20x
    # smaller look as vivid as the pressure field, which reads as "the
    # correction did nothing". Sharing the scale is the honest comparison.
    emax = float(np.percentile(np.abs(err_lf), 99.5))

    cols = ["raw LF (new run)", "LF + $\\delta$ corrected", "true HF (new run)",
            "error BEFORE\nraw LF $-$ HF", "error AFTER\ncorrected $-$ HF"]
    data = [lf, corr, hf, err_lf, err]
    regs = regions(pts)

    fig, ax = plt.subplots(len(regs), 5, figsize=(32, 4.4 * len(regs)))
    sp = se = None
    for ri, (lab, mask, u, v, xl, yl) in enumerate(regs):
        for ci in range(5):
            a = ax[ri, ci]
            cm, lo, hi = ("bwr", -emax, emax) if ci >= 3 else ("coolwarm", vmin, vmax)
            sc = smooth_field(a, u[mask], v[mask], data[ci][mask], cm, lo, hi)
            a.set_aspect("equal")
            a.tick_params(labelsize=9)
            if ri == 0:
                a.set_title(cols[ci], fontsize=14,
                            color="#c1443c" if ci == 3 else ("#1b7837" if ci == 4 else "black"))
            if ci == 0:
                a.set_ylabel(f"{lab}\n{yl}", fontsize=11)
            if ri == len(regs) - 1:
                a.set_xlabel(xl, fontsize=11)
            if ci == 2:
                sp = sc
            if ci == 4:
                se = sc

    cb1 = fig.colorbar(sp, ax=ax[:, :3], shrink=0.55, pad=0.01)
    cb2 = fig.colorbar(se, ax=ax[:, 3:], shrink=0.55, pad=0.02)
    cb1.ax.tick_params(labelsize=10); cb1.set_label("$C_p$", size=13)
    cb2.ax.tick_params(labelsize=10)
    cb2.set_label("error $\\Delta C_p$  (both panels, same scale)", size=12)

    fig.suptitle(
        f"{cfg['name']}  —  PROSPECTIVE HOLDOUT at $\\psi$ = {psi}$^\\circ$, never seen by the surrogate\n"
        f"basis from all 7 training angles, {study['surrogate'].n_modes} modes  —  "
        f"R$^2$ {r['raw']['r2']:.4f} $\\to$ {r['corrected']['r2']:.4f},  "
        f"NRMSE {100*r['raw']['nrmse']:.2f}% $\\to$ {100*r['corrected']['nrmse']:.2f}%,  "
        f"RMSE {r['raw']['rmse']:.4f} $\\to$ {r['corrected']['rmse']:.4f}  "
        f"({100*r['cut']:.1f}% error cut)\n"
        f"the two error panels share one colour scale: BEFORE is saturated, "
        f"AFTER is near-blank — that blankness is the result",
        fontsize=13)

    out = os.path.join(FIG, f"study{study['key']}",
                       f"{'05' if psi < 8 else '06'}_holdout_psi{tag(psi)}.png")
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out


def delta_figure(study, dpi: int) -> tuple[str, str]:
    """The discrepancy field at psi = 0, plus its point-wise distribution."""
    cfg = study["cfg"]
    pts = study["pts_hf"]
    j = 0                                    # psi = 0 is the first training angle
    d = study["delta"][:, j]
    cp_hf = study["cp_hf"][:, j]
    regs = regions(pts)

    dmax = float(np.percentile(np.abs(d), 99.5))
    vmin, vmax = np.percentile(cp_hf, 0.5), np.percentile(cp_hf, 99.5)

    fig, ax = plt.subplots(2, len(regs), figsize=(5.2 * len(regs), 8.4))
    s1 = s2 = None
    for ci, (lab, mask, u, v, xl, yl) in enumerate(regs):
        s1 = smooth_field(ax[0, ci], u[mask], v[mask], cp_hf[mask], "coolwarm", vmin, vmax)
        s2 = smooth_field(ax[1, ci], u[mask], v[mask], d[mask], "bwr", -dmax, dmax)
        for row in (0, 1):
            ax[row, ci].set_aspect("equal")
            ax[row, ci].tick_params(labelsize=8)
            ax[row, ci].set_xlabel(xl, fontsize=9)
        ax[0, ci].set_title(lab, fontsize=12)
        if ci == 0:
            ax[0, ci].set_ylabel(f"HF $C_p$\n{yl}", fontsize=10)
            ax[1, ci].set_ylabel(f"$\\Delta C_p$ = HF $-$ LF\n{yl}", fontsize=10)

    fig.colorbar(s1, ax=ax[0, :], shrink=0.8, pad=0.01, label="$C_p$")
    fig.colorbar(s2, ax=ax[1, :], shrink=0.8, pad=0.01, label="$\\Delta C_p$")
    frac = 100 * np.linalg.norm(d) / np.linalg.norm(cp_hf)
    fig.suptitle(f"{cfg['name']}  —  $\\psi$ = 0$^\\circ$:  the HF field, and the discrepancy the surrogate must learn\n"
                 f"RMS $\\Delta$ = {np.sqrt((d**2).mean()):.4f},  "
                 f"$\\|\\Delta\\| / \\|C_{{p,HF}}\\|$ = {frac:.1f}%,  "
                 f"range {d.min():+.3f} … {d.max():+.3f}", fontsize=13)
    out1 = os.path.join(FIG, f"study{study['key']}", "03_delta_field_yaw00.png")
    fig.savefig(out1, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    # distribution
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(d, bins=140, color="#7b3294", alpha=0.85)
    ax[0].axvline(0, color="k", lw=1, ls=":")
    ax[0].set_xlabel("$\\Delta C_p$"), ax[0].set_ylabel("surface points")
    ax[0].set_title(f"point-wise distribution  (mean {d.mean():+.4f})")
    ax[0].grid(alpha=0.3)

    # Upper-surface centreline only. Taking every point with |y| < 0.01 grabs
    # the roof AND the underbody, and plotting both against x zigzags between
    # the two surfaces. Restrict to z > 0.15 (roof + slant), then average any
    # points sharing an x so the trace is single-valued.
    sel = (np.abs(pts[:, 1]) < 0.012) & (pts[:, 2] > 0.15)
    xs = np.round(pts[sel, 0], 4)
    xu, inv = np.unique(xs, return_inverse=True)
    cnt = np.bincount(inv, minlength=len(xu))
    hf_line = np.bincount(inv, weights=cp_hf[sel], minlength=len(xu)) / cnt
    d_line = np.bincount(inv, weights=d[sel], minlength=len(xu)) / cnt
    ax[1].plot(xu, hf_line, lw=1.5, c="#17794c", label="HF $C_p$")
    ax[1].plot(xu, d_line, lw=1.5, c="#7b3294", label="$\\Delta C_p$")
    ax[1].axhline(0, color="k", lw=0.8, ls=":")
    ax[1].axvline(SLANT_X0, color="k", lw=0.8, ls="--", alpha=0.5)
    ax[1].text(SLANT_X0, ax[1].get_ylim()[1] * 0.9, " slant starts", fontsize=8, color="#555")
    ax[1].set_xlabel("x [m]"), ax[1].set_ylabel("$C_p$")
    ax[1].set_title("upper-surface centreline"), ax[1].grid(alpha=0.3)
    ax[1].legend(fontsize=9)
    fig.suptitle(f"{cfg['name']}  —  is the discrepancy biased or noisy?", fontsize=12)
    fig.tight_layout()
    out2 = os.path.join(FIG, f"study{study['key']}", "04_delta_stats_yaw00.png")
    fig.savefig(out2, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out1, out2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("studies", nargs="*", default=["A", "B"])
    args = ap.parse_args()

    for key in args.studies:
        print(f"\nStudy {key}  (dpi={args.dpi})")
        study = load_study(key, verbose=False)
        study["key"] = key
        for p in delta_figure(study, args.dpi):
            print(f"  wrote {os.path.relpath(p, ROOT)}")
        for psi in HOLDOUT_ANGLES:
            p = holdout_figure(study, float(psi), args.dpi)
            print(f"  wrote {os.path.relpath(p, ROOT)}")


if __name__ == "__main__":
    main()
