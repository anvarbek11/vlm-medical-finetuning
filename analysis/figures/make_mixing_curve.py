"""
make_mixing_curve.py
====================
Produces figures/fig_mixing_curve.png for the M.Sc. thesis (EPFL LiGHT template).

Figure: LLaVA-Instruct fraction mixing sweep — LLaMA-3.2-11B vs LFM2-VL-450M
across three medical-VQA benchmarks (GMAI-MMBench / SLAKE (English) / PathVQA n=2000).

Six matched LLaVA-fraction points per architecture (0, 20, 50, 71, 83, 91/100 %).
Threshold region 71→83 % shaded across all panels.
The high-end LLaMA endpoint (e3-llama, 91 %) uses a star marker.

Data source: master_corrected_table.csv (single source of truth).

Layout  : 3 rows × 1 column, panel order GMAI → SLAKE → PathVQA.
Style   : Matches fig_campaign_b.png — sans-serif, minimal spines, bottom legend strip.
Output  : figures/fig_mixing_curve.png, 300 DPI, white background.
No in-figure title — LaTeX caption handles it.
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import numpy as np

# ---------------------------------------------------------------------------
# Font setup — sans-serif, prefer Source Sans Pro / Helvetica family
# ---------------------------------------------------------------------------
matplotlib.rcParams["font.family"] = "sans-serif"
for family in ("Source Sans Pro", "Source Sans 3", "Helvetica Neue",
               "Helvetica", "Arial", "DejaVu Sans"):
    try:
        import matplotlib.font_manager as fm
        fm.findfont(fm.FontProperties(family=family), fallback_to_default=False)
        matplotlib.rcParams["font.sans-serif"] = [family]
        break
    except Exception:
        continue

matplotlib.rcParams.update({
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.spines.left":  False,
    "figure.dpi":        150,
    "mathtext.fontset":  "dejavusans",
})

# ---------------------------------------------------------------------------
# Data — traced to master_corrected_table.csv
# ---------------------------------------------------------------------------
fracs_llama = [0,     20,    50,     71,     83,     91]
# run names: A1-llama, MIX-llama-20, MIX-llama-50, MIX-llama-71, MIX-llama-83, e3-llama
gmai_llama  = [22.81, 22.00, 23.23, 22.02, 48.57, 46.40]
slake_llama = [19.42, 17.81, 18.38, 16.02, 31.01, 29.22]
pvqa_llama  = [27.75, 27.00, 26.75, 25.70, 32.07, 31.25]

fracs_lfm2  = [0,     20,    50,     71,     83,     100]
# run names: MIX-lfm2-0, MIX-lfm2-20, MIX-lfm2-50, MIX-lfm2-71, MIX-lfm2-83, MIX-lfm2-100
gmai_lfm2   = [22.04, 22.53, 22.70, 24.11, 23.36, 21.27]
slake_lfm2  = [18.76, 17.25, 19.04, 17.72, 17.06, 15.46]
pvqa_lfm2   = [30.90, 31.60, 31.75, 31.45, 31.00, 30.75]

benchmarks = ["GMAI-MMBench", "SLAKE (English)", "PathVQA (n=2000)"]

scores_llama = {
    "GMAI-MMBench":     gmai_llama,
    "SLAKE (English)":  slake_llama,
    "PathVQA (n=2000)": pvqa_llama,
}
scores_lfm2 = {
    "GMAI-MMBench":     gmai_lfm2,
    "SLAKE (English)":  slake_lfm2,
    "PathVQA (n=2000)": pvqa_lfm2,
}

zs = {
    "GMAI-MMBench":     {"LLaMA": 35.41, "LFM2": 20.24},
    "SLAKE (English)":  {"LLaMA": 31.20, "LFM2": 16.68},
    "PathVQA (n=2000)": {"LLaMA": 32.10, "LFM2": 30.30},
}

ylim = {
    "GMAI-MMBench":     (15, 55),
    "SLAKE (English)":  (10, 35),
    "PathVQA (n=2000)": (24, 34),
}
ytick_step = {
    "GMAI-MMBench":     10,
    "SLAKE (English)":  5,
    "PathVQA (n=2000)": 2,
}

# ---------------------------------------------------------------------------
# Colours and style constants
# ---------------------------------------------------------------------------
COL_LLAMA = "#1F3A60"   # deep navy   — matches B2-llama in fig_campaign_b
COL_LFM2  = "#6B7A8F"   # medium slate — matches B3-fixed-v2 in fig_campaign_b

NAVY      = "#1F3A60"
SPINE_COL = "#CCCCCC"
GRID_COL  = "#E8E8E8"
ZS_COL    = "#999999"
ZS_LBL    = "#888888"
AXIS_COL  = "#444444"
TICK_COL  = "#555555"
THRESH_FC = "#E8EEF5"

ZS_LW  = 0.8
ZS_LS  = (0, (5, 4))
LW     = 1.6
MS_CIR = 6
MS_STR = 14

FS_TITLE = 12
FS_AXIS  = 10
FS_TICK  = 9
FS_ZS    = 8.5
FS_ANNOT = 8.5

# ---------------------------------------------------------------------------
# Build figure
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(3, 1, figsize=(7, 10))
fig.patch.set_facecolor("white")

xticks = [0, 20, 50, 71, 83, 100]

for row, bench in enumerate(benchmarks):
    ax = axes[row]
    ylo, yhi = ylim[bench]

    vals_l = scores_llama[bench]
    vals_f = scores_lfm2[bench]

    # ---- Gridlines ----
    ax.set_axisbelow(True)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(ytick_step[bench]))
    ax.grid(axis="y", color=GRID_COL, linewidth=0.7, zorder=1)

    # ---- Threshold region 71→83 ----
    ax.axvspan(71, 83, facecolor=THRESH_FC, alpha=0.6, zorder=1)

    # ---- ZS reference lines ----
    zs_llama = zs[bench]["LLaMA"]
    zs_lfm2  = zs[bench]["LFM2"]

    ax.axhline(zs_llama, color=ZS_COL, linewidth=ZS_LW, linestyle=ZS_LS, zorder=2)
    ax.axhline(zs_lfm2,  color=ZS_COL, linewidth=ZS_LW, linestyle=ZS_LS, zorder=2)

    # ZS labels — offset vertically if the two lines are within 2 pp (PathVQA: 1.8 pp)
    gap    = abs(zs_llama - zs_lfm2)
    offset = 0.5 if gap < 2.0 else 0.0
    ax.text(
        101, zs_llama + offset,
        f"llama-base {zs_llama:.1f}",
        va="center", ha="left",
        fontsize=FS_ZS, style="italic",
        color=ZS_LBL, clip_on=False,
    )
    ax.text(
        101, zs_lfm2 - offset,
        f"lfm2-base {zs_lfm2:.1f}",
        va="center", ha="left",
        fontsize=FS_ZS, style="italic",
        color=ZS_LBL, clip_on=False,
    )

    # ---- LFM2 curve — all circles ----
    ax.plot(fracs_lfm2, vals_f, color=COL_LFM2, linewidth=LW, zorder=4)
    ax.plot(
        fracs_lfm2, vals_f,
        linestyle="none", marker="o", markersize=MS_CIR,
        markerfacecolor=COL_LFM2, markeredgecolor="white",
        markeredgewidth=0.8, zorder=5,
    )

    # ---- LLaMA curve — circles for first 5 points, star for e3-llama endpoint ----
    ax.plot(fracs_llama, vals_l, color=COL_LLAMA, linewidth=LW, zorder=4)
    # Circles for fraction 0–83
    ax.plot(
        fracs_llama[:-1], vals_l[:-1],
        linestyle="none", marker="o", markersize=MS_CIR,
        markerfacecolor=COL_LLAMA, markeredgecolor="white",
        markeredgewidth=0.8, zorder=5,
    )
    # Star for e3-llama endpoint (fraction 91)
    ax.plot(
        fracs_llama[-1], vals_l[-1],
        linestyle="none", marker="*", markersize=MS_STR,
        markerfacecolor=COL_LLAMA, markeredgecolor="white",
        markeredgewidth=1.0, zorder=5,
    )

    # ---- GMAI-panel endpoint annotations only ----
    if row == 0:
        ax.text(
            91, 49, "46.4",
            ha="center", va="bottom",
            fontsize=FS_ANNOT, color=COL_LLAMA,
        )
        ax.text(
            100, 17, "21.3",
            ha="center", va="top",
            fontsize=FS_ANNOT, color=COL_LFM2,
        )

    # ---- Axes limits ----
    ax.set_ylim(ylo, yhi)
    ax.set_xlim(-3, 103)

    # ---- Spines — bottom only ----
    ax.spines["bottom"].set_color(SPINE_COL)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.spines["left"].set_visible(False)

    # ---- Tick params ----
    ax.tick_params(axis="y", length=0, labelsize=FS_TICK, labelcolor=TICK_COL)
    ax.tick_params(axis="x", length=0, labelsize=FS_TICK, labelcolor=TICK_COL)

    # ---- X-axis ticks — label only on bottom panel ----
    ax.set_xticks(xticks)
    if row < 2:
        ax.tick_params(labelbottom=False)
    else:
        ax.set_xticklabels([str(t) for t in xticks])
        ax.set_xlabel("LLaVA-Instruct fraction (%)", fontsize=FS_AXIS, color=AXIS_COL)

    # ---- Y-axis label ----
    ax.set_ylabel("Accuracy (%)", fontsize=FS_AXIS, color=AXIS_COL)

    # ---- Panel title — semibold navy, centred ----
    ax.set_title(bench, fontsize=FS_TITLE, fontweight="semibold",
                 color=NAVY, loc="center", pad=10)

# ---------------------------------------------------------------------------
# Bottom legend strip
# ---------------------------------------------------------------------------
leg_llama = Line2D(
    [0], [0],
    color=COL_LLAMA, linewidth=LW,
    marker="o", markersize=MS_CIR,
    markerfacecolor=COL_LLAMA, markeredgecolor="white", markeredgewidth=0.8,
    label="LLaMA-11B mixing",
)
leg_lfm2 = Line2D(
    [0], [0],
    color=COL_LFM2, linewidth=LW,
    marker="o", markersize=MS_CIR,
    markerfacecolor=COL_LFM2, markeredgecolor="white", markeredgewidth=0.8,
    label="LFM2-450M mixing",
)
leg_thresh = mpatches.Patch(
    facecolor=THRESH_FC, edgecolor="none",
    label="Threshold region",
)

fig.legend(
    handles=[leg_llama, leg_lfm2, leg_thresh],
    bbox_to_anchor=(0.5, 0.02),
    loc="center",
    ncol=3,
    frameon=False,
    fontsize=9,
    columnspacing=2.5,
    handlelength=2.0,
)

# ---------------------------------------------------------------------------
# Spacing
# ---------------------------------------------------------------------------
fig.subplots_adjust(
    hspace=0.55,
    left=0.10, right=0.86,
    top=0.95,  bottom=0.10,
)

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
out_dir  = os.path.dirname(os.path.abspath(__file__))
out_path = os.path.join(out_dir, "fig_mixing_curve.png")

fig.savefig(
    out_path,
    dpi=300,
    bbox_inches="tight",
    pad_inches=0.15,
    facecolor="white",
    transparent=False,
)
print(f"Saved: {out_path}")

from PIL import Image
img = Image.open(out_path)
w, h = img.size
print(f"Dimensions: {w} × {h} px  ({w/300:.2f} × {h/300:.2f} in at 300 DPI)")
