"""
make_campaign_b.py
==================
Produces figures/fig_campaign_b.png for the M.Sc. thesis (EPFL LiGHT template).

Figure: Campaign B 2×2 results — four fine-tuned VLM configurations
(LLaMA-11B vs LFM2-450M) × (LR=1e-5 vs LR=1e-4) across three
medical-VQA benchmarks (GMAI-MMBench / SLAKE (English) / PathVQA n=2000).

Layout  : 3 rows × 1 column, one panel per benchmark (top → bottom).
Style   : Clean EPFL presentation aesthetic — single-hue palette,
          bold bar labels, soft gridlines, bottom-only spine, legend strip.
Output  : figures/fig_campaign_b.png, 300 DPI, white background.
No in-figure title — the LaTeX caption handles it.
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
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
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.spines.left":   False,
    "xtick.direction":    "out",
    "ytick.direction":    "out",
    "figure.dpi":         150,   # screen; saved at 300
    "mathtext.fontset":   "dejavusans",
})

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
models    = ["llama-mixed", "llama-mixed-highLR", "lfm2-mixed", "lfm2-mixed-highLR"]
xticklabs = ["llama-mixed", "llama-mixed-highLR", "lfm2-mixed", "lfm2-mixed-highLR"]

scores = {
    "GMAI-MMBench":       [46.40, 35.52, 24.73, 23.63],
    "SLAKE (English)":    [29.22, 19.04, 16.40, 18.94],
    "PathVQA (n=2000)":   [31.25, 22.05, 30.65, 28.40],
}

zs = {
    "GMAI-MMBench":     {"LLaMA": 35.41, "LFM2": 20.24},
    "SLAKE (English)":  {"LLaMA": 31.20, "LFM2": 16.68},
    "PathVQA (n=2000)": {"LLaMA": 32.10, "LFM2": 30.30},
}

ylim = {
    "GMAI-MMBench":     55,
    "SLAKE (English)":  35,
    "PathVQA (n=2000)": 40,
}

# ---------------------------------------------------------------------------
# Colour palette — encodes 2×2 design
# ---------------------------------------------------------------------------
COLOURS = [
    "#6B9BD1",  # e3-llama      LLaMA-11B conservative  (medium blue)
    "#1F3A60",  # B2-llama      LLaMA-11B aggressive    (deep navy)
    "#B8C5D6",  # B1-fixed-v2   LFM2-450M conservative  (light blue-grey)
    "#6B7A8F",  # B3-fixed-v2   LFM2-450M aggressive    (medium slate)
]

NAVY         = "#1F3A60"
SPINE_COL    = "#CCCCCC"
GRID_COL     = "#E8E8E8"
ZS_COL       = "#999999"
ZS_LABEL_COL = "#888888"
AXIS_COL     = "#444444"
TICK_COL     = "#555555"
ZS_LW        = 0.8
ZS_LS        = (0, (5, 4))

FS_TITLE     = 12
FS_AXIS      = 10
FS_TICK      = 9
FS_BAR_VAL   = 11
FS_ZS        = 8.5

# ---------------------------------------------------------------------------
# Build figure
# ---------------------------------------------------------------------------
benchmarks = list(scores.keys())
fig, axes = plt.subplots(3, 1, figsize=(7, 10))
fig.patch.set_facecolor("white")

x         = np.arange(len(models))
bar_width  = 0.65

bar_handles = []   # collect for legend

for row, bench in enumerate(benchmarks):
    ax   = axes[row]
    vals = scores[bench]
    ymax = ylim[bench]

    # ---- Gridlines (behind bars) ----
    ax.set_axisbelow(True)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(10))
    ax.grid(axis="y", color=GRID_COL, linewidth=0.7, zorder=1)

    # ---- Bars ----
    bars = ax.bar(
        x, vals,
        width=bar_width,
        color=COLOURS,
        edgecolor="none",
        zorder=3,
    )
    if row == 0:
        bar_handles = bars   # save for legend (same colours each panel)

    # ---- Bar value labels — above bar, bold, colour-matched ----
    for bar, val in zip(bars, vals):
        h   = bar.get_height()
        mid = bar.get_x() + bar.get_width() / 2
        ax.text(
            mid, h + 0.02 * ymax,
            f"{val:.1f}",
            ha="center", va="bottom",
            fontsize=FS_BAR_VAL,
            fontweight="bold",
            color=bar.get_facecolor(),
            zorder=4,
        )

    # ---- ZS reference lines ----
    zs_llama = zs[bench]["LLaMA"]
    zs_lfm2  = zs[bench]["LFM2"]

    ax.axhline(zs_llama, color=ZS_COL, linewidth=ZS_LW,
               linestyle=ZS_LS, zorder=2)
    ax.axhline(zs_lfm2,  color=ZS_COL, linewidth=ZS_LW,
               linestyle=ZS_LS, zorder=2)

    # ZS labels at right edge
    x_label = len(models) - 0.5 + bar_width / 2 - 0.08
    ax.text(
        x_label, zs_llama,
        f"llama-base {zs_llama:.1f}",
        va="center", ha="left",
        fontsize=FS_ZS, style="italic",
        color=ZS_LABEL_COL,
        clip_on=False,
    )
    ax.text(
        x_label, zs_lfm2,
        f"lfm2-base {zs_lfm2:.1f}",
        va="center", ha="left",
        fontsize=FS_ZS, style="italic",
        color=ZS_LABEL_COL,
        clip_on=False,
    )

    # ---- Axes limits ----
    ax.set_ylim(0, ymax)
    ax.set_xlim(-0.55, len(models) - 0.45)

    # ---- Spines — keep only bottom ----
    ax.spines["bottom"].set_color(SPINE_COL)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.spines["left"].set_visible(False)     # redundant (rcParams), but explicit

    # ---- Tick params ----
    ax.tick_params(axis="y", length=0, labelsize=FS_TICK, labelcolor=TICK_COL)
    ax.tick_params(axis="x", length=0, labelsize=FS_TICK, labelcolor=TICK_COL)

    # ---- X-tick labels — single-line run name, no mathtext ----
    ax.set_xticks(x)
    ax.set_xticklabels(xticklabs, fontsize=FS_TICK, color=TICK_COL)

    # ---- Axis y-label ----
    ax.set_ylabel("Accuracy (%)", fontsize=FS_AXIS, color=AXIS_COL)

    # ---- Panel title — semibold, navy, centred ----
    ax.set_title(bench, fontsize=FS_TITLE, fontweight="semibold",
                 color=NAVY, loc="center", pad=10)

# ---------------------------------------------------------------------------
# Bottom legend strip
# ---------------------------------------------------------------------------
legend_entries = [
    mpatches.Patch(facecolor=COLOURS[0], edgecolor="none",
                   label="LLaMA-11B  LR=1e-5"),
    mpatches.Patch(facecolor=COLOURS[1], edgecolor="none",
                   label="LLaMA-11B  LR=1e-4"),
    mpatches.Patch(facecolor=COLOURS[2], edgecolor="none",
                   label="LFM2-450M  LR=1e-5"),
    mpatches.Patch(facecolor=COLOURS[3], edgecolor="none",
                   label="LFM2-450M  LR=1e-4"),
]

fig.legend(
    handles=legend_entries,
    bbox_to_anchor=(0.5, 0.02),
    loc="center",
    ncol=4,
    frameon=False,
    fontsize=9,
    columnspacing=2.0,
    handlelength=1.0,
    handleheight=1.0,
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
out_path = os.path.join(out_dir, "fig_campaign_b.png")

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
