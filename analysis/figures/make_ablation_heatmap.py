"""
make_ablation_heatmap.py
========================
Produces figures/fig_ablation_heatmap.png for the M.Sc. thesis (EPFL LiGHT template).

Figure: LFM2-450M single-dataset ablation — six modality-specific fine-tunes
(one training corpus per column, one epoch each) across three medical-VQA
benchmarks (rows: GMAI-MMBench / SLAKE (English) / PathVQA n=2000).

Columns sorted by sample count ascending (left = smallest, right = largest),
making the absence of monotonic improvement with dataset size visually direct.

Colour encoding: per-row normalisation to [0, 1] for maximum within-row
contrast; raw accuracy displayed as cell text. Single colourbar on the right.

Data source: master_corrected_table.csv (single source of truth).

Layout  : 1 heatmap, figsize=(8, 3.6) inches (wide-and-short).
Style   : Matches fig_campaign_b.png / fig_mixing_curve.png aesthetic.
Output  : figures/fig_ablation_heatmap.png, 300 DPI, white background.
No in-figure title — LaTeX caption handles it.
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1 import make_axes_locatable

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
    "figure.dpi":       150,
    "mathtext.fontset": "dejavusans",
})

# ---------------------------------------------------------------------------
# Data — sorted by sample count ASCENDING
# DDTI (347) → BUSI (773) → IU-Xray (2,964) → CT2US (6,461)
#           → COVID-US (30,101) → MedTrinity (~1 M)
# ---------------------------------------------------------------------------
col_names  = ["lfm2-ddti", "lfm2-busi", "lfm2-iuxray", "lfm2-ct2us", "lfm2-covidus", "lfm2-medtrinity"]
col_counts = ["347",   "773",   "2,964",   "6,461", "30,101",   "~1.0 M"]

# Rows: GMAI, SLAKE, PathVQA
data = np.array([
    [20.11, 20.62, 20.90, 22.26, 23.19, 22.11],   # GMAI
    [15.83, 16.21, 15.08, 17.34, 17.25, 13.10],   # SLAKE
    [30.45, 30.85, 30.45, 31.05, 30.15, 31.20],   # PathVQA
])

row_names = ["GMAI",   "SLAKE",  "PathVQA"]
row_zs    = [20.24,    16.68,    30.30]

# Per-row normalisation to [0, 1] for colour mapping
norm_data = np.zeros_like(data)
for i in range(data.shape[0]):
    lo, hi = data[i].min(), data[i].max()
    norm_data[i] = (data[i] - lo) / (hi - lo) if hi > lo else np.zeros(data.shape[1])

# ---------------------------------------------------------------------------
# Style constants
# ---------------------------------------------------------------------------
NAVY     = "#1F3A60"
AXIS_COL = "#444444"
GREY_COL = "#888888"
TEXT_LGT = "white"
TEXT_DRK = NAVY

FS_CELL  = 11
FS_YTICK = 9.5
FS_XTICK = 8.5
FS_XCNT  = 9
FS_CB    = 8

# ---------------------------------------------------------------------------
# Build figure
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(1, 1, figsize=(8, 3.6))
fig.patch.set_facecolor("white")

# ---- Heatmap ----
im = ax.imshow(norm_data, cmap="Blues", vmin=0, vmax=1, aspect="auto")

# ---- Cell text: raw accuracy, auto-contrast colour ----
for ri in range(data.shape[0]):
    for ci in range(data.shape[1]):
        raw  = data[ri, ci]
        norm = norm_data[ri, ci]
        col  = TEXT_LGT if norm >= 0.5 else TEXT_DRK
        ax.text(
            ci, ri,
            f"{raw:.2f}",
            ha="center", va="center",
            fontsize=FS_CELL, color=col,
        )

# ---- Y-axis labels: benchmark name + ZS reference on second line ----
y_labels = [
    f"{name}\n(lfm2-base {zs:.1f}%)"
    for name, zs in zip(row_names, row_zs)
]
ax.set_yticks(range(data.shape[0]))
ax.set_yticklabels(y_labels, fontsize=FS_YTICK, color=AXIS_COL, va="center")

# ---- X-axis: empty ticks; manual two-line labels below axis ----
ax.set_xticks(range(data.shape[1]))
ax.set_xticklabels([""] * data.shape[1])

# get_xaxis_transform(): x = data coords, y = axes fraction (0 = bottom)
for xi, (name, count) in enumerate(zip(col_names, col_counts)):
    ax.text(
        xi, -0.24, name,
        ha="center", va="top",
        fontsize=FS_XTICK, color=AXIS_COL,
        transform=ax.get_xaxis_transform(),
        clip_on=False,
    )
    ax.text(
        xi, -0.48, count,
        ha="center", va="top",
        fontsize=FS_XCNT, style="italic", color=GREY_COL,
        transform=ax.get_xaxis_transform(),
        clip_on=False,
    )

# ---- Tick params — no tick marks ----
ax.tick_params(axis="both", length=0)

# ---- Hide all spines ----
for spine in ax.spines.values():
    spine.set_visible(False)

# ---- Colourbar (single, right edge) ----
divider = make_axes_locatable(ax)
cax = divider.append_axes("right", size="3%", pad=0.18)
cb  = fig.colorbar(im, cax=cax)
cb.set_ticks([0, 1])
cb.set_ticklabels(["Low", "High"], fontsize=FS_CB)
cb.ax.tick_params(length=0, labelcolor=GREY_COL)
cb.outline.set_visible(False)
cb.ax.set_ylabel(
    "within-row\nnormalised",
    fontsize=7.5, color=GREY_COL,
    rotation=270, labelpad=14, va="center",
)

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
out_dir  = os.path.dirname(os.path.abspath(__file__))
out_path = os.path.join(out_dir, "fig_ablation_heatmap.png")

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
