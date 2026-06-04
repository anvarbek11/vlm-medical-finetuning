"""
make_lfm2_modality_matrix.py
============================
Produces figures/fig_lfm2_modality_matrix.png for the M.Sc. thesis
(EPFL LiGHT template).

Figure: All LFM2-450M fine-tuned conditions (15 rows, 3 groups) × 3 benchmarks.
Left panel  — raw accuracy heatmap (per-column normalised, Blues cmap).
Right panel — Δ vs ZS-LFM2 heatmap (custom diverging cmap: terracotta → grey → navy).

Groups (top → bottom):
  ABL (rows 0-5)  — single-dataset ablations
  MIX (rows 6-11) — LLaVA-fraction mixing sweep
  P2  (rows 12-14)— Pillar 2 modality split

Data source: master_corrected_table.csv (single source of truth).

Layout  : (10, 7) inches, two panels side-by-side, right-edge colourbar on Δ panel.
Style   : Matches fig_campaign_b / fig_mixing_curve / fig_ablation_heatmap.
Output  : figures/fig_lfm2_modality_matrix.png, 300 DPI, white background.
No in-figure title — LaTeX caption handles it.
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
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
# Data — 15 rows × 3 benchmarks, traced to master_corrected_table.csv
# Group order: ABL (6), MIX (6), P2 (3)
# ---------------------------------------------------------------------------
run_names  = [
    "lfm2-busi",      "lfm2-covidus",   "lfm2-ct2us",
    "lfm2-ddti",      "lfm2-iuxray",    "lfm2-medtrinity",
    "lfm2-mix0",     "lfm2-mix20",    "lfm2-mix50",
    "lfm2-mix71",    "lfm2-mix83",    "lfm2-mix100",
    "lfm2-rad",       "lfm2-path",      "lfm2-radpath",
]
modalities = [
    "BUSI (breast US)",  "COVID-US (lung)",  "CT2US (CT->US)",
    "DDTI (thyroid)",    "IU-Xray (chest)",  "MedTrinity",
    "0 % LLaVA",         "20 % LLaVA",       "50 % LLaVA",
    "71 % LLaVA",        "83 % LLaVA",       "100 % LLaVA",
    "Radiology",         "Pathology",         "Mixed",
]

data = np.array([
    # GMAI    SLAKE   PathVQA
    [20.62,  16.21,  30.85],   # ABL-busi
    [23.19,  17.25,  30.15],   # ABL-covidus
    [22.26,  17.34,  31.05],   # ABL-ct2us
    [20.11,  15.83,  30.45],   # ABL-ddti
    [20.90,  15.08,  30.45],   # ABL-iuxray
    [22.11,  13.10,  31.20],   # ABL-medtrinity
    [22.04,  18.76,  30.90],   # MIX-lfm2-0
    [22.53,  17.25,  31.60],   # MIX-lfm2-20
    [22.70,  19.04,  31.75],   # MIX-lfm2-50
    [24.11,  17.72,  31.45],   # MIX-lfm2-71
    [23.36,  17.06,  31.00],   # MIX-lfm2-83
    [21.27,  15.46,  30.75],   # MIX-lfm2-100
    [23.27,  18.85,  31.60],   # P2-radonly
    [23.19,  19.32,  31.55],   # P2-pathonly
    [23.71,  18.85,  31.00],   # P2-mixed
], dtype=float)

zs = np.array([20.24, 16.68, 30.30])   # ZS-LFM2-450M
col_headers = ["GMAI-MMBench", "SLAKE (en)", "PathVQA"]
n_rows, n_cols = data.shape

# ---- Panel 1: per-column normalisation ----
col_vmin = np.array([20.0, 13.0, 30.0])
col_vmax = np.array([25.0, 20.0, 32.0])
norm1 = np.zeros_like(data)
for ci in range(n_cols):
    lo, hi = col_vmin[ci], col_vmax[ci]
    norm1[:, ci] = np.clip((data[:, ci] - lo) / (hi - lo), 0.0, 1.0)

# ---- Panel 2: delta vs ZS ----
delta = data - zs[np.newaxis, :]

# ---------------------------------------------------------------------------
# Custom diverging colourmap: terracotta → pale grey → deep navy
# ---------------------------------------------------------------------------
div_cmap = LinearSegmentedColormap.from_list(
    "thesis_div",
    [(0.0, "#C58A6A"), (0.5, "#F0F0F0"), (1.0, "#1F3A60")],
)
DIV_VMIN, DIV_VMAX = -4.0, 4.0

# ---------------------------------------------------------------------------
# Style constants
# ---------------------------------------------------------------------------
NAVY      = "#1F3A60"
AXIS_COL  = "#444444"
GREY_COL  = "#888888"
SEP_COL   = "white"

FS_CELL   =  9
FS_HDR    = 10
FS_RNAME  =  9
FS_RMOD   =  7.5
FS_GROUP  =  9
FS_CB     =  8

# ---------------------------------------------------------------------------
# Build figure — two side-by-side axes
# ---------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(10, 7),
    gridspec_kw={"width_ratios": [1, 1], "wspace": 0.04},
)
fig.patch.set_facecolor("white")

# ===========================================================================
# PANEL 1 — raw accuracy (per-column normalised Blues)
# ===========================================================================
im1 = ax1.imshow(norm1, cmap="Blues", vmin=0, vmax=1, aspect="auto")

# Cell text
for ri in range(n_rows):
    for ci in range(n_cols):
        val  = data[ri, ci]
        norm = norm1[ri, ci]
        col  = "white" if norm >= 0.5 else NAVY
        ax1.text(ci, ri, f"{val:.2f}",
                 ha="center", va="center",
                 fontsize=FS_CELL, color=col)

# Group separator lines
for sep_y in (5.5, 11.5):
    ax1.axhline(sep_y, color=SEP_COL, linewidth=3.5, zorder=5)

# Column headers at top
ax1.xaxis.tick_top()
ax1.xaxis.set_label_position("top")
ax1.set_xticks(range(n_cols))
ax1.set_xticklabels(col_headers,
                    fontsize=FS_HDR, fontweight="semibold", color=NAVY)

# Y-axis: empty ticks + manual two-line labels
# get_yaxis_transform(): x = axes fraction, y = data coords (inverted: 0=top)
ax1.set_yticks(range(n_rows))
ax1.set_yticklabels([""] * n_rows)

for ri, (name, mod) in enumerate(zip(run_names, modalities)):
    # Run name — monospace, navy (upper of the two lines)
    ax1.text(-0.03, ri - 0.20, name,
             transform=ax1.get_yaxis_transform(),
             ha="right", va="bottom",
             fontsize=FS_RNAME, fontfamily="monospace",
             color=NAVY, clip_on=False)
    # Modality — italic grey (lower of the two lines)
    ax1.text(-0.03, ri + 0.20, mod,
             transform=ax1.get_yaxis_transform(),
             ha="right", va="top",
             fontsize=FS_RMOD, style="italic",
             color=GREY_COL, clip_on=False)

# Tick params
ax1.tick_params(axis="both", length=0)
for spine in ax1.spines.values():
    spine.set_visible(False)

# ===========================================================================
# PANEL 2 — Δ vs ZS (custom diverging colourmap)
# ===========================================================================
im2 = ax2.imshow(delta, cmap=div_cmap,
                 vmin=DIV_VMIN, vmax=DIV_VMAX, aspect="auto")

# Cell text: signed delta, one decimal; white if |Δ| > 2, dark otherwise
for ri in range(n_rows):
    for ci in range(n_cols):
        d    = delta[ri, ci]
        col  = "white" if abs(d) > 2.0 else AXIS_COL
        sign = "+" if d >= 0 else ""
        ax2.text(ci, ri, f"{sign}{d:.1f}",
                 ha="center", va="center",
                 fontsize=FS_CELL, color=col)

# Group separator lines
for sep_y in (5.5, 11.5):
    ax2.axhline(sep_y, color=SEP_COL, linewidth=3.5, zorder=5)

# Column headers at top
ax2.xaxis.tick_top()
ax2.xaxis.set_label_position("top")
ax2.set_xticks(range(n_cols))
ax2.set_xticklabels(col_headers,
                    fontsize=FS_HDR, fontweight="semibold", color=NAVY)

# No row labels on panel 2
ax2.set_yticks(range(n_rows))
ax2.set_yticklabels([""] * n_rows)

# Tick params
ax2.tick_params(axis="both", length=0)
for spine in ax2.spines.values():
    spine.set_visible(False)

# Colourbar
divider2 = make_axes_locatable(ax2)
cax2 = divider2.append_axes("right", size="6%", pad=0.12)
cb2  = fig.colorbar(im2, cax=cax2)
cb2.set_ticks([-4, -2, 0, 2, 4])
cb2.set_ticklabels(["-4", "-2", "0", "+2", "+4"],
                   fontsize=FS_CB, color=AXIS_COL)
cb2.ax.tick_params(length=0, labelcolor=AXIS_COL)
cb2.outline.set_visible(False)
cb2.set_label("Δ vs lfm2-base (pp)",
              fontsize=FS_CB, color=GREY_COL, labelpad=8)

# ===========================================================================
# Group labels — left margin of panel 1, rotated 90°
# x = axes fraction (negative = outside left spine)
# y = data coords
# ===========================================================================
group_defs = [("Ablation", 2.5), ("Mixing sweep", 8.5), ("Modality split", 13.0)]
for label, y_ctr in group_defs:
    ax1.text(-0.46, y_ctr, label,
             transform=ax1.get_yaxis_transform(),
             ha="center", va="center",
             fontsize=FS_GROUP, fontweight="semibold",
             color=NAVY, clip_on=False, rotation=90)

# Thin vertical bracket lines to visually bind each group (optional accent)
bracket_spans = [(0, 5), (6, 11), (12, 14)]
for (r0, r1), (_, y_ctr) in zip(bracket_spans, group_defs):
    ax1.annotate(
        "", xy=(-0.36, r0 - 0.45), xytext=(-0.36, r1 + 0.45),
        xycoords=ax1.get_yaxis_transform(),
        textcoords=ax1.get_yaxis_transform(),
        arrowprops=dict(arrowstyle="-", color=NAVY, lw=0.8),
        clip_on=False,
    )

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
out_dir  = os.path.dirname(os.path.abspath(__file__))
out_path = os.path.join(out_dir, "fig_lfm2_modality_matrix.png")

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
