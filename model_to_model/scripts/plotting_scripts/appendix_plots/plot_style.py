import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np

# ── Canvas & axes ──────────────────────────────────────────────
# heatmaps
# FIGURE_WIDTH = 10.0  # 7.0  # 3.5 inches (single column); use 7.0 for double
# FIGURE_HEIGHT = 10  # inches
# # self-distance line plot
# FIGURE_WIDTH = 10.0  # 7.0  # 3.5 inches (single column); use 7.0 for double
# FIGURE_HEIGHT = 3  # inches
# self distance box plot
FIGURE_WIDTH = 7.0  # 7.0  # 3.5 inches (single column); use 7.0 for double
FIGURE_HEIGHT = 3  # inches
AXIS_LINEWIDTH = 0.8  # pt — all four spines

# ── Typography ─────────────────────────────────────────────────
FONT_FAMILY = "sans-serif"
FONT_SIZE_LABEL = 16  # axis labels (x/y)
FONT_SIZE_TICK = 10  # tick labels
FONT_SIZE_TITLE = 14
FONT_SIZE_LEGEND = 12

# ── Lines & markers ────────────────────────────────────────────
LINE_WIDTH = 2
MARKER_SIZE = 3
CAP_SIZE = 3  # error bar cap size

# ── Color palette ──────────────────────────────────────────────
PALETTE = np.hstack(
    ["#648FFF", "#FFB000"]
)  # ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]


def apply_style():
    """Call once at the top of every plotting script."""
    mpl.rcParams.update(
        {
            # Font
            "font.family": FONT_FAMILY,
            "font.size": FONT_SIZE_TICK,
            "axes.labelsize": FONT_SIZE_LABEL,
            "axes.titlesize": FONT_SIZE_TITLE,
            "xtick.labelsize": FONT_SIZE_TICK,
            "ytick.labelsize": FONT_SIZE_TICK,
            "legend.fontsize": FONT_SIZE_LEGEND,
            # Axes
            "axes.linewidth": AXIS_LINEWIDTH,
            "axes.spines.top": False,  # remove top spine (common in papers)
            "axes.spines.right": False,  # remove right spine
            # Ticks
            "xtick.major.width": AXIS_LINEWIDTH,
            "ytick.major.width": AXIS_LINEWIDTH,
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            "xtick.direction": "out",
            "ytick.direction": "out",
            # Lines
            "lines.linewidth": LINE_WIDTH,
            "lines.markersize": MARKER_SIZE,
            # Layout
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.transparent": True,  # transparent bg for compositing
        }
    )


def get_fig(height=FIGURE_HEIGHT, width=FIGURE_WIDTH):
    """Convenience wrapper — returns a consistently sized (fig, ax)."""
    return plt.subplots(figsize=(width, height))
