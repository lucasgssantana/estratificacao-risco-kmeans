"""Visual identity: one palette and one type scale for every figure.

The palette runs from ink blue (regulation) to amber (dysregulation), the two
ends of the severity axis the study is about. Blue and amber stay distinct
under deuteranopia and protanopia, and both print legibly in greyscale.
"""
from __future__ import annotations

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

INK = "#1F3A5F"        # lower-distress profile, regulation end
AMBER = "#D9822B"      # higher-distress profile, dysregulation end
SLATE = "#5B6770"      # comparators, reference marks
MIST = "#C9D1D9"       # null distributions, background structure
PAPER = "#FFFFFF"
ALERT = "#B3261E"      # reserved for the observed statistic against a null

SEVERITY = LinearSegmentedColormap.from_list("severity", [INK, "#7A8FA6", "#E8D5B5", AMBER])

SIZES = (9, 8, 7)      # base, annotation/legend, ticks (pt)
COLUMN_IN, PAGE_IN = 3.5, 7.2


def apply(sizes: tuple[int, int, int] = SIZES) -> None:
    base, mid, small = sizes
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Inter", "Source Sans 3", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": base, "axes.titlesize": base, "axes.labelsize": base,
        "legend.fontsize": mid, "xtick.labelsize": small, "ytick.labelsize": small,
        "axes.titleweight": "regular", "axes.titlelocation": "left", "axes.titlepad": 6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": SLATE, "axes.labelcolor": "#1B1F23", "xtick.color": SLATE, "ytick.color": SLATE,
        "xtick.direction": "out", "ytick.direction": "out", "axes.linewidth": 0.8,
        "legend.frameon": False, "figure.facecolor": PAPER, "axes.facecolor": PAPER,
        "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
        "svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def letter(ax, text: str, dx: float = -0.12, dy: float = 1.04) -> None:
    ax.text(dx, dy, text, transform=ax.transAxes, fontweight="bold",
            fontsize=mpl.rcParams["font.size"] + 1, va="bottom", ha="right")
