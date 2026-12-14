"""
One figure style for every script (version 4).

Figures are drawn at their final printed width (Elsevier: one column 90 mm =
3.54 in, full page 190 mm = 7.48 in; we use 3.5 and 7.2 in) so that text
sizes are true print sizes: 9 pt titles and axis labels, 8 pt legends and
notes, 7 pt tick labels.  Saved as 600-dpi PNG.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ONE_COLUMN, FULL_WIDTH = 3.5, 7.2
DPI = 600

# one colour per outbreak, used in every figure (colour-blind safe, dark enough on white)
OUTBREAK_COLORS = {"west_texas": "#0b3c74", "upstate_sc": "#c45a00", "short_creek": "#2a8a4a"}
OUTBREAK_MARKERS = {"west_texas": "o", "upstate_sc": "s", "short_creek": "^"}
OUTBREAK_LABELS = {"west_texas": "West Texas 2025", "upstate_sc": "Upstate South Carolina 2025–26",
                   "short_creek": "Short Creek (UT–AZ) 2025–26"}
GREY = "#6B6B6B"


def apply():
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
        "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.titlelocation": "left", "axes.titleweight": "normal",
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "legend.frameon": False, "savefig.dpi": DPI, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03, "pdf.fonttype": 42, "ps.fonttype": 42,
        "lines.linewidth": 1.4, "axes.linewidth": 0.8,
    })


def panel_letter(ax, letter, dx=-0.12, dy=1.04):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=10, fontweight="bold",
            va="bottom", ha="left")
