"""Shared figure style: one colour per configuration in every figure, sized for an IEEE column.

Levels L0-L4 are ORDINAL (more machine authority = darker), so they take a one-hue ramp, light to dark
(validated: monotone lightness, light end >= 2:1 on white). Reference baselines are neutral greys. Identity
never rests on colour alone: every figure also uses axis labels, marker shapes or line styles.
"""
from __future__ import annotations

COL_W_IN = 3.45                    # IEEE single-column width in inches
DPI = 300
FIG2_SIZE = (COL_W_IN, 1.90)       # levels vs baselines (two panels)
FIG3_SIZE = (COL_W_IN, 2.10)       # stress tests (two panels)

SHORT = {"User-only (L0)": "L0", "L1 Guarded": "L1", "L2 Bounded selection": "L2", "L3 Supervised": "L3",
         "L4 Conditional": "L4", "Simple blend": "Blend", "Autonomy-only": "Auto", "Oracle": "Oracle",
         "L3 without R6": "L3 no R6"}
COLOR = {"L0": "#86b6ef", "L1": "#5598e7", "L2": "#2a78d6", "L3": "#1c5cab", "L4": "#0d366b",
         "Blend": "#6f6e69", "Auto": "#96958f", "Oracle": "#96958f", "L3 no R6": "#1c5cab"}
MARKER = {"L0": "o", "L1": "v", "L2": "s", "L3": "^", "L4": "D", "Blend": "X", "Auto": "P", "Oracle": "*",
          "L3 no R6": "^"}
LINESTYLE = {"L1": "-", "L2": "-", "L3": "-", "L4": "-", "Blend": (0, (4, 2)), "Auto": (0, (1, 1.5)), "Oracle": (0, (5, 1.5, 1, 1.5)),
             "L3 no R6": (0, (1, 1.6))}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e1"


def apply():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "lines.linewidth": 1.4, "lines.markersize": 4.5,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "legend.frameon": False, "savefig.dpi": DPI, "figure.dpi": DPI,
    })
    return plt


def placeholder(path: str, size: tuple, label: str):
    """A grey panel of exactly the size of the real figure, so the paper layout does not move when the
    figure is swapped in by fill_paper.py."""
    plt = apply()
    fig = plt.figure(figsize=size)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("#f1f0ec")
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("#b9b8b2"); s.set_linewidth(0.8)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.text(0.5, 0.56, label, ha="center", va="center", fontsize=8, color=INK, transform=ax.transAxes)
    ax.text(0.5, 0.40, "placeholder: generated from the Ninapro logs by run_all.py\nand inserted by fill_paper.py",
            ha="center", va="center", fontsize=6.5, color=MUTED, transform=ax.transAxes)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
