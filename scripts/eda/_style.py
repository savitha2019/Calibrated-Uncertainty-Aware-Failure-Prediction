"""Shared matplotlib style for CUFP EDA figures.

Provides a colorblind-safe palette, serif fonts, 300 dpi,
and a consistent look across all EDA scripts.
"""

import matplotlib as mpl
import matplotlib.pyplot as plt

# Colorblind-safe palette (Tol bright)
PALETTE = [
    "#332288",  # indigo
    "#88CCEE",  # cyan
    "#44AA99",  # teal
    "#117733",  # green
    "#999933",  # olive
    "#DDCC77",  # sand
    "#CC6677",  # rose
    "#882255",  # wine
    "#AA4499",  # purple
]

SPLIT_COLORS = {
    "train": "#332288",
    "val":   "#44AA99",
    "test":  "#CC6677",
    "ood_test": "#882255",
}

def apply_style():
    """Apply the shared CUFP publication style."""
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Bitstream Vera Serif"],
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.1,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linewidth": 0.5,
        "axes.prop_cycle": mpl.cycler(color=PALETTE),
    })
