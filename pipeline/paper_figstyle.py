"""
Shared figure style for the low-N surrogate paper.

Every paper figure imports this so TBCM and BM panels are directly comparable:
same fonts, sizes, method colours/markers, axis limits, and vector output.
Figures carry no in-image titles; the LaTeX caption does that job.

Method palette validated with the dataviz skill's validator (light mode, all
pairs): TabPFN blue, RF orange, NN aqua, PR violet. Colour encodes the regressor
family, line style the variant (dashed = target alone, solid = transfer), and
each family also has its own marker, so identity never rests on colour alone.
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import paths as PT  # noqa: E402

REPO = PT.ROOT
FIG_DIR = PT.FIGURES
TABLE_DIR = os.path.join(PT.RESULTS, "tables")

OUTPUTS = ["F0", "SPL", "ACFL", "PC"]
OUTPUT_LABEL = {"F0": "$f_o$", "SPL": "SPL", "ACFL": "ACFL", "PC": "PC"}
TARGET_LABEL = {"tbcm": "BCM$\\rightarrow$TBCM", "bm": "BCM$\\rightarrow$BM"}

FAMILY_COLOR = {"TabPFN": "#2a78d6", "RF": "#eb6834", "NN": "#1baf7a", "PR": "#4a3aa7"}
FAMILY_MARKER = {"TabPFN": "o", "RF": "s", "NN": "D", "PR": "^"}
GRAY = "#52514e"

# method key in the stats JSON -> (legend label, family, line style, line width)
METHOD_STYLE = {
    "PR_base":      ("PR, target alone",           "PR", "--", 1.3),
    "RF_base":      ("RF, target alone",           "RF", "--", 1.3),
    "NN_base":      ("NN, target alone",           "NN", "--", 1.3),
    "PR_trans":     ("PR, transfer",               "PR", "-", 1.6),
    "RF_trans":     ("RF, transfer (TransRF)",     "RF", "-", 1.6),
    "NN_trans":     ("NN, transfer",               "NN", "-", 1.6),
    "TabPFN_joint": ("TabPFN, joint head",         "TabPFN", "-", 2.4),
    "TabPFN":       ("TabPFN, single heads",       "TabPFN", ":", 1.3),
}

# Shared axis limits so the two targets read on the same scale.
N_LIM = (8, 620)
R2_LIM = (-0.5, 1.02)
NRMSE_LIM = {"F0": (0, 0.26), "SPL": (0, 0.24), "ACFL": (0, 0.26), "PC": (0, 0.30)}

RC = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "grid.color": "#d9d8d4",
    "grid.linewidth": 0.5,
    "lines.markersize": 4.5,
    "pdf.fonttype": 42,        # embed TrueType so text stays text in the PDF
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
}


def apply():
    plt.rcParams.update(RC)


def save(fig, name, subdir=None):
    """Write <name>.pdf (for LaTeX) and a low-res <name>.png preview."""
    d = FIG_DIR if subdir is None else os.path.join(FIG_DIR, subdir)
    os.makedirs(d, exist_ok=True)
    fig.savefig(os.path.join(d, f"{name}.pdf"))
    fig.savefig(os.path.join(d, f"{name}.png"), dpi=150)
    plt.close(fig)
    print(f"  saved: {os.path.relpath(os.path.join(d, name), REPO)}.pdf")
