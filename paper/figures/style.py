"""Shared figure style: IEEE single column (3.45 in), Times, same colour + line style per model.

Palette validated with the dataviz skill's validator (light mode): all checks pass; two hues sit
below 3:1 contrast on white, so every series also has its own line style and marker (readable in
black-and-white print) and a legend.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COL_W = 3.45
MODELS = ["mg_ecfm", "bp1", "bp2", "bp3", "bp4"]
LABEL = {"mg_ecfm": "MG-ECFM", "bp1": "BP1 EARN+RXT-J", "bp2": "BP2 GNN+AE", "bp3": "BP3 CARE-GNN",
         "bp4": "BP4 ARGUS"}
SHORT = {"mg_ecfm": "MG-ECFM", "bp1": "BP1", "bp2": "BP2", "bp3": "BP3", "bp4": "BP4"}
COLOR = {"mg_ecfm": "#257de0", "bp1": "#f47230", "bp2": "#00b894", "bp3": "#6a4ce2", "bp4": "#ec4647"}
LS = {"mg_ecfm": "-", "bp1": "--", "bp2": "-.", "bp3": ":", "bp4": (0, (5, 1.5, 1, 1.5, 1, 1.5))}
MARK = {"mg_ecfm": "o", "bp1": "s", "bp2": "^", "bp3": "D", "bp4": "v"}
LW = {"mg_ecfm": 1.6, "bp1": 1.0, "bp2": 1.0, "bp3": 1.1, "bp4": 1.0}
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"


def setup():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8,
        "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
        "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
    })


def save(fig, out_dir, stem):
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    print("wrote", out_dir / f"{stem}.png")
