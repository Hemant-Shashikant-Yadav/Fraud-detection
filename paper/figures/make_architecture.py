"""Fig. 1 - MG-ECFM architecture diagram, single IEEE column (3.45 in), PDF + 300-dpi PNG.

Run from the repository root:  python paper/figures/make_architecture.py
Drawn with matplotlib only; no data is read.
Left column: the online authorisation path (solid arrows, top to bottom).
Right column: delayed feedback and rule governance (dashed arrows).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 7, "pdf.fonttype": 42, "ps.fonttype": 42})

INK = "#191919"
ONLINE = "#e3eefb"
FEED = "#efefef"
EDGE_ON = "#1f5fae"
EDGE_FB = "#4d4d4d"

W, H = 3.45, 4.15
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 100)
ax.set_ylim(0, 120)
ax.axis("off")


def box(x, y, w, h, title, body, fill):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                                linewidth=0.7, edgecolor=INK, facecolor=fill))
    ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=7, weight="bold", color=INK)
    ax.text(x + w / 2, y + (h - 4.2) / 2, body, ha="center", va="center", fontsize=6.2, color=INK,
            linespacing=1.15)


def arrow(p, q, color=EDGE_ON, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=6, linewidth=0.8, color=color,
                                 linestyle=ls, shrinkA=0, shrinkB=0))


def note(x, y, s, ha="left", va="center"):
    ax.text(x, y, s, fontsize=5.9, color=EDGE_FB, va=va, ha=ha, style="italic")


L, LW = 1.0, 42.5    # left column x, width
R, RW = 56.5, 42.5   # right column x, width
ax.text(L + LW / 2, 119, "Online path (per transaction)", ha="center", va="top", fontsize=6.6,
        style="italic", color=INK)
ax.text(R + RW / 2, 119, "Delayed feedback and governance", ha="center", va="top", fontsize=6.6,
        style="italic", color=INK)

# left column, top -> bottom
box(L, 102, LW, 12, "Payment event $e_t$", "amount $m_t$, sender, receiver", ONLINE)
box(L, 81, LW, 16, "Causal ledger", "32 features from events with\nstep $<\\tau_t$; post-event\nbalance fields removed", ONLINE)
box(L, 52, LW, 24, "Detector",
    "temporal GraphSAGE with\nsimilarity filter; denoising-\nautoencoder residual; rule\ntriggers $\\phi_{KB}$; XGBoost\nfusion; isotonic calibration", ONLINE)
box(L, 27, LW, 20, "Budgeted CS-ACRC", "action of least expected\ncost given $p_t$, $m_t$, the\nprice $\\nu_t$ and shift $\\theta_t$", ONLINE)
box(L, 4, LW, 18, "Action", "Approve, Step-Up,\nHold or Block", ONLINE)
for y0, y1 in ((102, 97), (81, 76), (52, 47), (27, 22)):
    arrow((L + LW / 2, y0 - 0.4), (L + LW / 2, y1 + 0.4))
ax.text(L + LW / 2 + 1.5, 49.5, "$p_t$", fontsize=6.6, va="center")

# right column, bottom -> top
box(R, 4, RW, 18, "Delayed labels", "disputes and chargebacks\nreleased after 1 to 14 days", FEED)
box(R + 11, 27, RW - 11, 20, "TD-TPF recovery", "traces missed\nfraud through\nmule hops\nwithin 24 h", FEED)
box(R, 52, RW, 24, "Martingale gate",
    "admit if $M^{\\mathrm{adm}}_t \\geq 1/\\alpha$\n(precision $> p_0$); roll back\nif $M^{\\mathrm{rb}}_t \\geq 1/\\alpha$ (FPR $> q_0$);\nversioned rule store", FEED)
box(R, 81, RW, 16, "Subjective-Logic screen", "opinion $(b,d,u,a)$ with\nprovenance and freshness", FEED)
box(R, 102, RW, 12, "Candidate rules", "expert, mined or adversarial", FEED)

arrow((R + RW / 2, 102 - 0.4), (R + RW / 2, 97 + 0.4), color=EDGE_FB, ls="--")   # candidates -> SL
arrow((R + RW / 2, 81 - 0.4), (R + RW / 2, 76 + 0.4), color=EDGE_FB, ls="--")    # SL -> gate
arrow((L + LW + 0.6, 9), (R - 0.6, 9), color=EDGE_FB, ls="--")                   # action -> labels
note((L + LW + R) / 2, 7.2, "outcome", ha="center", va="top")
arrow((R - 0.6, 17), (L + LW + 0.6, 33), color=EDGE_FB, ls="--")                 # labels -> router
note((L + LW + R) / 2 + 0.5, 30.5, "update\n$\\nu_t, \\theta_t$", ha="center", va="bottom")
arrow((R + 5, 22 + 0.4), (R + 5, 52 - 0.4), color=EDGE_FB, ls="--")              # labels -> gate
note(R + 6.0, 24.8, "$y$", ha="left")
arrow((R + RW - 15, 22 + 0.4), (R + RW - 15, 27 - 0.4), color=EDGE_FB, ls="--")  # labels -> recovery
arrow((R - 0.6, 64), (L + LW + 0.6, 64), color=EDGE_FB, ls="--")                 # gate -> detector
note((L + LW + R) / 2, 66.0, "active\nrules", ha="center", va="bottom")

for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
    fig.savefig(OUT / f"fig1_architecture.{ext}", **kw)
print("wrote", OUT / "fig1_architecture.png")
