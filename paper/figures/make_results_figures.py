"""Result figures of the paper, drawn from the experiment outputs (no hand-entered numbers).

  fig2_cost_curve      lowest net loss at each intervention-rate cap (PaySim test stream)
                       <- reports/paper_runs/v3_full_gpu/paysim_full/paper_analysis.json  (models.*.cost_curve)
  fig3_window_pr_auc   per-window PR-AUC and frauds per window (PaySim test stream)
                       <- reports/paper_runs/v3_full_gpu/paysim_full/drift_evaluation_results.csv
  fig4_router_budget   cumulative intervention rate and intervention price of the online router
                       <- reports/paper_runs/v3_full_gpu/paysim_full/drift_evaluation_results.csv  (mg_ecfm rows)

Run from the repository root:  python paper/figures/make_results_figures.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style  # noqa: E402
from style import COL_W, COLOR, LABEL, LS, LW, MARK, MODELS, SHORT  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
REP = ROOT / "reports" / "paper_runs" / "v3_full_gpu" / "paysim_full"
CAPS = ["0.01", "0.02", "0.03", "0.05"]


def fig_cost_curve():
    M = json.loads((REP / "paper_analysis.json").read_text())["models"]
    x = [100 * float(c) for c in CAPS]
    fig, ax = plt.subplots(figsize=(COL_W, 2.2))
    for m in MODELS:
        y = [M[m]["cost_curve"][c]["net_loss"] / 1e6 for c in CAPS]
        ax.plot(x, y, color=COLOR[m], ls=LS[m], lw=LW[m], marker=MARK[m], ms=4.2 if m == "mg_ecfm" else 3.6,
                mec="white", mew=0.5, label=LABEL[m], zorder=3 if m == "mg_ecfm" else 2)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v:g}" for v in x])
    ax.set_xlim(0.7, 5.3)
    ax.set_xlabel("Intervention-rate cap (% of transactions)")
    ax.set_ylabel("Lowest net loss (million units)")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}" if v in (20, 30, 50) else ""))
    ax.legend(loc="upper right", ncol=1, handlelength=2.6)
    style.save(fig, OUT, "fig2_cost_curve")
    plt.close(fig)


def fig_window_pr_auc():
    d = pd.read_csv(REP / "drift_evaluation_results.csv")
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(COL_W, 2.85), sharex=True,
                                 gridspec_kw={"height_ratios": [2.4, 1], "hspace": 0.12})
    for m in MODELS:
        w = d[d.model == m].sort_values("window").dropna(subset=["pr_auc"])
        ax.plot(w.window, w.pr_auc, color=COLOR[m], ls=LS[m], lw=LW[m] if m == "mg_ecfm" else 0.8,
                label=SHORT[m], marker=MARK[m] if m == "mg_ecfm" else None, ms=2.2,
                zorder=3 if m == "mg_ecfm" else 2)
    ax.set_ylabel("PR-AUC in window")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower left", ncol=5, fontsize=6.2, handlelength=2.0, columnspacing=0.8,
              bbox_to_anchor=(0, 1.0), borderaxespad=0.2)
    w = d[d.model == "mg_ecfm"].sort_values("window")
    bx.bar(w.window, w.n_fraud, width=0.8, color="#9c9c9c")
    bx.set_ylabel("Frauds")
    bx.set_xlabel("Chronological test window")
    bx.set_xlim(0.3, w.window.max() + 0.7)
    style.save(fig, OUT, "fig3_window_pr_auc")
    plt.close(fig)


def fig_router():
    hp = json.loads((ROOT / "configs" / "hyperparams.json").read_text())["conformal_crc"]["budgeted_bayes"]
    rho = 100 * hp["intervention_budget"]
    w = pd.read_csv(REP / "drift_evaluation_results.csv")
    w = w[w.model == "mg_ecfm"].sort_values("window")
    n = w.n_transactions.to_numpy()
    k = (w.intervention_rate.to_numpy() * n)
    cum_n = np.cumsum(n)
    cum = 100 * np.cumsum(k) / cum_n
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(COL_W, 2.6), sharex=True,
                                 gridspec_kw={"height_ratios": [1.6, 1], "hspace": 0.14})
    ax.step(cum_n / 1000, cum, where="pre", color=COLOR["mg_ecfm"], lw=1.4, label="Cumulative intervention rate")
    ax.axhline(rho, color="#191919", lw=0.9, ls=(0, (2, 2)), label=f"Budget $\\rho$ = {rho:g} %")
    ax.set_ylabel("Interventions (%)")
    ax.set_ylim(0, max(8, cum.max() * 1.1))
    ax.legend(loc="upper right", fontsize=6.4)
    nu = w.budget_price_nu.to_numpy()
    bx.step(cum_n / 1000, nu / 1000, where="pre", color="#555555", lw=1.1)
    bx.set_ylabel("Price $\\nu$ (10$^3$)")
    bx.set_xlabel("Test transactions processed (thousands)")
    bx.set_xlim(0, cum_n[-1] / 1000)
    style.save(fig, OUT, "fig4_router_budget")
    plt.close(fig)


if __name__ == "__main__":
    style.setup()
    which = sys.argv[1:] or ["cost", "windows", "router"]
    if "cost" in which:
        fig_cost_curve()
    if "windows" in which:
        fig_window_pr_auc()
    if "router" in which:
        fig_router()
