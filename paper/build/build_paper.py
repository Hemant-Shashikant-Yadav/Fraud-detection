"""Build the conference paper (docx) inside the official IEEE A4 conference template.

    python paper/build/build_paper.py            -> paper/MG_ECFM_DICON2027_Final.docx
                                                  + paper/CLAIMS_TRACE.md

Numbers come only from paper_numbers.load(); citations are numbered by first appearance; figures,
tables, algorithms, equations and sections are numbered by their order in BLOCKS.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from docx.enum.text import WD_ALIGN_PARAGRAPH  # noqa: E402
from docx.shared import Pt  # noqa: E402

import content_method as CM  # noqa: E402
import content_results as CR  # noqa: E402
import content_setup as CS  # noqa: E402
from docx_builder import ROMAN, PaperBuilder  # noqa: E402
from paper_numbers import BPS, CAPS, NAME, load  # noqa: E402

ROOT = HERE.parents[1]
PAPER = ROOT / "paper"
FIG = PAPER / "figures"
TEMPLATE = PAPER / "IEEE-conference-template-a4.docx"
OUT = PAPER / ("MG_ECFM_DICON2027_v4_preview.docx" if os.environ.get("PAPER_PREVIEW") == "1" else "MG_ECFM_DICON2027_Final.docx")

REFS = {
    "rbi": "Reserve Bank of India, *Report on Trend and Progress of Banking in India 2024–25*, Appendix "
           "Table IV.7, \"Frauds in various banking operations based on date of reporting,\" Mumbai, India, "
           "Dec. 2025.",
    "dou2020": "Y. Dou, Z. Liu, L. Sun, Y. Deng, H. Peng, and P. S. Yu, \"Enhancing graph neural "
               "network-based fraud detectors against camouflaged fraudsters,\" in *Proc. 29th ACM Int. Conf. "
               "Inf. Knowl. Manage. (CIKM)*, 2020, pp. 315–324, doi: 10.1145/3340531.3411903.",
    "zhuo2024": "W. Zhuo, Z. Liu, B. Hooi, B. He, G. Tan, R. Fathony, and J. Chen, \"Partitioning message "
                "passing for graph fraud detection,\" in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2024.",
    "alarfaj2025": "F. K. Alarfaj and S. Shahzadi, \"Enhancing fraud detection in banking with deep "
                   "learning: Graph neural networks and autoencoders for real-time credit card fraud "
                   "prevention,\" *IEEE Access*, vol. 13, pp. 20633–20646, 2025, "
                   "doi: 10.1109/ACCESS.2024.3466288.",
    "almazroi2023": "A. A. Almazroi and N. Ayub, \"Online payment fraud detection model using machine "
                    "learning techniques,\" *IEEE Access*, vol. 11, pp. 137188–137203, 2023, "
                    "doi: 10.1109/ACCESS.2023.3339226.",
    "nayak2026": "S. Nayak and A. R. Bushara, \"Uncertainty-aware fraud detection using hybrid transformer "
                 "with gated token mixing and conformal risk control,\" *IEEE Access*, vol. 14, "
                 "pp. 77557–77573, 2026, doi: 10.1109/ACCESS.2026.3694614.",
    "hamilton2017": "W. L. Hamilton, R. Ying, and J. Leskovec, \"Inductive representation learning on large "
                    "graphs,\" in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 30, 2017.",
    "menezes2025": "R. S. Menezes and R. H. Filho, \"Semantic and structural drift in financial knowledge "
                   "graphs: A robustness analysis of GNN-based fraud detectors,\" in *Proc. IEEE Int. Conf. "
                   "Knowledge Graph (ICKG)*, 2025, pp. 285–291, doi: 10.1109/ICKG66886.2025.00044.",
    "angelopoulos2024": "A. N. Angelopoulos, S. Bates, A. Fisch, L. Lei, and T. Schuster, \"Conformal risk "
                        "control,\" in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2024.",
    "gibbs2021": "I. Gibbs and E. Candès, \"Adaptive conformal inference under distribution shift,\" in "
                 "*Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 34, 2021.",
    "feldman2023": "S. Feldman, L. Ringel, S. Bates, and Y. Romano, \"Achieving risk control in online "
                   "learning settings,\" *Trans. Mach. Learn. Res.*, 2023.",
    "angelopoulos2023pid": "A. N. Angelopoulos, E. J. Candès, and R. J. Tibshirani, \"Conformal PID control "
                           "for time series prediction,\" in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, "
                           "vol. 36, 2023, pp. 23047–23074.",
    "shafer2021": "G. Shafer, \"Testing by betting: A strategy for statistical and scientific "
                  "communication,\" *J. Roy. Statist. Soc. A*, vol. 184, no. 2, pp. 407–431, 2021, "
                  "doi: 10.1111/rssa.12647.",
    "ramdas2023": "A. Ramdas, P. Grünwald, V. Vovk, and G. Shafer, \"Game-theoretic statistics and safe "
                  "anytime-valid inference,\" *Statist. Sci.*, vol. 38, no. 4, pp. 576–601, 2023, "
                  "doi: 10.1214/23-STS894.",
    "waudby2024": "I. Waudby-Smith and A. Ramdas, \"Estimating means of bounded random variables by "
                  "betting,\" *J. Roy. Statist. Soc. B*, vol. 86, no. 1, pp. 1–27, 2024, "
                  "doi: 10.1093/jrsssb/qkad009.",
    "josang2016": "A. Jøsang, *Subjective Logic: A Formalism for Reasoning Under Uncertainty*. Cham, "
                  "Switzerland: Springer, 2016, doi: 10.1007/978-3-319-42337-1.",
    "chen2016": "T. Chen and C. Guestrin, \"XGBoost: A scalable tree boosting system,\" in *Proc. 22nd ACM "
                "SIGKDD Int. Conf. Knowl. Discov. Data Min.*, 2016, pp. 785–794, "
                "doi: 10.1145/2939672.2939785.",
    "ieeecis": "IEEE Computational Intelligence Society and Vesta Corporation, \"IEEE-CIS fraud "
               "detection,\" Kaggle competition, 2019. [Online]. Available: "
               "https://www.kaggle.com/c/ieee-fraud-detection",
    "paysim": "E. A. Lopez-Rojas, A. Elmir, and S. Axelsson, \"PaySim: A financial mobile money simulator "
              "for fraud detection,\" in *Proc. 28th European Modeling and Simulation Symp. (EMSS)*, "
              "Larnaca, Cyprus, 2016.",
}

METHOD_INTRO = [
    ("p", "{fig:arch} shows the pipeline. On the online path, each payment is featurised from the causal "
          "ledger, scored by the detector and routed to one of four actions by the budgeted router. On the "
          "governance path, candidate rules pass an opinion screen and the martingale gate before they can "
          "affect a decision; outcomes return after a delay and update the router and the gate."),
]


# --------------------------------------------------------------------------------------------- #
# tables                                                                                         #
# --------------------------------------------------------------------------------------------- #
def detect_table(D):
    M = D["M"]
    cols = [("pr_auc", 3, max), ("roc_auc", 3, max), ("precision", 3, max), ("recall", 3, max),
            ("f1", 3, max), ("brier", 4, min), ("recall_at_fpr_1pct", 3, max)]
    models = ["mg_ecfm"] + BPS
    rows, bold = [], []
    for i, m in enumerate(models, 1):
        row = [NAME[m]]
        for j, (k, d, best) in enumerate(cols, 1):
            v = M[m][k]
            row.append(f"{v:.{d}f}")
            bv = best(M[x][k] for x in models)
            if round(v, d) == round(bv, d):
                bold.append((i, j))
        rows.append(row)
    return dict(caption="Pooled detection metrics on the PaySim test stream",
                header=["Model", "PR-AUC", "ROC-AUC", "Prec.", "Rec.", "F1", "Brier", "R@1%"], size=6.8,
                rows=rows, widths=[0.55, 0.42, 0.53, 0.37, 0.37, 0.35, 0.43, 0.41], bold=bold,
                note="Pooled over 28,259 test transactions (each transaction has equal weight); precision, "
                     "recall and F1 at each model's own *τ*. R@1%: recall at 1 % false-positive rate. "
                     "Bold: best value per column (ties at the shown precision).")


def tests_table(D):
    rows = []
    for b in BPS:
        bo = D[f"boot_{b}"]
        wp, wf, mc = D[f"wil_pr_auc_{b}"], D[f"wil_f1_{b}"], D[f"mcn_{b}"]
        f = lambda p: "< 0.001" if p < 0.001 else f"{p:.3f}"
        rows.append([NAME[b], f"{bo['diff']:+.3f} [{bo['ci95'][0]:+.3f}, {bo['ci95'][1]:+.3f}]",
                     f"{wp['windows_won']}/{wp['windows_lost']} ({f(wp['p_holm4'])})",
                     f"{wf['windows_won']}/{wf['windows_lost']} ({f(wf['p_holm4'])})",
                     f"{mc['b']}/{mc['c']} ({f(mc['p_holm'])})"])
    return dict(caption="Paired tests of MG-ECFM against each baseline",
                header=["vs.", "ΔPR-AUC [95 % CI]", "PR-AUC W/L (*p*)", "F1 W/L (*p*)", "McNemar (*p*)"],
                rows=rows, widths=[0.30, 1.02, 0.74, 0.62, 0.78], size=6.6,
                note="ΔPR-AUC: pooled difference, window-block bootstrap (2,000 resamples). W/L: windows won/"
                     "lost by MG-ECFM, one-sided Wilcoxon signed-rank test. McNemar: transactions only "
                     "MG-ECFM / only the baseline classified correctly at *τ*, exact test. All *p*-values "
                     "Holm-adjusted over the four baselines.")


def cost_table(D):
    rows, bold = [], []
    for i, cap in enumerate(CAPS, 1):
        mg = D[f"cc_{cap}_mg_ecfm"]
        row = [f"{100 * float(cap):g} %", f"{mg['net_loss'] / 1e6:.2f}"]
        bold.append((i, 1))
        for b in BPS:
            ci = D[f"ccb_{cap}_{b}"]["ci95"]
            row.append(f"{D[f'cc_{cap}_{b}']['net_loss'] / 1e6:.2f}" + ("^{†}" if ci[0] <= 0 else ""))
        row.append(f"{mg['fraud_value_stopped_pct']:.1f}")
        rows.append(row)
    return dict(caption="Lowest net loss at equal intervention rate (million units)",
                header=["Cap", "MG-ECFM", "BP1", "BP2", "BP3", "BP4", "Stop. %"],
                rows=rows, widths=[0.40, 0.55, 0.47, 0.47, 0.47, 0.47, 0.52], bold=bold,
                note="Lowest net loss whose intervention rate is at most the cap ({sec:setup}). Stop. %: share "
                     "of fraud value stopped by Hold or Block for MG-ECFM. ^{†}Saving of MG-ECFM not "
                     "significant (window-block bootstrap 95 % CI includes 0); all other savings have CIs "
                     "above 0.")


def ablation_table(D):
    a = D["abl"]
    spec = [("B1_xgboost_only", "XGBoost only", "Binary"),
            ("B2_graph_gate_off", "Gate off (all admitted)", "Adaptive"),
            ("B3_static_crc", "Static router", "Static"),
            ("B4_full_mg_ecfm", "Full MG-ECFM", "Adaptive")]
    rows = []
    for k, name, router in spec:
        r = a.loc[k]
        rules = "—" if k == "B1_xgboost_only" else f"{int(r.kb_rules_ever_admitted)}"
        rows.append([name, router, f"{r.pr_auc:.3f}", f"{r.f1:.3f}", f"{r.net_monetary_loss / 1e6:.2f}",
                     f"{100 * r.intervention_rate:.2f}", rules])
    return dict(caption="Ablation on PaySim",
                header=["Arm", "Router", "PR-AUC", "F1", "Loss (M)", "Interv. %", "Rules"], size=6.8,
                rows=rows, widths=[1.0, 0.52, 0.42, 0.36, 0.44, 0.44, 0.30],
                note="Binary: approve/block at *τ*. XGBoost only: 32 causal features, Platt calibration, no graph, autoencoder or rule base. "
                     "Rules: candidate rules admitted to the active base. The full pipeline includes TD-TPF "
                     "recovery, which recovered nothing ({sec:ablation_res}), so a separate recovery row would "
                     "repeat the last row.")


def ieee_table(D):
    IM, models = D["IM"], ["mg_ecfm"] + BPS
    cols = [("pr_auc", 3, max), ("roc_auc", 3, max), ("recall", 3, max), ("f1", 3, max), ("brier", 3, min)]
    rows, bold = [], []
    for i, m in enumerate(models, 1):
        row = [NAME[m]]
        for j, (k, d, best) in enumerate(cols, 1):
            v = IM[m][k]
            row.append(f"{v:.{d}f}")
            if round(v, d) == round(best(IM[x][k] for x in models), d):
                bold.append((i, j))
        for j, cap in enumerate(("0.01", "0.05"), len(cols) + 1):
            v = D["ie_cc"][cap][m]
            row.append(f"{v / 1e3:.0f}")
            if v == min(D["ie_cc"][cap].values()):
                bold.append((i, j))
        rows.append(row)
    return dict(caption="Detection and loss at equal friction on IEEE-CIS",
                header=["Model", "PR-AUC", "ROC-AUC", "Rec.", "F1", "Brier", "L@1%", "L@5%"], size=6.8,
                rows=rows, widths=[0.55, 0.42, 0.50, 0.37, 0.37, 0.40, 0.42, 0.42], bold=bold,
                note="Pooled over the IEEE-CIS test stream; recall and F1 at each model's own *τ*. L@1%, "
                     "L@5%: lowest net loss (thousand USD) at an intervention rate of at most 1 % or 5 %. "
                     "Bold: best value per column.")


def transfer_table(D):
    S = D["bs"]["summary"]
    models = ["mg_ecfm"] + BPS
    pm = lambda x, k=1e3, d=0: f"{x['mean'] / k:.{d}f} ± {x['sd'] / k:.{d}f}"
    rows, bold = [], []
    for i, m in enumerate(models, 1):
        s = S[m]
        g = s["router_gain_vs_hindsight_pct"]
        rows.append([NAME[m], str(s["pr_auc"]["n"]), pm(s["pr_auc"], 1, 3), pm(s["cap_loss"]["0.03"]),
                     pm(s["router_loss"]), f"{g['mean']:+.1f} ± {g['sd']:.1f}".replace("-", "−")])
    for j, key in ((3, lambda m: S[m]["cap_loss"]["0.03"]["mean"]), (4, lambda m: S[m]["router_loss"]["mean"])):
        bold.append((1 + models.index(min(models, key=key)), j))
    return dict(caption="IEEE-CIS over training seeds: loss at the 3 % cap and with the router on every detector",
                header=["Model", "Seeds", "PR-AUC", "L@3%", "Router", "Gain %"], size=6.8,
                rows=rows, widths=[0.55, 0.38, 0.72, 0.62, 0.62, 0.62], bold=bold,
                note="Mean ± sd over seeds (MG-ECFM: 42, 1–4; baselines: 42, 1, 2). L@3%: lowest net loss "
                     "(thousand USD) at an intervention rate of at most 3 %. Router: net loss (thousand USD) "
                     "when the router (*ρ* = 3 %) is replayed on the detector's scores, windows 2–50. Gain: "
                     "how much less the router lost than the best fixed price chosen with hindsight at the "
                     "same intervention rate.")


def checks_table(D):
    R = D["rc"]["ieee_cis"]["models"]
    cols = ["router_no_shift", "rolling_price", "rolling_top_score", "hindsight_fixed_price"]
    rows = []
    for m in ["mg_ecfm"] + BPS:
        sv = R[m]["0.03"]["router_saving_vs"]
        rows.append([NAME[m]] + [f"{sv[c]['saving_pct']:+.1f}".replace("-", "−") + ("" if sv[c]["significant"] else "^{†}")
                                 for c in cols])
    return dict(caption="IEEE-CIS, *ρ* = 3 %: loss saved by the router against simpler controllers (%)",
                header=["Detector", "No shift", "Rolling price", "Top-score", "Hindsight"], size=6.8,
                rows=rows, widths=[0.62, 0.66, 0.72, 0.68, 0.72],
                note="Router replayed on each detector's seed-42 scores, windows 2–50. No shift: the router with "
                     "*θ* fixed at 0. Rolling price and top-score: label-free controllers described in the "
                     "text. Hindsight: best fixed price on the test labels at the router's intervention rate. "
                     "Positive: the router lost less. ^{†}Window-block bootstrap 95 % CI includes 0.")


def poison_table(D):
    adv = D["adv"]
    rows = []
    for r in sorted(adv.poison_rate.unique()):
        g = adv[(adv.poison_rate == r) & (adv.policy == "mg_ecfm_gate")].iloc[0]
        sl = adv[(adv.poison_rate == r) & (adv.policy == "sl_screen_only")].iloc[0]
        au = adv[(adv.poison_rate == r) & (adv.policy == "auto_admit")].iloc[0]
        rows.append([f"{100 * r:.0f} %", f"{100 * g.false_admission_rate:.1f}", f"{100 * sl.false_admission_rate:.1f}",
                     f"{100 * au.false_admission_rate:.0f}", f"{100 * g.genuine_admission_rate:.1f}",
                     f"{100 * g.rollback_rate_harmful:.0f}",
                     f"{g.time_to_rollback_mean:.2f} / {int(g.time_to_rollback_max)}", f"{g.ville_mc_rate:.4f}"])
    return dict(caption="Simulated rule-poisoning test of the gate",
                header=["Harmful", "FAR gate", "FAR screen", "FAR none", "Gen. adm.", "Rolled back",
                        "Cycles", "Ville MC"],
                rows=rows, widths=[0.42, 0.40, 0.42, 0.38, 0.42, 0.42, 0.50, 0.47],
                note="FAR: % of harmful candidates ever admitted, with the martingale gate, with the opinion "
                     "screen only, and with no gate. Gen. adm.: % of genuine candidates admitted by the gate. "
                     "Rolled back: % of harmful rules injected into the active base that were rolled back; "
                     "Cycles: mean / maximum update cycles to rollback. Ville MC: Monte-Carlo rate at which "
                     "a null rollback e-process crossed 1/*α* (*α* = 0.05).")


# --------------------------------------------------------------------------------------------- #
# document plan                                                                                  #
# --------------------------------------------------------------------------------------------- #
def blocks(D):
    B = []
    H1 = lambda t, lab=None: B.append(("h1", t, lab))
    H2 = lambda t, lab=None: B.append(("h2", t, lab))
    add = lambda items: B.extend(items)
    H1("Introduction", "intro")
    add(CM.INTRO)
    H1("Related Work", "related")
    add(CM.RELATED)
    rt = CM.RELATED_TABLE
    B.append(("tab", "related", dict(caption=rt["caption"], header=rt["header"], rows=rt["rows"],
                                     widths=rt["widths"], note=rt["note"], size=6.5)))
    H1("Threat Model", "threat")
    add(CM.THREAT)
    H1("The MG-ECFM Pipeline", "method")
    add(METHOD_INTRO)
    B.append(("fig", "arch", FIG / "fig1_architecture.png", 3.3,
              "MG-ECFM. Solid arrows: online authorisation path; dashed arrows: delayed outcomes and "
              "parameter updates."))
    H2("Causal Ledger", "ledger")
    add(CM.METHOD_LEDGER)
    H2("Calibrated Detector", "detector")
    add(CM.METHOD_DETECTOR)
    H2("Budgeted Cost-Sensitive Router", "router")
    add(CM.METHOD_ROUTER)
    B.append(("alg", "router", CM.ALG_ROUTER))
    H2("Martingale Rule Gate", "gate")
    add(CM.METHOD_GATE)
    B.append(("alg", "gate", CM.ALG_GATE))
    H2("Recovery and Delayed Labels", "recovery")
    add([("p", CM.METHOD_RECOVERY[0][1].replace("**Recovery and closed loop.** ", ""))])
    H1("Experimental Setup", "setup")
    add(CS.SETUP_DATA)
    hy = CS.HYPER_TABLE
    B.append(("tab", "hyper", dict(caption=hy["caption"], header=hy["header"], rows=hy["rows"],
                                   widths=hy["widths"], size=7, left=True)))
    H1("Results", "results")
    if os.environ.get("PAPER_PREVIEW") == "1":
        add([("p", "**[Preview for review, not for submission.]** The method text above describes the new "
                   "step-size rule. The results below are still those of the earlier rule (the 11 December "
                   "draft) and will be regenerated by paper/experiments/run_router_v4.sh before submission.")])
    H2("Detection", "detect_res")
    add(CR.RESULTS_DETECT[:1])
    B.append(("tab", "detect", detect_table(D)))
    add(CR.RESULTS_DETECT[1:])
    B.append(("tab", "tests", tests_table(D)))
    B.append(("fig", "windows", FIG / "fig3_window_pr_auc.png", 3.3,
              "Per-window PR-AUC on the PaySim test stream (windows without both classes omitted) and "
              "frauds per window."))
    H2("Money at Equal Friction", "cost_res")
    add(CR.RESULTS_COST)
    B.append(("fig", "cost", FIG / "fig2_cost_curve.png", 3.3,
              "Lowest net loss at each intervention-rate cap (log scale)."))
    B.append(("tab", "cost", cost_table(D)))
    H2("Online Router and Budget", "router_res")
    add(CR.RESULTS_ROUTER)
    B.append(("fig", "router", FIG / "fig4_router_budget.png", 3.3,
              "Online router on the test stream: cumulative share of transactions routed to Step-Up, "
              "Hold or Block (top) and intervention price *ν* (bottom), per window."))
    H2("Router on Other Detectors", "transfer_res")
    add(CR.RESULTS_TRANSFER)
    B.append(("tab", "transfer", transfer_table(D)))
    H2("Fairness Checks and Simpler Controllers", "checks_res")
    add(CR.RESULTS_CHECKS)
    B.append(("tab", "checks", checks_table(D)))
    H2("Ablation, Rule Base and Recovery", "ablation_res")
    add(CR.RESULTS_ABLATION[:1])
    B.append(("tab", "ablation", ablation_table(D)))
    add(CR.RESULTS_ABLATION[1:])
    H2("Gate Under Rule Poisoning", "poison_ref")
    add(CR.RESULTS_POISON)
    B.append(("tab", "poison", poison_table(D)))
    H2("Second Dataset: IEEE-CIS", "ieee_res")
    add(CR.RESULTS_IEEE)
    B.append(("tab", "ieee", ieee_table(D)))
    H2("Robustness Across Training Seeds", "seeds_res")
    add(CR.RESULTS_SEEDS)
    add(CR.RESULTS_LATENCY)
    H1("Discussion", "discussion")
    add(CR.DISCUSSION)
    H1("Conclusion", "conclusion")
    add(CR.CONCLUSION)
    return B


# --------------------------------------------------------------------------------------------- #
# resolution                                                                                     #
# --------------------------------------------------------------------------------------------- #
def texts_of(b):
    k = b[0]
    if k in ("p", "num", "prop", "eq"):
        return [b[1]]
    if k == "tab":
        t = b[2]
        return [t["caption"]] + [c for r in t["rows"] for c in r] + [t.get("note") or ""]
    if k == "alg":
        return [b[2]["title"]] + b[2]["lines"]
    if k == "fig":
        return [b[4]]
    return []


def resolve(B, N):
    # labels
    fig, tab, alg, eq, sec = {}, {}, {}, {}, {}
    h1 = h2 = 0
    for b in B:
        if b[0] == "h1":
            h1 += 1
            h2 = 0
            if b[2]:
                sec[b[2]] = f"Section {ROMAN[h1 - 1]}"
        elif b[0] == "h2":
            h2 += 1
            if b[2]:
                sec[b[2]] = f"Section {ROMAN[h1 - 1]}-{chr(64 + h2)}"
        elif b[0] == "fig":
            fig[b[1]] = len(fig) + 1
        elif b[0] == "tab":
            tab[b[1]] = len(tab) + 1
        elif b[0] == "alg":
            alg[b[1]] = len(alg) + 1
        elif b[0] == "eq":
            eq[b[2]] = len(eq) + 1
    # citations by first appearance
    order = []
    for b in B:
        for t in texts_of(b):
            for grp in re.findall(r"\{c:([^}]+)\}", t):
                for k in grp.split(","):
                    k = k.strip()
                    assert k in REFS, f"unknown reference {k}"
                    if k not in order:
                        order.append(k)
    cnum = {k: i + 1 for i, k in enumerate(order)}
    unused = set(REFS) - set(order)
    assert not unused, f"references never cited: {unused}"
    used_numbers = set()
    first_ref = {}  # label -> index of first block that references it (order check)

    def cite(m):
        ns = sorted(cnum[k.strip()] for k in m.group(1).split(","))
        parts, i = [], 0
        while i < len(ns):
            j = i
            while j + 1 < len(ns) and ns[j + 1] == ns[j] + 1:
                j += 1
            parts.append(f"[{ns[i]}]" if j == i else (f"[{ns[i]}], [{ns[j]}]" if j == i + 1 else f"[{ns[i]}]–[{ns[j]}]"))
            i = j + 1
        return ", ".join(parts)

    def sub(t, idx):
        t = re.sub(r"\{c:([^}]+)\}", cite, t)
        for kind, table, fmt in (("fig", fig, "Fig. {}"), ("tab", tab, "Table {}"), ("alg", alg, "Algorithm {}"),
                                 ("eq", eq, "{}")):
            def rep(m, table=table, fmt=fmt, kind=kind):
                lab = m.group(1)
                assert lab in table, f"unknown {kind} label {lab}"
                first_ref.setdefault((kind, lab), idx)
                v = table[lab]
                return fmt.format(ROMAN[v - 1] if kind == "tab" else v)
            t = re.sub(r"\{" + kind + r":([^}]+)\}", rep, t)
        t = re.sub(r"\{sec:([^}]+)\}", lambda m: sec[m.group(1)], t)

        def num(m):
            k = m.group(1)
            assert k in N, f"unknown number {k}"
            used_numbers.add(k)
            return N[k][0]
        t = re.sub(r"\{n:([^}]+)\}", num, t)
        assert "{" not in t or "{†}" in t or "^{" in t or "_{" in t, t
        return t

    out = []
    for idx, b in enumerate(B):
        k = b[0]
        if k in ("p", "num", "prop"):
            out.append((k, sub(b[1], idx)))
        elif k == "eq":
            out.append(("eq", sub(b[1], idx), eq[b[2]]))
        elif k in ("h1", "h2"):
            out.append(b)
        elif k == "fig":
            out.append(("fig", b[2], b[3], sub(b[4], idx), ("fig", b[1]), idx))
        elif k == "tab":
            t = dict(b[2])
            t["caption"] = sub(t["caption"], idx)
            t["rows"] = [[sub(c, idx) for c in r] for r in t["rows"]]
            t["header"] = [sub(c, idx) for c in t["header"]]
            if t.get("note"):
                t["note"] = sub(t["note"], idx)
            out.append(("tab", t, ("tab", b[1]), idx))
        elif k == "alg":
            a = b[2]
            out.append(("alg", sub(a["title"], idx), [sub(x, idx) for x in a["lines"]], ("alg", b[1]), idx))
    # every float is cited, and cited no later than it appears
    for o in out:
        if o[0] in ("fig", "tab", "alg"):
            key, pos = o[-2], o[-1]
            assert key in first_ref, f"{key} never referenced in the text"
            assert first_ref[key] <= pos, f"{key} referenced only after it appears"
    refs = [REFS[k] for k in order]
    return out, refs, used_numbers


def build():
    N, D = load()
    B = blocks(D)
    out, refs, used = resolve(B, N)
    abstract = re.sub(r"\{n:([^}]+)\}", lambda m: (used.add(m.group(1)), N[m.group(1)][0])[1], CR.ABSTRACT)
    assert "[" not in abstract, "citation in abstract"
    pb = PaperBuilder(TEMPLATE)
    pb.set_front(CM.TITLE, CM.AUTHORS)
    pb.clear_body()
    pb.abstract(abstract)
    pb.keywords(CM.KEYWORDS)
    nnum = 0
    for o in out:
        k = o[0]
        if k == "h1":
            pb.heading(1, o[1])
        elif k == "h2":
            pb.heading(2, o[1])
        elif k == "p":
            pb.para(o[1])
        elif k == "prop":
            pb.para(o[1])
        elif k == "num":
            nnum += 1
            p = pb.para(f"{nnum}) " + o[1])
            p.paragraph_format.left_indent = Pt(12)
            p.paragraph_format.first_line_indent = Pt(-12)
        elif k == "eq":
            pb.equation(o[1], o[2])
        elif k == "fig":
            pb.figure(o[1], o[2], o[3])
        elif k == "tab":
            t = o[1]
            tb = pb.table(t["caption"], t["header"], t["rows"], t["widths"], note=t.get("note"),
                          size=t.get("size", 7.0), bold_cells=t.get("bold", ()))
            if t.get("left"):
                for row in tb.rows:
                    for c in row.cells:
                        c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.LEFT
        elif k == "alg":
            pb.algorithm(o[1], o[2])
    pb.para("References", style="Heading 5")
    pb.references(refs)
    pb.save(OUT)
    write_trace(N, used)
    print("wrote", OUT, f"({len(refs)} references, {len(used)} numbers)")


def write_trace(N, used):
    lines = ["# Claims trace: every number in the paper and its source", "",
             "Generated by `paper/build/build_paper.py` from `paper/build/paper_numbers.py`. Each value is "
             "read from the file and field shown; `paper_numbers.check_claims` stops the build if a "
             "direction stated in the text (for example \"highest PR-AUC\") no longer holds.", "",
             "Settings in Table II (hyperparameters) are copied from `configs/hyperparams.json`, "
             "`configs/project_config.json` and `fast_hyperparams()` in `experiments/run_drift_eval.py`. "
             "Tables III–IX are generated from the same files as the keys below.", "",
             "| Key | Value in paper | Source file: field |", "|:---|:---|:---|"]
    for k in sorted(used):
        v, s = N[k]
        lines.append(f"| `{k}` | {v.replace('|', '/')} | {s} |")
    lines += ["", "## Values written directly in the text", "",
              "| Value in paper | Source |", "|:---|:---|"]
    for v, s in FIXED:
        lines.append(f"| {v} | {s} |")
    (PAPER / "CLAIMS_TRACE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


FIXED = [
    ("PaySim log: 6.36 million transactions, 743 hourly steps", "configs/project_config.json: datasets.paysim.expected_rows = 6,362,620; reports/paper_tables.md Table 1; Lopez-Rojas et al. [PaySim]"),
    ("Split steps 1–520 / 521–575 / 576–631 / 632–743", "reports/paper_runs/v3_full_gpu/paysim_full/drift_evaluation_manifest.json: splits.*.start_step/end_step"),
    ("50 chronological windows; one-window label delay", "reports/paper_runs/v3_full_gpu/paysim_full/drift_evaluation_manifest.json: n_windows, label_delay_windows"),
    ("32 causal features; post-event balance columns and isFlaggedFraud dropped", "reports/paper_runs/v3_full_gpu/paysim_full/drift_evaluation_manifest.json: splits.n_features; configs/project_config.json: datasets.paysim.leakage_columns, rule_artifact_columns"),
    ("Velocity windows 1, 5, 20 steps", "configs/project_config.json: velocity_windows"),
    ("2,000 bootstrap resamples (window blocks)", "experiments/compare_with_prior_work.py: N_BOOT = 2000"),
    ("400-value price grid; caps 1, 2, 3, 5 %", "experiments/compare_with_prior_work.py: cost_curve grid, BUDGETS = (0.01, 0.02, 0.03, 0.05)"),
    ("Tie-break ε = 10^-6", "configs/hyperparams.json: xgboost.calibration.tie_break_eps"),
    ("Gate p0 = 0.5, p1 = 0.8, q0 = 0.2, q1 = 0.5, α = 0.05, ≤ 2 admissions", "configs/hyperparams.json: martingale_eprocess"),
    ("Router ρ = 0.03, γb = 0.001, γc = 0.02, ηmax = 20, θmax = 4", "configs/hyperparams.json: conformal_crc.budgeted_bayes"),
    ("Fast profile: 120 trees, depth 4, early stop 30; GraphSAGE 32/16, fan-outs (5, 3), 2 epochs; memory 16; filter hidden 0; DAE 5 epochs", "experiments/run_drift_eval.py: fast_hyperparams(); reports/paper_runs/v3_full_gpu/paysim_full/drift_evaluation_manifest.json: profile = fast"),
    ("DAE 64–32–16, noise 0.1; XGBoost learning rate 0.05", "configs/hyperparams.json: autoencoder, xgboost"),
    ("Opinion screen: belief ≥ 0.55, uncertainty ≤ 0.35, prior weight 2", "configs/hyperparams.json: subjective_logic"),
    ("TD-TPF: 24 h window, decay 0.10 per h, ≤ 6 hops", "configs/hyperparams.json: tdtpf"),
    ("Label delay 1–14 days", "configs/project_config.json: verification.label_delay_days_min/max"),
    ("Seed 42", "reports/paper_runs/v3_full_gpu/paysim_full/drift_evaluation_manifest.json: seed"),
    ("Further seeds: MG-ECFM 1–4; baselines 1–2 (not BP3 on PaySim); PaySim uses the full log", "paper/experiments/runs.py: MG_SEEDS, BP_SEEDS; reports/paper_runs/v3_full_gpu/paysim_parts/*/drift_evaluation_manifest.json; reports/paper_runs/v2/seeds/*/drift_evaluation_manifest.json"),
    ("Step-size check: replay at ρ = 3 % with γb selected and fixed at each grid value", "paper/experiments/step_size_check.py"),
    ("Hardware: laptop CPU (Ryzen 5 5600H); PaySim baselines on GTX 1650 GPU", "paper/experiments/run_full_paysim.sh: MG_DEVICE=cpu, MG_ECFM_DEVICE=auto"),
    ("Router replay: window 1 burn-in, one-window label delay, windows 2–50 evaluated", "paper/experiments/router_replay.py: replay(), DELAY = 1"),
    ("Rolling controllers: pool of at least 500 recent scores; isotonic re-calibration on windows 1–5, evaluation on windows 7–50; 2,000 bootstrap resamples", "paper/experiments/reviewer_checks.py: POOL_MIN, CAL_WINDOWS, N_BOOT"),
    ("Leakage illustration: XGBoost 120 trees, depth 4, lr 0.05; random 80/20 or time split at step 632", "paper/experiments/leakage_demo.py"),
    ("Budget sweep ρ = 1 % and 5 %", "reports/paper_runs/v3_full_gpu/budget_sweep/*/ and reports/paper_runs/v2/budget_sweep/*/drift_evaluation_manifest.json; paper/experiments/budget_sweep_summary.py"),
    ("Poisoning rates 5–25 %; harmful types poisoned, Sybil, stale, conflicting", "reports/adversarial_robustness_results.csv: poison_rate, far_* columns"),
]


if __name__ == "__main__":
    build()
