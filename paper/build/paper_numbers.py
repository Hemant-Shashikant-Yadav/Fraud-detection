"""Every number in the paper, read from a result file, with its source.

    from paper_numbers import load;  N, D = load()   ->  {key: (formatted_value, source)}

Current data: PaySim on the full log (all 6,362,620 rows), run 2026-12-10/11 by
paper/experiments/run_full_paysim.sh into reports/paper_runs/v3_full_gpu/; IEEE-CIS from the
2026-12-06/07 runs in reports/paper_runs/v2/. Summaries by the scripts in paper/experiments/
(paths in paper/experiments/runs.py).
The poisoning stress test is model-independent and still comes from reports/. check_claims() stops
the build if a direction stated in the text no longer holds.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
import sys

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "reports"
P = R / "paper_runs"
X = ROOT / "paper" / "experiments"
sys.path.insert(0, str(X))
# Which run set the paper reports (see paper/experiments/runs.py): v3 = earlier step-size
# rule (the 2026-12-11 draft), v4 = Proposition-1 step-size rule (run_router_v4.sh).
RUNSET = os.environ.setdefault("PAPER_RUNS", "v4").strip().lower()
V3 = P / "v3_full_gpu"
HOME = V3 if RUNSET == "v3" else P / "v4_router"
IEHOME = P / "v2" if RUNSET == "v3" else HOME
SUM = HOME / "summaries"
SRC = {
    "cmp": HOME / "paysim_full" / "paper_analysis.json",
    "drift": HOME / "paysim_full" / "drift_evaluation_results.csv",
    "man": HOME / "paysim_full" / "drift_evaluation_manifest.json",
    "rec": HOME / "paysim_full" / "recovery_diagnosis.json",
    "abl": HOME / "paysim_ablation" / "ablation_study_results.csv",
    "ie": IEHOME / "ieee_cis_full" / "paper_analysis.json",
    "ieman": IEHOME / "ieee_cis_full" / "drift_evaluation_manifest.json",
    "lat": X / "latency_profile_v2.json",
    "seeds": SUM / "seed_summary.json",
    "bseeds": SUM / "baseline_seed_summary_ieee_cis.json",
    "bseeds_ps": SUM / "baseline_seed_summary_paysim.json",
    "replay": SUM / "router_replay.json",
    "sweep": SUM / "budget_sweep_summary.json",
    "leak": P / "v2" / "leakage_demo.json",
    "rc": SUM / "reviewer_checks.json",
    "step": SUM / "step_size_check.json",
    "seeds_old": V3 / "summaries" / "seed_summary.json",
    "step_old": V3 / "summaries" / "step_size_check.json",
    "adv": R / "adversarial_robustness_results.csv",
    "hp": ROOT / "configs" / "hyperparams.json",
    "pc": ROOT / "configs" / "project_config.json",
    "refs": ROOT / "paper" / "REFERENCES_VERIFIED.md",
}
BPS = ["bp1", "bp2", "bp3", "bp4"]
NAME = {"mg_ecfm": "MG-ECFM", "bp1": "BP1", "bp2": "BP2", "bp3": "BP3", "bp4": "BP4"}
CAPS = ["0.01", "0.02", "0.03", "0.05"]


def rel(p: Path) -> str:
    return str(p.relative_to(ROOT)).replace("\\", "/")


def holm(p: dict) -> dict:
    keys = sorted(p, key=p.get)
    m, out, run = len(keys), {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * p[k]))
        out[k] = run
    return out


def fp(p: float) -> str:
    """p-value as text."""
    if p < 0.001:
        return "< 0.001"
    return f"{p:.3f}"


def mny(x: float, d: int = 2) -> str:
    return f"{x / 1e6:.{d}f}"


def sgn(x: float) -> str:
    """Signed percentage with a typographic minus."""
    return f"{x:+.1f}".replace("-", "−")


def fg(x: float) -> str:
    """Step size: four decimals below 0.01, else shortest form."""
    return f"{x:.4f}" if x < 0.01 else f"{x:g}"


def join(items):
    items = list(items)
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]


def load():
    cmp_ = json.loads(SRC["cmp"].read_text())
    man = json.loads(SRC["man"].read_text())
    drift = pd.read_csv(SRC["drift"])
    abl = pd.read_csv(SRC["abl"]).set_index("arm")
    adv = pd.read_csv(SRC["adv"])
    hp = json.loads(SRC["hp"].read_text())
    pc = json.loads(SRC["pc"].read_text())
    M = cmp_["models"]
    N: dict[str, tuple[str, str]] = {}
    D: dict = {}  # raw values for tables/claims

    def put(k, v, src):
        if isinstance(v, str) and "–" in v and v.count("–") == 1:
            lo, hi = v.split("–")
            if lo == hi:            # a range whose ends coincide is one value
                v = lo
        N[k] = (v, src)

    c, a, d_, ad = rel(SRC["cmp"]), rel(SRC["abl"]), rel(SRC["drift"]), rel(SRC["adv"])
    mn, hps, pcs = rel(SRC["man"]), rel(SRC["hp"]), rel(SRC["pc"])

    # ---------------- data ----------------
    sp = man["splits"]
    put("ps_n_rows", f"{sum(sp[k]['transactions'] for k in ('train', 'calibration', 'operating', 'test')):,}",
        f"{mn}: sum of splits.*.transactions (full log, no sampling)")
    put("ps_n_train", f"{sp['train']['transactions']:,}", f"{mn}: splits.train.transactions")
    put("ps_n_test", f"{sp['test']['transactions']:,}", f"{mn}: splits.test.transactions")
    put("ps_n_fraud", f"{sp['test']['frauds']:,}", f"{mn}: splits.test.frauds")
    put("ps_fraud_rate", f"{100 * sp['test']['frauds'] / sp['test']['transactions']:.2f}", f"{mn}: test frauds / transactions")
    put("ps_op_fraud_rate", f"{100 * sp['operating']['frauds'] / sp['operating']['transactions']:.2f}",
        f"{mn}: operating frauds / transactions")
    for k in ("train", "calibration", "operating", "test"):
        D[f"split_{k}"] = sp[k]
    mg_w = drift[drift.model == "mg_ecfm"].sort_values("window")
    put("ps_small_windows", str(int((mg_w.n_transactions <= 4).sum())), f"{d_}: windows with n_transactions <= 4")
    put("ps_win_min", str(int(mg_w.n_transactions.min())), f"{d_}: min n_transactions")
    put("ps_win_max", f"{int(mg_w.n_transactions.max()):,}", f"{d_}: max n_transactions")

    # ---------------- detection ----------------
    for m in ["mg_ecfm"] + BPS:
        for k in ("pr_auc", "roc_auc", "precision", "recall", "f1", "recall_at_fpr_1pct"):
            put(f"ps_{m}_{k}" if m != "mg_ecfm" else f"ps_mg_{k}", f"{M[m][k]:.3f}", f"{c}: models.{m}.{k}")
        put(f"ps_{m}_brier" if m != "mg_ecfm" else "ps_mg_brier", f"{M[m]['brier']:.4f}", f"{c}: models.{m}.brier (pooled)")
    put("ps_bp4_fewer_tp", str(M["mg_ecfm"]["tp"] - M["bp4"]["tp"]), f"{c}: models.mg_ecfm.tp - models.bp4.tp")
    put("ps_mg_tp", str(M["mg_ecfm"]["tp"]), f"{c}: models.mg_ecfm.tp")
    put("ps_mg_fp", str(M["mg_ecfm"]["fp"]), f"{c}: models.mg_ecfm.fp")
    for b in BPS:
        bo = M[b]["boot_pr_auc_vs_ours"]
        put(f"ps_boot_{b}", f"{bo['diff']:+.3f} [{bo['ci95'][0]:+.3f}, {bo['ci95'][1]:+.3f}]",
            f"{c}: models.{b}.boot_pr_auc_vs_ours")
        D[f"boot_{b}"] = bo
    # Wilcoxon (one-sided, per window), Holm over the four baselines
    W = cmp_["wilcoxon_one_sided"]
    for met in ("pr_auc", "f1"):
        hh = holm({b: W[met][b]["p_raw"] for b in BPS})
        for b in BPS:
            D[f"wil_{met}_{b}"] = dict(W[met][b], p_holm4=hh[b])
    sig_pr = [NAME[b] for b in BPS if D[f"wil_pr_auc_{b}"]["p_holm4"] < 0.05]
    nonsig_pr = [NAME[b] for b in BPS if D[f"wil_pr_auc_{b}"]["p_holm4"] >= 0.05]
    put("ps_wil_pr_sig_list", join(sig_pr), f"{c}: wilcoxon_one_sided.pr_auc.*.p_raw, Holm over BP1-BP4")
    put("ps_wil_pr_nonsig_list", join(nonsig_pr), f"{c}: wilcoxon_one_sided.pr_auc.*.p_raw, Holm over BP1-BP4")
    put("ps_wil_pr_nonsig_prange",
        f"{min(D[f'wil_pr_auc_{b}']['p_holm4'] for b in BPS if NAME[b] in nonsig_pr):.3f}–"
        f"{max(D[f'wil_pr_auc_{b}']['p_holm4'] for b in BPS if NAME[b] in nonsig_pr):.3f}",
        f"{c}: wilcoxon_one_sided.pr_auc, Holm over BP1-BP4")
    w4 = W["pr_auc"]["bp4"]
    put("ps_wil_pr_bp4_wl", f"{w4['windows_won']} and {w4['windows_lost']}",
        f"{c}: wilcoxon_one_sided.pr_auc.bp4.windows_won / windows_lost")
    sig_f1 = [NAME[b] for b in BPS if D[f"wil_f1_{b}"]["p_holm4"] < 0.05]
    nonsig_f1 = [NAME[b] for b in BPS if D[f"wil_f1_{b}"]["p_holm4"] >= 0.05]
    put("ps_wil_f1_sig_list", join(sig_f1), f"{c}: wilcoxon_one_sided.f1, Holm over BP1-BP4")
    put("ps_wil_f1_nonsig_list", join(nonsig_f1), f"{c}: wilcoxon_one_sided.f1, Holm over BP1-BP4")
    # McNemar (exact binomial on discordant pairs), Holm over the four baselines
    mc_raw = {}
    for b in BPS:
        t = M[b]["mcnemar_vs_ours"]
        bb, cc = t["ref_right_other_wrong"], t["ref_wrong_other_right"]
        mc_raw[b] = binomtest(bb, bb + cc, 0.5).pvalue
        D[f"mcn_{b}"] = {"b": bb, "c": cc}
    mh = holm(mc_raw)
    for b in BPS:
        D[f"mcn_{b}"].update(p=mc_raw[b], p_holm=mh[b])
    mc_sig = [b for b in BPS if mh[b] < 0.05]
    mc_non = [b for b in BPS if mh[b] >= 0.05]
    put("ps_mcn_sentence",
        f"that MG-ECFM makes significantly fewer errors than {join(NAME[b] for b in mc_sig)} "
        f"(Holm *p* {('< 0.001' if max(mh[b] for b in mc_sig) < 0.001 else '≤ ' + fp(max(mh[b] for b in mc_sig)))}) but not than {join(NAME[b] for b in mc_non)} "
        f"(Holm *p* = {', '.join(f'{mh[b]:.2f}' for b in mc_non)})",
        f"{c}: models.*.mcnemar_vs_ours discordant counts -> exact binomial test, Holm over BP1-BP4")
    put("ps_mcn_bp4_p", f"{mh['bp4']:.2f}", f"{c}: models.bp4.mcnemar_vs_ours (exact binomial, Holm)")

    # ---------------- cost at equal friction ----------------
    CB = cmp_["cost_curve_bootstrap"]
    for cap in CAPS:
        for m in ["mg_ecfm"] + BPS:
            D[f"cc_{cap}_{m}"] = M[m]["cost_curve"][cap]
        for b in BPS:
            D[f"ccb_{cap}_{b}"] = CB[cap][b]
    put("ps_cc1_mg", mny(M["mg_ecfm"]["cost_curve"]["0.01"]["net_loss"]), f"{c}: models.mg_ecfm.cost_curve.0.01.net_loss")
    others1 = {b: M[b]["cost_curve"]["0.01"]["net_loss"] for b in BPS}
    put("ps_cc1_best_other", mny(min(others1.values())), f"{c}: min over BP1-BP4 cost_curve.0.01.net_loss")
    put("ps_cc1_best_other_name", NAME[min(others1, key=others1.get)], f"{c}: argmin over BP1-BP4 at 1 %")
    put("ps_cc1_range", f"{mny(min(others1.values()))}–{mny(max(others1.values()))}", f"{c}: BP1-BP4 cost_curve.0.01.net_loss")
    put("ps_cc1_mg_stopped", f"{M['mg_ecfm']['cost_curve']['0.01']['fraud_value_stopped_pct']:.1f}",
        f"{c}: models.mg_ecfm.cost_curve.0.01.fraud_value_stopped_pct")
    put("ps_cc1_mg_legit", f"{M['mg_ecfm']['cost_curve']['0.01']['legit_intervention_pct']:.2f}",
        f"{c}: models.mg_ecfm.cost_curve.0.01.legit_intervention_pct")
    leg1 = [M[b]["cost_curve"]["0.01"]["legit_intervention_pct"] for b in BPS]
    put("ps_cc1_bp_legit_range", f"{min(leg1):.2f}–{max(leg1):.2f}", f"{c}: BP1-BP4 cost_curve.0.01.legit_intervention_pct")
    pct = [100 * CB["0.01"][b]["saving"] / M[b]["cost_curve"]["0.01"]["net_loss"] for b in BPS]
    put("ps_cc1_saving_pct_range", f"{min(pct):.0f}–{max(pct):.0f}", f"{c}: cost_curve_bootstrap.0.01.*.saving / baseline loss")
    # caps at which the saving is significant (two-sided 95 % interval above zero), per baseline
    D["cc_sig"] = {cap: [b for b in BPS if CB[cap][b]["ci95"][0] > 0] for cap in CAPS}
    sig_caps = [cap for cap in CAPS if D["cc_sig"][cap]]
    put("ps_cc_sig_caps", join(f"{float(cap) * 100:.0f} %" for cap in sig_caps),
        f"{c}: cost_curve_bootstrap.*.ci95 lower bound > 0 for some baseline")
    put("ps_cc_sig_against", join(NAME[b] for b in BPS if all(b in D["cc_sig"][cap] for cap in sig_caps)),
        f"{c}: baselines with ci95 lower bound > 0 at every cap in ps_cc_sig_caps")
    put("ps_cc_nonsig_caps", join(f"{float(cap) * 100:.0f} %" for cap in CAPS if not D["cc_sig"][cap]),
        f"{c}: cost_curve_bootstrap.*.ci95 lower bound <= 0 for all baselines")
    put("ps_cc_bp4_pct_range",
        f"{sgn(min(CB[cap]['bp4']['saving_pct_of_other'] for cap in CAPS))} to "
        f"{sgn(max(CB[cap]['bp4']['saving_pct_of_other'] for cap in CAPS))}",
        f"{c}: cost_curve_bootstrap.*.bp4.saving_pct_of_other")
    lowest = {cap: min(["mg_ecfm"] + BPS, key=lambda m: M[m]["cost_curve"][cap]["net_loss"]) for cap in CAPS}
    D["cc_lowest"] = lowest
    put("ps_cc_mg_low_caps", join(f"{float(cap) * 100:.0f} %" for cap in CAPS if lowest[cap] == "mg_ecfm"),
        f"{c}: argmin over models of cost_curve.*.net_loss")
    put("ps_cc_bp4_low_caps", join(f"{float(cap) * 100:.0f} %" for cap in CAPS if lowest[cap] == "bp4"),
        f"{c}: argmin over models of cost_curve.*.net_loss")
    put("ps_cc1_bp4_pct", f"{CB['0.01']['bp4']['saving_pct_of_other']:.1f}", f"{c}: cost_curve_bootstrap.0.01.bp4.saving_pct_of_other")
    put("ps_cc1_bp4_p", fp(CB["0.01"]["bp4"]["p_one_sided"]), f"{c}: cost_curve_bootstrap.0.01.bp4.p_one_sided")
    s123 = [CB[cap][b]["saving_pct_of_other"] for cap in CAPS for b in BPS[:3]]
    put("ps_cc_bp123_pct_range", f"{min(s123):.0f}–{max(s123):.0f}", f"{c}: cost_curve_bootstrap.*.bp1-bp3.saving_pct_of_other")

    # ---------------- own router ----------------
    b4 = abl.loc["B4_full_mg_ecfm"]
    put("ps_router_loss", mny(b4.net_monetary_loss), f"{a}: B4_full_mg_ecfm.net_monetary_loss")
    put("ps_router_int", f"{100 * b4.intervention_rate:.1f}", f"{a}: B4_full_mg_ecfm.intervention_rate")
    put("ps_router_hb", f"{b4.prevented_loss_ratio_pct:.1f}", f"{a}: B4_full_mg_ecfm.prevented_loss_ratio_pct (recovered = 0)")
    legit = mg_w.dropna(subset=["legit_intervention_rate"])
    nl = legit.n_transactions - legit.n_fraud
    put("ps_router_legit", f"{100 * (legit.legit_intervention_rate * nl).sum() / nl.sum():.1f}",
        f"{d_}: mg_ecfm legit_intervention_rate weighted by genuine count per window")
    own = {b: M[b]["binary_net_loss"] for b in BPS}
    put("ps_bp_own_range", f"{mny(min(own.values()), 1)}–{mny(max(own.values()), 1)}", f"{c}: models.bp*.binary_net_loss")
    bw = drift[drift.model.isin(BPS)]
    ir = {b: 100 * (g.intervention_rate * g.n_transactions).sum() / g.n_transactions.sum() for b, g in bw.groupby("model")}
    put("ps_bp_own_int_range", f"{min(ir.values()):.1f}–{max(ir.values()):.1f}", f"{d_}: bp* intervention_rate weighted by n_transactions")
    rho = hp["conformal_crc"]["budgeted_bayes"]["intervention_budget"]
    sel = json.loads(SRC["man"].read_text())["fit_reports"]["mg_ecfm"]["router_selection"]
    gb = sel["selected_gamma_b"]
    emax = hp["conformal_crc"]["budgeted_bayes"]["eta_max"]
    nu1 = float(sel["nu_test_start"])
    eta1 = math.log1p(nu1)
    T = sp["test"]["transactions"]
    put("rho_pct", f"{100 * rho:g}", f"{hps}: conformal_crc.budgeted_bayes.intervention_budget")
    put("gamma_b", fg(gb), f"{mn}: fit_reports.mg_ecfm.router_selection.selected_gamma_b")
    put("gamma_grid", ", ".join(f"{g:g}" for g in hp["conformal_crc"]["budgeted_bayes"]["gamma_budget_grid"]),
        f"{hps}: conformal_crc.budgeted_bayes.gamma_budget_grid")
    put("eta1", f"{eta1:.1f}", f"{mn}: log(1 + router_selection.nu_test_start)")
    put("budget_slack", f"{(emax - eta1) / (gb * T):.2f}", f"(eta_max - eta_1)/(gamma_b T): {hps} + {d_} + {mn}")
    put("budget_bound_pct", f"{100 * (rho + (emax - eta1) / (gb * T)):.0f}", f"100 (rho + slack): {hps} + {mn}")
    D["nu_max"] = float(mg_w.budget_price_nu.max())
    D["eta_never_clipped"] = math.log1p(D["nu_max"]) < emax
    put("nu_first", f"{nu1:,.0f}", f"{mn}: router_selection.nu_test_start")
    for tag, src_key in (("ps", "cmp"), ("ie", "ie")):
        H = json.loads(SRC[src_key].read_text())["router_hindsight"]
        hs = rel(SRC[src_key])
        mny_ = mny if tag == "ps" else (lambda x: f"{x / 1e3:.0f}")   # PaySim: million; IEEE-CIS: thousand USD
        put(f"{tag}_rt_int", f"{100 * H['router_intervention_rate']:.2f}", f"{hs}: router_hindsight.router_intervention_rate")
        put(f"{tag}_rt_loss", mny_(H["router_net_loss"]), f"{hs}: router_hindsight.router_net_loss")
        put(f"{tag}_rt_fix_loss", mny_(H["best_fixed_at_router_rate"]["net_loss"]),
            f"{hs}: router_hindsight.best_fixed_at_router_rate.net_loss")
        put(f"{tag}_rt_fix_int", f"{100 * H['best_fixed_at_router_rate']['intervention_rate']:.2f}",
            f"{hs}: router_hindsight.best_fixed_at_router_rate.intervention_rate")
        put(f"{tag}_rt_gain_pct", f"{-H['regret_vs_best_fixed_at_router_rate_pct']:.1f}",
            f"{hs}: -router_hindsight.regret_vs_best_fixed_at_router_rate_pct")
        put(f"{tag}_rt_rho_loss", mny_(H["best_fixed_at_rho"]["net_loss"]), f"{hs}: router_hindsight.best_fixed_at_rho.net_loss")
        D[f"{tag}_hindsight"] = H
    ies = json.loads(SRC["ieman"].read_text())["fit_reports"]["mg_ecfm"]["router_selection"]
    put("ie_gamma_b", fg(ies['selected_gamma_b']), f"{rel(SRC['ieman'])}: router_selection.selected_gamma_b")
    put("nu_last", f"{float(mg_w.budget_price_nu.iloc[-1]):,.0f}", f"{d_}: budget_price_nu, window 50")
    put("theta_last", f"{float(mg_w.calibration_shift_theta.iloc[-1]):.2f}", f"{d_}: calibration_shift_theta, window 50")
    st = abl.loc["B3_static_crc"]
    put("ab_b3s_loss", mny(st.net_monetary_loss), f"{a}: B3_static_crc.net_monetary_loss")
    put("ab_b3s_int", f"{100 * st.intervention_rate:.1f}", f"{a}: B3_static_crc.intervention_rate")

    # ---------------- ablation ----------------
    b1, b2 = abl.loc["B1_xgboost_only"], abl.loc["B2_graph_gate_off"]
    put("ab_b1_pr_auc", f"{b1.pr_auc:.3f}", f"{a}: B1_xgboost_only.pr_auc")
    put("ab_b4_pr_auc", f"{b4.pr_auc:.3f}", f"{a}: B4_full_mg_ecfm.pr_auc")
    put("ab_b1_loss", mny(b1.net_monetary_loss), f"{a}: B1_xgboost_only.net_monetary_loss")
    put("ab_b1_int", f"{100 * b1.intervention_rate:.1f}", f"{a}: B1_xgboost_only.intervention_rate")
    put("ab_b4_loss", mny(b4.net_monetary_loss), f"{a}: B4_full_mg_ecfm.net_monetary_loss")
    put("ab_b4_int", f"{100 * b4.intervention_rate:.1f}", f"{a}: B4_full_mg_ecfm.intervention_rate")
    put("ab_b2_rules", f"{int(b2.kb_rules_ever_admitted)}", f"{a}: B2_graph_gate_off.kb_rules_ever_admitted")
    put("ab_b2_int", f"{100 * b2.intervention_rate:.2f}", f"{a}: B2_graph_gate_off.intervention_rate")
    put("ab_b2_loss", mny(b2.net_monetary_loss), f"{a}: B2_graph_gate_off.net_monetary_loss")
    put("ab_b2_prec", f"{b2.kb_active_mean_precision:.2f}", f"{a}: B2_graph_gate_off.kb_active_mean_precision")
    put("ab_b4_admitted", f"{int(b4.kb_rules_ever_admitted)}", f"{a}: B4_full_mg_ecfm.kb_rules_ever_admitted")
    put("p0", f"{hp['martingale_eprocess']['admission']['p0']:g}", f"{hps}: martingale_eprocess.admission.p0")
    D["abl"] = abl
    # recovery
    rec = json.loads(SRC["rec"].read_text())
    rs_, ra, ri = rel(SRC["rec"]), rec["as_run"], rec["immediate_1h"]
    put("rec_eligible", str(rec["n_eligible"]), f"{rs_}: n_eligible")
    put("rec_untraceable", str(ra["n_untraceable"]), f"{rs_}: as_run.n_untraceable (all CASH_OUT)")
    put("rec_traceable", str(ra["n_traceable"]), f"{rs_}: as_run.n_traceable (all TRANSFER)")
    put("rec_delay_med", f"{ra['traceable_delay_h_median']:.0f}", f"{rs_}: as_run.traceable_delay_h_median")
    put("rec_1h_cases", str(ri["n_recovered_cases"]), f"{rs_}: immediate_1h.n_recovered_cases")
    put("rec_1h_value", mny(ri["recovered_value"]), f"{rs_}: immediate_1h.recovered_value")
    put("rec_1h_pct", f"{100 * ri['recovered_value'] / cmp_['fraud_value']:.1f}",
        f"{rs_}: immediate_1h.recovered_value / {c}: fraud_value")
    D["rec"] = rec

    # ---------------- poisoning ----------------
    g = adv[adv.policy == "mg_ecfm_gate"]
    put("adv_far_max", f"{100 * g.false_admission_rate.max():.1f}", f"{ad}: mg_ecfm_gate.false_admission_rate (max)")
    put("adv_good_min", f"{100 * g.genuine_admission_rate.min():.0f}", f"{ad}: mg_ecfm_gate.genuine_admission_rate (min)")
    put("adv_good_max", f"{100 * g.genuine_admission_rate.max():.0f}", f"{ad}: mg_ecfm_gate.genuine_admission_rate (max)")
    slg = adv[adv.policy == "sl_screen_only"]
    put("adv_sl_good_range", f"{100 * slg.genuine_admission_rate.min():.0f}–{100 * slg.genuine_admission_rate.max():.0f}",
        f"{ad}: sl_screen_only.genuine_admission_rate")
    put("adv_ttr_mean_range", f"{g.time_to_rollback_mean.min():.2f}–{g.time_to_rollback_mean.max():.2f}",
        f"{ad}: mg_ecfm_gate.time_to_rollback_mean")
    put("adv_ttr_max", f"{int(g.time_to_rollback_max.max())}", f"{ad}: mg_ecfm_gate.time_to_rollback_max")
    put("adv_ville_exact", f"{g.ville_exact_crossing_prob.iloc[0]:.4f}", f"{ad}: ville_exact_crossing_prob")
    put("adv_ville_mc_range", f"{g.ville_mc_rate.min():.4f}–{g.ville_mc_rate.max():.4f}", f"{ad}: ville_mc_rate")
    put("adv_ville_horizon", f"{int(g.ville_horizon.iloc[0]):,}", f"{ad}: ville_horizon")
    put("adv_cycles", f"{int(g.n_cycles.iloc[0])}", f"{ad}: n_cycles")
    put("adv_firings", f"{int(g.firings_per_cycle.iloc[0])}", f"{ad}: firings_per_cycle")
    put("adv_candidates", f"{int(g.n_candidates.iloc[0])}", f"{ad}: n_candidates")
    put("adv_false_rb_max", f"{100 * g.ville_ingate_rate.max():.1f}", f"{ad}: mg_ecfm_gate.ville_ingate_rate (max)")
    D["adv"] = adv
    put("max_adm", str(hp["martingale_eprocess"]["max_admissions_per_rule"]), f"{hps}: martingale_eprocess.max_admissions_per_rule")

    # ---------------- latency (batch) ----------------
    lat = drift.groupby("model").latency_ms_per_txn.mean()
    L = json.loads(SRC["lat"].read_text())
    ls_ = rel(SRC["lat"])
    for part in ("authorisation_ms", "end_to_end_ms", "featurisation_ms"):
        for q in ("p50", "p95", "p99"):
            put(f"lat_{part.split('_')[0]}_{q}", f"{L[part][q]:.1f}", f"{ls_}: {part}.{q}")
    put("lat_n", f"{L['n_scored']:,}", f"{ls_}: n_scored")
    put("lat_cpu", L["hardware"]["cpu"].replace(" with Radeon Graphics", ""), f"{ls_}: hardware.cpu")
    put("lat_threads", str(L["hardware"]["torch_threads"]), f"{ls_}: hardware.torch_threads")
    put("ps_batch_lat", f"{lat['mg_ecfm']:.2f}", f"{d_}: mean latency_ms_per_txn, mg_ecfm")
    put("ps_bp_batch_lat_range", f"{lat[BPS].min():.2f}–{lat[BPS].max():.2f}", f"{d_}: mean latency_ms_per_txn, BP1-BP4")
    D["lat"] = lat
    fit = {m: man["fit_reports"][m]["fit_seconds"] for m in ["mg_ecfm"] + BPS}
    put("fit_mg_min", f"{fit['mg_ecfm'] / 60:.1f}", f"{mn}: fit_reports.mg_ecfm.fit_seconds")
    put("fit_bp_min_range", f"{min(fit[b] for b in BPS) / 60:.0f}–{max(fit[b] for b in BPS) / 60:.0f}", f"{mn}: fit_reports.bp*.fit_seconds")

    # ---------------- IEEE-CIS ----------------
    ie = json.loads(SRC["ie"].read_text())
    iem = json.loads(SRC["ieman"].read_text())["splits"]
    ic, imn = rel(SRC["ie"]), rel(SRC["ieman"])
    IM = ie["models"]
    put("ie_n_test", f"{iem['test']['transactions']:,}", f"{imn}: splits.test.transactions")
    put("ie_n_fraud", f"{iem['test']['frauds']:,}", f"{imn}: splits.test.frauds")
    put("ie_fraud_rate", f"{100 * iem['test']['frauds'] / iem['test']['transactions']:.1f}", f"{imn}: test frauds / transactions")
    put("ie_n_train", f"{iem['train']['transactions']:,}", f"{imn}: splits.train.transactions")
    put("ie_n_rows", f"{sum(iem[k]['transactions'] for k in ('train', 'calibration', 'operating', 'test')):,}",
        f"{imn}: sum of splits.*.transactions")
    put("ie_n_features", str(iem["n_features"]), f"{imn}: splits.n_features")
    for m in ["mg_ecfm"] + BPS:
        for k in ("pr_auc", "roc_auc", "recall", "f1"):
            put(f"ie_{m}_{k}", f"{IM[m][k]:.3f}", f"{ic}: models.{m}.{k}")
        put(f"ie_{m}_brier", f"{IM[m]['brier']:.3f}", f"{ic}: models.{m}.brier")
    put("ie_bp_pr_range", f"{min(IM[b]['pr_auc'] for b in BPS):.3f}–{max(IM[b]['pr_auc'] for b in BPS):.3f}",
        f"{ic}: models.bp*.pr_auc")
    put("ie_bp_brier_range", f"{min(IM[b]['brier'] for b in BPS):.2f}–{max(IM[b]['brier'] for b in BPS):.2f}",
        f"{ic}: models.bp*.brier")
    best_ie = max(BPS, key=lambda b: IM[b]["pr_auc"])
    put("ie_best_bp", NAME[best_ie], f"{ic}: argmax models.bp*.pr_auc")
    bo = IM[best_ie]["boot_pr_auc_vs_ours"]
    put("ie_boot_best", f"{bo['diff']:+.3f} [{bo['ci95'][0]:+.3f}, {bo['ci95'][1]:+.3f}]", f"{ic}: models.{best_ie}.boot_pr_auc_vs_ours")
    iec = {m: IM[m]["cost_curve"]["0.05"]["net_loss"] for m in ["mg_ecfm"] + BPS}
    put("ie_cc5_mg", f"{iec['mg_ecfm'] / 1e3:.0f}", f"{ic}: models.mg_ecfm.cost_curve.0.05.net_loss (thousand USD)")
    put("ie_cc5_bp_range", f"{min(iec[b] for b in BPS) / 1e3:.0f}–{max(iec[b] for b in BPS) / 1e3:.0f}",
        f"{ic}: models.bp*.cost_curve.0.05.net_loss (thousand USD)")
    D["IM"], D["ie_cc"] = IM, {cap: {m: IM[m]["cost_curve"][cap]["net_loss"] for m in ["mg_ecfm"] + BPS} for cap in CAPS}
    D["ie_cb"] = ie["cost_curve_bootstrap"]
    D["ie_cc_sig_all"] = all(D["ie_cb"][cap][b]["ci95"][0] > 0 for cap in CAPS for b in BPS)
    sp_ie = [D["ie_cb"][cap][b]["saving_pct_of_other"] for cap in CAPS for b in BPS]
    put("ie_cc_saving_pct_range", f"{min(sp_ie):.0f}–{max(sp_ie):.0f}", f"{ic}: cost_curve_bootstrap.*.*.saving_pct_of_other")
    put("ie_approve_all", f"{IM['mg_ecfm']['approve_all_loss'] / 1e3:.0f}", f"{ic}: models.mg_ecfm.approve_all_loss (thousand USD)")
    put("ie_roc_range", f"{min(IM[m]['roc_auc'] for m in IM):.2f}–{max(IM[m]['roc_auc'] for m in IM):.2f}",
        f"{ic}: models.*.roc_auc")
    put("ie_bp123_pr_range", f"{min(IM[b]['pr_auc'] for b in BPS[:3]):.3f}–{max(IM[b]['pr_auc'] for b in BPS[:3]):.3f}",
        f"{ic}: models.bp1-bp3.pr_auc")
    put("ie_cc1_mg", f"{IM['mg_ecfm']['cost_curve']['0.01']['net_loss'] / 1e3:.0f}", f"{ic}: models.mg_ecfm.cost_curve.0.01.net_loss (thousand USD)")
    put("ie_cc1_bp_range", f"{min(IM[b]['cost_curve']['0.01']['net_loss'] for b in BPS) / 1e3:.0f}–"
        f"{max(IM[b]['cost_curve']['0.01']['net_loss'] for b in BPS) / 1e3:.0f}",
        f"{ic}: models.bp*.cost_curve.0.01.net_loss (thousand USD)")
    bo4 = IM["bp4"]["boot_pr_auc_vs_ours"]
    put("ie_boot_bp4", f"{bo4['diff']:+.3f} [{bo4['ci95'][0]:+.3f}, {bo4['ci95'][1]:+.3f}]", f"{ic}: models.bp4.boot_pr_auc_vs_ours")

    # ---------------- configuration ----------------
    co = pc["costs"]
    put("c_step", f"{co['c_step']:g}", f"{pcs}: costs.c_step")
    put("c_hold", f"{co['c_hold']:g}", f"{pcs}: costs.c_hold")
    put("c_block", f"{co['c_block_churn']:g}", f"{pcs}: costs.c_block_churn")
    put("beta", f"{co['beta_bypass']:g}", f"{pcs}: costs.beta_bypass")
    D["hp"], D["pc"] = hp, pc

    # ---------------- external statistic ----------------
    put("rbi_card_internet_cases", "29,080", f"{rel(SRC['refs'])}: RBI Trend & Progress 2024-25, App. Table IV.7")
    put("rbi_total_cases", "36,052", f"{rel(SRC['refs'])}: RBI Trend & Progress 2024-25, App. Table IV.7")

    # ---------------- seeds, budget sweep, router on other detectors ----------------
    S = json.loads(SRC["seeds"].read_text())["datasets"]
    ss = rel(SRC["seeds"])
    for tag, ds in (("ps", "paysim"), ("ie", "ieee_cis")):
        sm = S[ds]["summary"]
        put(f"{tag}_seed_pr", f"{sm['pr_auc']['mean']:.3f} ± {sm['pr_auc']['sd']:.3f}", f"{ss}: datasets.{ds}.summary.pr_auc")
        g = sm["router_gain_vs_hindsight_pct"]
        put(f"{tag}_seed_gain", sgn(g['mean']), f"{ss}: datasets.{ds}.summary.router_gain_vs_hindsight_pct.mean")
        put(f"{tag}_seed_gain_range", f"{sgn(g['min'])} to {sgn(g['max'])}",
            f"{ss}: datasets.{ds}.summary.router_gain_vs_hindsight_pct.min/max")
        r = sm["router_rate_pct"]
        put(f"{tag}_seed_rate_range", f"{r['min']:.2f}–{r['max']:.2f}", f"{ss}: datasets.{ds}.summary.router_rate_pct.min/max")
        for cap in CAPS:
            put(f"{tag}_seed_low_{cap[2:]}", str(sm["seeds_lowest_loss_at_cap"][cap]),
                f"{ss}: datasets.{ds}.summary.seeds_lowest_loss_at_cap.{cap}")
        D[f"{tag}_seeds"] = sm
    BS = json.loads(SRC["bseeds"].read_text())
    bs, bsm = rel(SRC["bseeds"]), BS["summary"]
    put("bs_pairs", str(BS["mg_lowest_at_cap"]["0.01"]["pairs"]), f"{bs}: mg_lowest_at_cap.*.pairs")
    put("bs_pairs_per_bp", str(len(BS["mg_seeds"]) * len(BS["bp_seeds"])), f"{bs}: mg_seeds x bp_seeds")
    close = BS["mg_lowest_at_cap"]["0.03"]["closest_baseline_by_mean"]
    D["bs_close"] = close
    put("bs_close", NAME[close], f"{bs}: mg_lowest_at_cap.0.03.closest_baseline_by_mean")
    gap = {cap: 100 * (bsm[close]["cap_loss"][cap]["mean"] - bsm["mg_ecfm"]["cap_loss"][cap]["mean"])
           / bsm[close]["cap_loss"][cap]["mean"] for cap in CAPS}
    put("bs_cap_gap_range", f"{min(gap.values()):.0f}–{max(gap.values()):.0f}", f"{bs}: summary.*.cap_loss.*.mean, MG-ECFM vs closest baseline")
    put("bs_cap3_gap", f"{gap['0.03']:.0f}", f"{bs}: summary.cap_loss.0.03.mean, MG-ECFM vs {close}")
    rg = 100 * (bsm[close]["router_loss"]["mean"] - bsm["mg_ecfm"]["router_loss"]["mean"]) / bsm[close]["router_loss"]["mean"]
    put("bs_router_gap", f"{rg:.1f}", f"{bs}: summary.*.router_loss.mean, MG-ECFM vs {close}")
    ps_ = BS["per_seed"]
    worst_mg = max(v["router_loss"] for v in ps_["mg_ecfm"].values())
    best_cl = min(v["router_loss"] for v in ps_[close].values())
    put("bs_router_overlap", f"{100 * (best_cl - worst_mg) / best_cl:.1f}", f"{bs}: per_seed router_loss, (min {close} - max MG-ECFM) / min {close}")
    D["bs_router_pairs_won"] = all(m["router_loss"] < b["router_loss"] for bb in BPS for m in ps_["mg_ecfm"].values()
                                   for b in ps_[bb].values())
    bg = [bsm[b]["router_gain_vs_hindsight_pct"]["mean"] for b in BPS]
    put("bs_bp_gain_range", f"{min(bg):.0f}–{max(bg):.0f}", f"{bs}: summary.bp*.router_gain_vs_hindsight_pct.mean")
    rr = [bsm[m]["router_rate_pct"]["mean"] for m in ["mg_ecfm"] + BPS]
    put("bs_rate_range", f"{min(rr):.2f}–{max(rr):.2f}", f"{bs}: summary.*.router_rate_pct.mean")
    D["bs"] = BS
    RP = json.loads(SRC["replay"].read_text())
    rp = rel(SRC["replay"])
    put("rp_exact", f"{100 * RP['datasets']['paysim']['exact_replay_check']['agreement']:.0f}",
        f"{rp}: datasets.*.exact_replay_check.agreement")
    D["rp_exact_ok"] = all(v["exact_replay_check"]["agreement"] == 1.0 for v in RP["datasets"].values())
    for tag, ds in (("ps", "paysim"), ("ie", "ieee_cis")):
        cases = [RP["datasets"][ds]["models"][m][b] for m in ["mg_ecfm"] + BPS for b in RP["datasets"][ds]["models"][m]]
        put(f"rp_{tag}_wins", str(sum((c["router_gain_vs_hindsight_pct"] or 0) > 0 for c in cases)),
            f"{rp}: datasets.{ds}.models.*.*.router_gain_vs_hindsight_pct > 0")
        put(f"rp_{tag}_cases", str(len(cases)), f"{rp}: datasets.{ds}.models x budgets")
        r3 = [RP["datasets"][ds]["models"][m]["0.03"]["router"]["intervention_rate_pct"] for m in ["mg_ecfm"] + BPS]
        put(f"rp_{tag}_rate3_range", f"{min(r3):.2f}–{max(r3):.2f}", f"{rp}: datasets.{ds}.models.*.0.03.router.intervention_rate_pct")
        put(f"rp_{tag}_bp_rate3_range", f"{min(r3[1:]):.2f}–{max(r3[1:]):.2f}",
            f"{rp}: datasets.{ds}.models.bp*.0.03.router.intervention_rate_pct")
        D[f"rp_{tag}_r3"] = r3
    SW = json.loads(SRC["sweep"].read_text())
    sw = rel(SRC["sweep"])
    for tag, ds in (("ps", "paysim"), ("ie", "ieee_cis")):
        for rh in ("0.01", "0.05"):
            put(f"sw_{tag}_{rh[2:]}_rate", f"{SW[ds][rh]['router_rate_pct']:.2f}", f"{sw}: {ds}.{rh}.router_rate_pct")
            put(f"sw_{tag}_{rh[2:]}_gain", sgn(SW[ds][rh]['router_gain_vs_hindsight_pct']),
                f"{sw}: {ds}.{rh}.router_gain_vs_hindsight_pct")
    put("sw_ps_05_more", f"{-SW['paysim']['0.05']['router_gain_vs_hindsight_pct']:.1f}",
        f"{sw}: -paysim.0.05.router_gain_vs_hindsight_pct")
    put("sw_ps_05_gamma", fg(SW['paysim']['0.05']['selected_gamma_b']), f"{sw}: paysim.0.05.selected_gamma_b")
    D["sweep"] = SW
    LK = json.loads(SRC["leak"].read_text())["setups"]
    lk = rel(SRC["leak"])
    for key, short in (("time_split_without_balances", "tn"), ("time_split_with_balances", "tw"),
                       ("random_split_without_balances", "rn"), ("random_split_with_balances", "rw")):
        put(f"lk_{short}_pr", f"{LK[key]['pr_auc']:.2f}", f"{lk}: setups.{key}.pr_auc")
        put(f"lk_{short}_roc", f"{LK[key]['roc_auc']:.4f}", f"{lk}: setups.{key}.roc_auc")
    put("lk_rn_frate", f"{100 * LK['random_split_without_balances']['test_frauds'] / LK['random_split_without_balances']['n_test']:.2f}",
        f"{lk}: random split test_frauds / n_test")
    put("lk_tn_frate", f"{100 * LK['time_split_without_balances']['test_frauds'] / LK['time_split_without_balances']['n_test']:.2f}",
        f"{lk}: time split test_frauds / n_test")
    D["leak"] = LK
    RC = json.loads(SRC["rc"].read_text())["datasets"]
    rcs = rel(SRC["rc"])
    for tag, ds in (("ps", "paysim"), ("ie", "ieee_cis")):
        r3 = {m: RC[ds]["models"][m]["0.03"] for m in ["mg_ecfm"] + BPS}
        sv = lambda m, k: r3[m]["router_saving_vs"][k]
        put(f"rc_{tag}_shift_bp_range", f"{min(sv(b, 'router_no_shift')['saving_pct'] for b in BPS):.0f}–"
            f"{max(sv(b, 'router_no_shift')['saving_pct'] for b in BPS):.0f}",
            f"{rcs}: datasets.{ds}.models.bp*.0.03.router_saving_vs.router_no_shift.saving_pct")
        put(f"rc_{tag}_shift_mg", f"{abs(sv('mg_ecfm', 'router_no_shift')['saving_pct']):.1f}",
            f"{rcs}: datasets.{ds}.models.mg_ecfm.0.03.router_saving_vs.router_no_shift.saving_pct (abs)")
        for k, short in (("rolling_price", "rp"), ("rolling_top_score", "ts"), ("hindsight_fixed_price", "hs")):
            c = sv("mg_ecfm", k)
            put(f"rc_{tag}_{short}_mg", f"{sgn(c['saving_pct'])} % [{sgn(c['ci95'][0])}, {sgn(c['ci95'][1])}]",
                f"{rcs}: datasets.{ds}.models.mg_ecfm.0.03.router_saving_vs.{k}")
        put(f"rc_{tag}_rp_bp_range", f"{min(sv(b, 'rolling_price')['saving_pct'] for b in BPS):.0f}–"
            f"{max(sv(b, 'rolling_price')['saving_pct'] for b in BPS):.0f}",
            f"{rcs}: datasets.{ds}.models.bp*.0.03.router_saving_vs.rolling_price.saving_pct")
        for k, short in (("router_no_shift", "shift"), ("rolling_price", "rp")):
            put(f"rc_{tag}_{short}_bp_sig", join(NAME[b] for b in BPS if sv(b, k)["ci95"][0] > 0) or "none",
                f"{rcs}: datasets.{ds}.models.bp*.0.03.router_saving_vs.{k}.ci95 lower bound > 0")
        rr = {m: r3[m]["controllers"] for m in ["mg_ecfm"] + BPS}
        put(f"rc_{tag}_bp_router_rate", f"{min(rr[b]['router']['intervention_rate_pct'] for b in BPS):.1f}–"
            f"{max(rr[b]['router']['intervention_rate_pct'] for b in BPS):.1f}",
            f"{rcs}: datasets.{ds}.models.bp*.0.03.controllers.router.intervention_rate_pct")
        put(f"rc_{tag}_bp_rp_rate", f"{min(rr[b]['rolling_price']['intervention_rate_pct'] for b in BPS):.1f}–"
            f"{max(rr[b]['rolling_price']['intervention_rate_pct'] for b in BPS):.1f}",
            f"{rcs}: datasets.{ds}.models.bp*.0.03.controllers.rolling_price.intervention_rate_pct")
        ts = [sv(m, "rolling_top_score")["saving_pct"] for m in ["mg_ecfm"] + BPS]
        put(f"rc_{tag}_ts_range", f"{min(ts):.0f}–{max(ts):.0f}", f"{rcs}: datasets.{ds}.models.*.0.03.router_saving_vs.rolling_top_score")
        cr = RC[ds]["cross_detector"]["0.03"]
        put(f"rc_{tag}_cross_sig", join(NAME[b] for b in BPS if cr[b]["ci95"][0] > 0),
            f"{rcs}: datasets.{ds}.cross_detector.0.03.*.ci95 lower bound > 0")
        put(f"rc_{tag}_cross_nonsig", join(NAME[b] for b in BPS if cr[b]["ci95"][0] <= 0) or "none",
            f"{rcs}: datasets.{ds}.cross_detector.0.03.*.ci95 lower bound <= 0")
        cf = RC[ds]["calibration_fairness"]
        best = {c: min(BPS, key=lambda b: cf[b]["recalibrated"][c]) for c in CAPS}
        gap = {c: 100 * (cf[best[c]]["recalibrated"][c] - cf["mg_ecfm"]["raw"][c]) / cf[best[c]]["recalibrated"][c] for c in CAPS}
        D[f"{tag}_calgap"] = gap
        put(f"rc_{tag}_calgap_abs_max", f"{max(abs(g) for g in gap.values()):.0f}",
            f"{rcs}: datasets.{ds}.calibration_fairness, max |gap| MG-ECFM (as is) vs best recalibrated baseline")
        put(f"rc_{tag}_cal_mg_wins", join(f"{float(c) * 100:.0f} %" for c in CAPS if gap[c] > 0),
            f"{rcs}: datasets.{ds}.calibration_fairness, caps where MG-ECFM < best recalibrated baseline")
        put(f"rc_{tag}_cal_mg_loses", join(f"{float(c) * 100:.0f} %" for c in CAPS if gap[c] <= 0),
            f"{rcs}: datasets.{ds}.calibration_fairness, caps where a recalibrated baseline is lower")
        br = [cf[b]["brier_raw"] for b in BPS]
        brr = [cf[b]["brier_recalibrated"] for b in BPS]
        put(f"rc_{tag}_brier_raw", f"{min(br):.2f}–{max(br):.2f}", f"{rcs}: datasets.{ds}.calibration_fairness.bp*.brier_raw")
        put(f"rc_{tag}_brier_rec", f"{min(brr):.3f}–{max(brr):.3f}", f"{rcs}: datasets.{ds}.calibration_fairness.bp*.brier_recalibrated")
        put(f"rc_{tag}_brier_mg", f"{cf['mg_ecfm']['brier_raw']:.3f}", f"{rcs}: datasets.{ds}.calibration_fairness.mg_ecfm.brier_raw")
    lo = RC["ieee_cis"]["models"]
    put("rc_ie_low_bp", join(NAME[b] for b in BPS if lo[b]["0.01"]["controllers"]["router"]["intervention_rate_pct"] < 0.5),
        f"{rcs}: datasets.ieee_cis.models.bp*.0.01.controllers.router.intervention_rate_pct < 0.5")
    put("rc_ie_low_rates", " and ".join(f"{lo[b]['0.01']['controllers']['router']['intervention_rate_pct']:.2f}"
                                        for b in BPS if lo[b]["0.01"]["controllers"]["router"]["intervention_rate_pct"] < 0.5),
        f"{rcs}: datasets.ieee_cis.models.bp*.0.01.controllers.router.intervention_rate_pct")
    for tag, ds in (("ps", "paysim"),):
        cr = RC[ds]["cross_detector"]["0.03"]
        put(f"rc_{tag}_cross_range", f"{min(cr[b]['saving_pct'] for b in BPS[:3]):.0f}–{max(cr[b]['saving_pct'] for b in BPS[:3]):.0f}",
            f"{rcs}: datasets.{ds}.cross_detector.0.03.bp1-bp3.saving_pct")
        put(f"rc_{tag}_cross_bp4", sgn(cr["bp4"]["saving_pct"]), f"{rcs}: datasets.{ds}.cross_detector.0.03.bp4.saving_pct")
    D["rc"] = RC

    # step sizes chosen by the rule in every seed (both datasets)
    from runs import part  # noqa: E402  (paper/experiments is on sys.path)
    per = S["paysim"]["per_seed"]
    gam = {ds: {s_: json.loads((part(ds, "mg_ecfm", int(s_)) / "drift_evaluation_manifest.json").read_text())
                ["fit_reports"]["mg_ecfm"]["router_selection"]["selected_gamma_b"] for s_ in S[ds]["per_seed"]}
           for ds in ("paysim", "ieee_cis")}
    D["seed_gamma"], D["ps_seeds_per"] = gam, per
    for tag, ds in (("ps", "paysim"), ("ie", "ieee_cis")):
        put(f"{tag}_seed_gamma_range", f"{fg(min(gam[ds].values()))}–{fg(max(gam[ds].values()))}",
            f"{ds} seed manifests: fit_reports.mg_ecfm.router_selection.selected_gamma_b")
    # the earlier step-size rule (closest operating rate), from the run set v3
    SO = json.loads(SRC["seeds_old"].read_text())["datasets"]["paysim"]["per_seed"]
    so = rel(SRC["seeds_old"])
    bad = {s_: v for s_, v in SO.items() if v["router_gain_vs_hindsight_pct"] < -10}
    D["old_bad"] = bad
    put("old_ps_bad_n", str(len(bad)), f"{so}: per_seed with router_gain_vs_hindsight_pct < -10")
    put("old_ps_bad_more", f"{-max(v['router_gain_vs_hindsight_pct'] for v in bad.values()):.0f}–"
        f"{-min(v['router_gain_vs_hindsight_pct'] for v in bad.values()):.0f}",
        f"{so}: -per_seed.*.router_gain_vs_hindsight_pct (those seeds)")
    ZO = json.loads(SRC["step_old"].read_text())["datasets"]
    D["step_old"] = ZO
    put("old_sz_ps_wins", str(ZO["paysim"]["summary"]["selected"]["cases_beating_hindsight"]),
        f"{rel(SRC['step_old'])}: datasets.paysim.summary.selected.cases_beating_hindsight")
    ZZ = json.loads(SRC["step"].read_text())["datasets"]
    zs = rel(SRC["step"])
    for tag, ds in (("ps", "paysim"), ("ie", "ieee_cis")):
        sm_ = ZZ[ds]["summary"]
        put(f"sz_{tag}_cases", str(sm_["selected"]["cases"]), f"{zs}: datasets.{ds}.summary.selected.cases")
        put(f"sz_{tag}_sel_wins", str(sm_["selected"]["cases_beating_hindsight"]), f"{zs}: datasets.{ds}.summary.selected.cases_beating_hindsight")
        put(f"sz_{tag}_003_wins", str(sm_["fixed_0.003"]["cases_beating_hindsight"]), f"{zs}: datasets.{ds}.summary.fixed_0.003.cases_beating_hindsight")
        put(f"sz_{tag}_sel_gain", sgn(sm_["selected"]["gain_mean"]), f"{zs}: datasets.{ds}.summary.selected.gain_mean")
        put(f"sz_{tag}_003_gain", sgn(sm_["fixed_0.003"]["gain_mean"]), f"{zs}: datasets.{ds}.summary.fixed_0.003.gain_mean")
        put(f"sz_{tag}_001_rate_min", f"{sm_['fixed_0.001']['rate_min']:.1f}", f"{zs}: datasets.{ds}.summary.fixed_0.001.rate_min")
    put("sz_ps_mg_001_gain", f"{sgn(ZZ['paysim']['summary']['fixed_0.001']['mg_gain_min'])} to "
        f"{sgn(max(r['fixed_0.001']['gain_vs_hindsight_pct'] for r in ZZ['paysim']['rows'] if r['model'] == 'mg_ecfm'))}",
        f"{zs}: datasets.paysim.rows[mg_ecfm].fixed_0.001.gain_vs_hindsight_pct")
    D["step"] = ZZ
    # PaySim baselines over seeds
    BP = json.loads(SRC["bseeds_ps"].read_text())
    bp_, pp = rel(SRC["bseeds_ps"]), BP["per_seed"]
    n123 = sum(len(pp[b]) for b in BPS[:3]) * len(pp["mg_ecfm"])
    put("bsp_pairs_bp123", str(n123), f"{bp_}: per_seed, MG-ECFM seeds x BP1-BP3 seeds")
    w4 = {cap: sum(m["cap_loss"][cap] < b["cap_loss"][cap] for m in pp["mg_ecfm"].values() for b in pp["bp4"].values())
          for cap in CAPS}
    n4 = len(pp["mg_ecfm"]) * len(pp["bp4"])
    put("bsp_bp4_wins", join(f"{w4[cap]}" for cap in CAPS), f"{bp_}: per_seed cap_loss, MG-ECFM < BP4 pairs at 1, 2, 3, 5 %")
    put("bsp_bp4_pairs", str(n4), f"{bp_}: MG-ECFM seeds x BP4 seeds")
    put("bsp_bp4_seeds", str(len(pp["bp4"])), f"{bp_}: bp_seeds.bp4")
    put("bsp_pr_mg", f"{BP['summary']['mg_ecfm']['pr_auc']['mean']:.3f}", f"{bp_}: summary.mg_ecfm.pr_auc.mean")
    put("bsp_pr_bp4", f"{BP['summary']['bp4']['pr_auc']['mean']:.3f}", f"{bp_}: summary.bp4.pr_auc.mean")
    g123 = {cap: 100 * (min(BP["summary"][b]["cap_loss"][cap]["mean"] for b in BPS[:3]) - BP["summary"]["mg_ecfm"]["cap_loss"][cap]["mean"])
            / min(BP["summary"][b]["cap_loss"][cap]["mean"] for b in BPS[:3]) for cap in CAPS}
    put("bsp_bp123_gap", f"{min(g123.values()):.0f}–{max(g123.values()):.0f}", f"{bp_}: summary.*.cap_loss.*.mean, MG-ECFM vs best of BP1-BP3")
    D["bsp"], D["bsp_w4"], D["bsp_n4"] = BP, w4, n4

    D["M"], D["CB"], D["drift"] = M, CB, drift
    check_claims(N, D)
    return N, D


def check_claims(N, D):
    """Stop the build if a direction stated in the text no longer holds."""
    M = D["M"]
    for k in ("pr_auc", "roc_auc"):
        assert all(M["mg_ecfm"][k] > M[b][k] for b in BPS), f"MG-ECFM not highest on {k}"
    assert max(M, key=lambda m: M[m]["precision"]) == "bp4", "BP4 no longer most precise"
    assert max(M, key=lambda m: M[m]["recall"]) == "mg_ecfm", "MG-ECFM no longer highest recall"
    assert min(M, key=lambda m: M[m]["brier"]) == "bp4", "BP4 no longer lowest Brier"
    assert sorted(M, key=lambda m: M[m]["brier"])[1] == "mg_ecfm", "MG-ECFM no longer second-lowest Brier"
    assert M["mg_ecfm"]["f1"] > max(M[b]["f1"] for b in BPS), "MG-ECFM no longer highest F1"
    assert M["mg_ecfm"]["recall_at_fpr_1pct"] > max(M[b]["recall_at_fpr_1pct"] for b in BPS), "R@1% order changed"
    assert all(D[f"boot_{b}"]["ci95"][0] > 0 for b in ("bp1", "bp2", "bp3")), "a PR-AUC CI vs BP1-BP3 includes 0"
    assert D["boot_bp4"]["ci95"][0] <= 0, "PR-AUC CI vs BP4 now excludes 0"
    assert all(D[f"wil_pr_auc_{b}"]["windows_won"] > D[f"wil_pr_auc_{b}"]["windows_lost"] for b in BPS[:3])
    assert D["wil_pr_auc_bp4"]["windows_won"] < D["wil_pr_auc_bp4"]["windows_lost"], "now wins more windows than BP4"
    assert D["wil_pr_auc_bp4"]["p_holm4"] >= 0.05 and D["mcn_bp4"]["p_holm"] >= 0.05
    for cap in CAPS:
        assert all(D[f"cc_{cap}_mg_ecfm"]["net_loss"] < D[f"cc_{cap}_{b}"]["net_loss"] for b in BPS[:3]), cap
        assert D["cc_lowest"][cap] in ("mg_ecfm", "bp4"), cap
    assert D["cc_sig"] == {"0.01": BPS, "0.02": BPS[:3], "0.03": BPS[:3], "0.05": BPS[:3]}, D["cc_sig"]
    assert float(N["ps_rt_int"][0]) > float(N["rho_pct"][0]), "PaySim router no longer over budget"
    assert D["ie_hindsight"]["router_intervention_rate"] <= 0.0305, "IEEE-CIS router no longer within budget"
    assert abs(D["ps_hindsight"]["regret_vs_best_fixed_at_router_rate_pct"]) < 1, "PaySim: router no longer level with hindsight"
    assert D["ie_hindsight"]["regret_vs_best_fixed_at_router_rate_pct"] < 0, "IEEE-CIS: router no longer beats best fixed price"
    assert D["ps_hindsight"]["best_fixed_at_rho"]["net_loss"] > D["ps_hindsight"]["router_net_loss"]
    assert abs(D["ps_hindsight"]["router_net_loss"] - D["abl"].loc["B4_full_mg_ecfm"].net_monetary_loss) < 1,         "ablation B4 != main run router"
    assert D["eta_never_clipped"], "eta reached eta_max: C+ term is not zero"
    abl = D["abl"]
    assert abl.loc["B4_full_mg_ecfm"].kb_rules_ever_admitted == 0
    assert abl.loc["B4_full_mg_ecfm"].recovered_value == 0
    assert abl.loc["B3_static_crc"].net_monetary_loss < abl.loc["B4_full_mg_ecfm"].net_monetary_loss
    assert abl.loc["B3_static_crc"].intervention_rate > abl.loc["B4_full_mg_ecfm"].intervention_rate
    rec = D["rec"]
    assert rec["as_run"]["recovered_value"] == 0 and rec["as_run"]["traceable_within_window"] == 0
    assert rec["immediate_1h"]["traced_with_onward_hop"] == 0, "recovery now follows onward hops"
    g = D["adv"][D["adv"].policy == "mg_ecfm_gate"]
    assert (g.ville_mc_rate < 0.05).all() and (g.ville_exact_crossing_prob < 0.05).all()
    assert (g.rollback_rate_harmful == 1).all()
    assert (D["adv"][D["adv"].policy == "auto_admit"].false_admission_rate == 1).all()
    IM = D["IM"]
    assert all(IM["mg_ecfm"]["pr_auc"] < IM[b]["pr_auc"] for b in BPS[:3]), "IEEE-CIS: MG-ECFM not below BP1-BP3"
    assert IM["mg_ecfm"]["pr_auc"] > IM["bp4"]["pr_auc"] and IM["bp4"]["boot_pr_auc_vs_ours"]["ci95"][0] > 0
    assert all(IM["mg_ecfm"]["brier"] < IM[b]["brier"] for b in BPS), "IEEE-CIS: Brier not lowest"
    for cap in CAPS:
        assert all(D["ie_cc"][cap]["mg_ecfm"] < D["ie_cc"][cap][b] for b in BPS), f"IEEE-CIS cost {cap}"
    assert D["ie_cc_sig_all"], "IEEE-CIS savings not significant everywhere"
    assert all(0.8 < IM[m]["roc_auc"] < 0.9 for m in IM), "IEEE-CIS: ROC-AUC range changed"
    best = max(BPS, key=lambda b: IM[b]["pr_auc"])
    assert IM[best]["boot_pr_auc_vs_ours"]["ci95"][1] < 0, "IEEE-CIS: CI vs best baseline not below 0"
    assert M["mg_ecfm"]["tp"] > M["bp4"]["tp"]
    # seeds and router on other detectors
    ie_s, ps_s = D["ie_seeds"], D["ps_seeds"]
    assert all(v == 5 for v in ie_s["seeds_lowest_loss_at_cap"].values()), "IEEE-CIS: not lowest at every cap in every seed"
    assert ps_s["seeds_lowest_loss_at_cap"]["0.01"] == 5
    assert all(ps_s["seeds_lowest_loss_at_cap"][c] < 5 for c in ("0.02", "0.03", "0.05"))
    for ds, g in D["seed_gamma"].items():
        assert max(g.values()) / min(g.values()) < 1.05, f"{ds}: step size varies across seeds"
    assert all(abs(v["router_gain_vs_hindsight_pct"]) < 5 for v in D["ps_seeds_per"].values()), "PaySim seed far from hindsight"
    assert ps_s["router_gain_vs_hindsight_pct"]["min"] < 0 < ps_s["router_gain_vs_hindsight_pct"]["max"]
    assert len(D["old_bad"]) == 3, "earlier rule: number of failed seeds changed"
    assert ie_s["router_gain_vs_hindsight_pct"]["min"] < 0 < ie_s["router_gain_vs_hindsight_pct"]["max"]
    assert set(ie_s["pr_auc_rank_of_5"]) == {4} and set(ps_s["pr_auc_rank_of_5"]) == {1, 2}
    assert all(r["pairwise_win_share"] == 1.0 and r["mg_worst_below_every_baseline_best"]
               for r in D["bs"]["mg_lowest_at_cap"].values()), "IEEE-CIS seed pairs: MG-ECFM not lowest everywhere"
    assert D["bs_router_pairs_won"], "with the router on every detector MG-ECFM is no longer lowest in every pair"
    assert all(D["bs"]["summary"][b]["router_gain_vs_hindsight_pct"]["min"] > 0 for b in BPS)
    assert D["rp_exact_ok"], "router replay does not reproduce the logged actions"
    sw = D["sweep"]
    assert abs(sw["ieee_cis"]["0.01"]["router_rate_pct"] - 1) < 0.05 and abs(sw["ieee_cis"]["0.05"]["router_rate_pct"] - 5) < 0.05
    assert abs(sw["paysim"]["0.01"]["router_rate_pct"] - 1) < 0.2 and abs(sw["paysim"]["0.05"]["router_rate_pct"] - 5) < 0.2
    assert sw["paysim"]["0.01"]["router_gain_vs_hindsight_pct"] > 0 > sw["paysim"]["0.05"]["router_gain_vs_hindsight_pct"]
    # reviewer checks
    RC = D["rc"]
    ie3 = {m: RC["ieee_cis"]["models"][m]["0.03"]["router_saving_vs"] for m in ["mg_ecfm"] + BPS}
    assert sum(ie3[b]["router_no_shift"]["ci95"][0] > 0 for b in BPS) >= 3, "shift helps fewer than 3 baselines"
    assert all(ie3[b]["router_no_shift"]["saving_pct"] > 0 for b in BPS)
    assert abs(ie3["mg_ecfm"]["router_no_shift"]["saving_pct"]) < 1, "shift now matters for MG-ECFM"
    assert ie3["mg_ecfm"]["rolling_price"]["ci95"][0] < 0 < ie3["mg_ecfm"]["rolling_price"]["ci95"][1], "rolling price no longer equal"
    assert all(ie3[m]["rolling_top_score"]["ci95"][0] > 0 for m in ie3), "router no longer beats top-score rule"
    assert all(ie3[b]["rolling_price"]["saving_pct"] > 0 for b in BPS)
    assert all(RC["ieee_cis"]["models"][b]["0.03"]["controllers"]["router"]["intervention_rate_pct"]
               < RC["ieee_cis"]["models"][b]["0.03"]["controllers"]["rolling_price"]["intervention_rate_pct"] for b in BPS)
    assert ie3["mg_ecfm"]["hindsight_fixed_price"]["ci95"][0] < 0 < ie3["mg_ecfm"]["hindsight_fixed_price"]["ci95"][1]
    assert all(RC["ieee_cis"]["cross_detector"]["0.03"][b]["ci95"][0] > 0 for b in BPS)
    for t in ("ps", "ie"):
        assert max(D[f"rp_{t}_r3"][1:]) < 3.0 <= D[f"rp_{t}_r3"][0] + 0.2, f"{t}: baseline routers no longer under-spend"
    assert any(g <= 0 for g in D["ie_calgap"].values()), "recalibrated baselines never beat MG-ECFM"
    assert all(abs(g) < 3 for g in D["ie_calgap"].values())
    assert all(RC["paysim"]["cross_detector"]["0.03"][b]["ci95"][0] > 0 for b in BPS[:3])
    assert RC["paysim"]["cross_detector"]["0.03"]["bp4"]["ci95"][0] < 0 < RC["paysim"]["cross_detector"]["0.03"]["bp4"]["ci95"][1]
    Z, ZO = D["step"], D["step_old"]
    assert ZO["paysim"]["selected_counts"]["0.03"] == ZO["paysim"]["summary"]["selected"]["cases"]
    assert ZO["paysim"]["summary"]["selected"]["cases_beating_hindsight"] == 0
    assert Z["paysim"]["summary"]["selected"]["cases_beating_hindsight"] > Z["paysim"]["summary"]["selected"]["cases"] // 2
    pp = D["bsp"]["per_seed"]
    for cap in CAPS:
        assert all(m["cap_loss"][cap] < b["cap_loss"][cap] for bb in BPS[:3] for m in pp["mg_ecfm"].values()
                   for b in pp[bb].values()), f"PaySim seeds: a BP1-BP3 seed beats MG-ECFM at {cap}"
    assert 0 < min(D["bsp_w4"].values()) and max(D["bsp_w4"].values()) < D["bsp_n4"], "PaySim vs BP4 no longer mixed"


if __name__ == "__main__":
    N, _ = load()
    for k, (v, s) in N.items():
        print(f"{k:28s} {v:40s} {s}")
