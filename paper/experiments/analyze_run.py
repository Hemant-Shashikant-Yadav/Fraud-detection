"""All paper statistics for one drift-evaluation run (MG-ECFM vs BP1-BP4).

Input : <run_dir>/drift_evaluation_predictions.csv  (written by experiments/run_drift_eval.py)
Output: <run_dir>/paper_analysis.json      every number the paper quotes for this run
        <run_dir>/cost_curve_points.csv    full equal-friction curves (for the cost-curve figure)

The metric and test functions are imported unchanged from
experiments/compare_with_prior_work.py (pooled metrics, per-window metrics,
label-free nu sweep, window-block bootstrap). Differences from that script:
only MG-ECFM and BP1-BP4 are compared (Holm over 4 comparisons, not 7), the
McNemar test and effect sizes are added, and the full cost curves are saved.

Run:  python paper/experiments/analyze_run.py reports/paper_runs/paysim_fast
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.compare_with_prior_work import (  # noqa: E402
    BUDGETS, N_BOOT, SEED, block_bootstrap_diff, costs, cost_curve, holm, per_window, pooled, realised_loss)
from src.conformal.budgeted_crc import BudgetedBayesCRC  # noqa: E402
from src.conformal.loss_functions import AsymmetricLoss, CostParameters  # noqa: E402

MODELS = ["mg_ecfm", "bp1", "bp2", "bp3", "bp4"]


def full_curve(d: pd.DataFrame, n_grid: int = 400) -> pd.DataFrame:
    """Label-free nu sweep (same grid as compare_with_prior_work.cost_curve)."""
    pc = json.loads((ROOT / "configs" / "project_config.json").read_text())
    ctrl = BudgetedBayesCRC(calibration_shift=False, loss=AsymmetricLoss(CostParameters.from_config(pc)))
    y, p, a = d.y.to_numpy(), d.p.to_numpy(), d.amount.to_numpy()
    rows = []
    for eta in np.linspace(0.0, ctrl.eta_max, n_grid):
        ctrl._eta = float(eta)
        act = ctrl.decide_batch(p, a)
        rows.append({"eta": eta, "intervention_rate_pct": 100 * float((act >= 1).mean()),
                     "net_loss": float(realised_loss(act, y, a).sum())})
    return pd.DataFrame(rows)


def mcnemar(y, yh_ref, yh_oth):
    """Exact McNemar test on paired correctness; b = ref right & other wrong, c = the reverse."""
    r_ok, o_ok = yh_ref == y, yh_oth == y
    b, c = int((r_ok & ~o_ok).sum()), int((~r_ok & o_ok).sum())
    p = float(binomtest(b, b + c, 0.5, alternative="two-sided").pvalue) if b + c else 1.0
    return {"ref_right_other_wrong": b, "ref_wrong_other_right": c, "p_two_sided": p}


def own_policy(d: pd.DataFrame) -> dict:
    """Realised outcome of the logged actions (MG-ECFM: budgeted router; BP: approve/block at tau)."""
    _, _, _, beta = costs()
    y, a = d.y.to_numpy(), d.amount.to_numpy()
    act = d.action.to_numpy().astype(int)
    fv = a[y == 1].sum()
    return {"net_loss": float(realised_loss(act, y, a).sum()),
            "intervention_rate_pct": 100 * float((act >= 1).mean()),
            "legit_friction_pct": 100 * float((act[y == 0] >= 1).mean()),
            "fraud_value_hold_block_pct": 100 * float(a[(y == 1) & (act >= 2)].sum() / fv),
            "fraud_value_intercepted_pct": 100 * float((a[(y == 1) & (act >= 2)].sum()
                                                        + (1 - beta) * a[(y == 1) & (act == 1)].sum()) / fv),
            "frauds_approved": int(((y == 1) & (act == 0)).sum()),
            "n_step_up": int((act == 1).sum()), "n_hold": int((act == 2).sum()), "n_block": int((act == 3).sum())}


def hindsight_fixed_price(d: pd.DataFrame, n_grid: int = 241) -> dict:
    """Best *fixed* Bayes price chosen with hindsight on the test stream (regret benchmark).

    Sweeps eta in [0, 24] with theta = 0 and the same cost matrix and scores as
    the router. Returns the frontier and the lowest loss among fixed prices whose
    intervention rate does not exceed the router's realised rate (and rho).
    """
    c = BudgetedBayesCRC.from_config(calibration_shift=False)
    y, a, p = d.y.to_numpy(), d.amount.to_numpy(), d.p.to_numpy()
    act_r = d.action.to_numpy().astype(int)
    r_rate = float((act_r >= 1).mean())
    r_loss = float(realised_loss(act_r, y, a).sum())
    pts = []
    for eta in np.linspace(0.0, 24.0, n_grid):
        c._eta = float(eta)
        act = c.decide_batch(p, a)
        pts.append({"eta": float(eta), "nu": float(np.expm1(eta)),
                    "intervention_rate": float((act >= 1).mean()),
                    "net_loss": float(realised_loss(act, y, a).sum())})
    def best_at(rate):
        ok = [q for q in pts if q["intervention_rate"] <= rate + 1e-12]
        return min(ok, key=lambda q: q["net_loss"]) if ok else None
    at_router = best_at(r_rate)
    at_rho = best_at(c.rho)
    return {"rho": c.rho, "router_intervention_rate": r_rate, "router_net_loss": r_loss,
            "best_fixed_at_router_rate": at_router, "best_fixed_at_rho": at_rho,
            "regret_vs_best_fixed_at_router_rate_pct":
                (100 * (r_loss - at_router["net_loss"]) / at_router["net_loss"]) if at_router else None,
            "frontier": pts}


def main(run_dir: Path) -> None:
    preds = pd.read_csv(run_dir / "drift_evaluation_predictions.csv")
    models = [m for m in MODELS if m in set(preds.model)]
    data = {m: preds[preds.model == m].sort_values("tx_id").reset_index(drop=True) for m in models}
    ref = data["mg_ecfm"]
    for m in models:
        if not np.array_equal(data[m].tx_id.to_numpy(), ref.tx_id.to_numpy()):
            raise RuntimeError(f"{m}: test rows differ from MG-ECFM")
    rng = np.random.default_rng(SEED)
    out = {"run_dir": (str(run_dir.relative_to(ROOT)) if run_dir.is_relative_to(ROOT) else str(run_dir)), "n_test": int(len(ref)), "n_fraud": int(ref.y.sum()),
           "fraud_rate_pct": 100 * float(ref.y.mean()), "fraud_value": float(ref.amount[ref.y == 1].sum()),
           "n_windows": int(ref.window.nunique()),
           "window_rows": {"min": int(ref.groupby("window").size().min()),
                           "max": int(ref.groupby("window").size().max())},
           "models": {}}
    pw, curves = {}, []
    for m in models:
        d = data[m]
        r = pooled(d)
        pw[m] = per_window(d)
        r["window_pr_auc_mean"] = float(pw[m].pr_auc.mean())
        r["window_pr_auc_std"] = float(pw[m].pr_auc.std())
        r["window_brier_mean"] = float(d.assign(se=(d.p - d.y) ** 2).groupby("window").se.mean().mean())
        r["own_policy"] = own_policy(d)
        r["cost_curve"] = cost_curve(d)
        for v in r["cost_curve"].values():
            if v:
                v["_lbw"] = v.pop("_loss_by_window")
        if m != "mg_ecfm":
            r["boot_pr_auc_vs_ours"] = block_bootstrap_diff(ref, d, rng)
            r["mcnemar_vs_ours"] = mcnemar(ref.y.to_numpy(), ref.yhat.to_numpy(), d.yhat.to_numpy())
        out["models"][m] = r
        c = full_curve(d)
        c.insert(0, "model", m)
        curves.append(c)
    pd.concat(curves).to_csv(run_dir / "cost_curve_points.csv", index=False)

    others = [m for m in models if m != "mg_ecfm"]
    # McNemar, Holm over the baseline comparisons.
    adj = holm({m: out["models"][m]["mcnemar_vs_ours"]["p_two_sided"] for m in others})
    for m in others:
        out["models"][m]["mcnemar_vs_ours"]["p_holm"] = adj[m]
    # Per-window one-sided Wilcoxon (H1: MG-ECFM higher), Holm over the baselines; median difference as effect.
    tests = {}
    for metric in ("pr_auc", "f1"):
        raw, eff = {}, {}
        for m in others:
            a, b = pw["mg_ecfm"][metric], pw[m][metric]
            ok = a.notna() & b.notna() & (a != b)
            raw[m] = float(wilcoxon(a[ok], b[ok], alternative="greater").pvalue) if ok.sum() else 1.0
            eff[m] = float((a[ok] - b[ok]).median()) if ok.sum() else float("nan")
        adj = holm(raw)
        tests[metric] = {m: {"p_raw": raw[m], "p_holm": adj[m], "median_diff": eff[m],
                             "windows_won": int((pw["mg_ecfm"][metric] > pw[m][metric]).sum()),
                             "windows_lost": int((pw["mg_ecfm"][metric] < pw[m][metric]).sum()),
                             "windows_tied_or_nan": int(len(pw[m]) - (pw["mg_ecfm"][metric] > pw[m][metric]).sum()
                                                        - (pw["mg_ecfm"][metric] < pw[m][metric]).sum())}
                         for m in others}
    out["wilcoxon_one_sided"] = tests
    # Window-block bootstrap of the saving at equal intervention caps.
    rng_l = np.random.default_rng(SEED + 1)
    wins = ref.window.unique()
    boot = {}
    for cap in BUDGETS:
        k = f"{cap:.2f}"
        mine = out["models"]["mg_ecfm"]["cost_curve"][k]
        if mine is None:
            continue
        ours = mine["_lbw"].reindex(wins, fill_value=0.0).to_numpy()
        boot[k] = {}
        for m in others:
            other = out["models"][m]["cost_curve"][k]
            if other is None:
                continue
            oth = other["_lbw"].reindex(wins, fill_value=0.0).to_numpy()
            diffs = np.array([(oth[i] - ours[i]).sum() for i in
                              (rng_l.integers(0, len(wins), len(wins)) for _ in range(N_BOOT))])
            boot[k][m] = {"saving": float((oth - ours).sum()),
                          "saving_pct_of_other": 100 * float((oth - ours).sum() / oth.sum()),
                          "ci95": [float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))],
                          "p_one_sided": float((diffs <= 0).mean())}
    out["cost_curve_bootstrap"] = boot
    out["router_hindsight"] = hindsight_fixed_price(preds[preds.model == "mg_ecfm"])
    for m in models:
        for v in out["models"][m]["cost_curve"].values():
            if v:
                v.pop("_lbw", None)
    pw_tab = pd.concat({m: pw[m].pr_auc for m in models}, axis=1)
    pw_tab["n_rows"] = ref.groupby("window").size()
    pw_tab["n_fraud"] = ref.groupby("window").y.sum()
    pw_tab.to_csv(run_dir / "window_pr_auc.csv")
    (run_dir / "paper_analysis.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    t = pd.DataFrame({m: {k: out["models"][m][k] for k in
                          ("pr_auc", "roc_auc", "precision", "recall", "f1", "brier", "recall_at_fpr_1pct",
                           "window_pr_auc_mean", "window_brier_mean")} for m in models}).T
    print(t.to_string(float_format=lambda v: f"{v:.4f}"))
    print(json.dumps({m: out["models"][m].get("boot_pr_auc_vs_ours") for m in others}, indent=1))
    print(json.dumps({m: out["models"][m].get("mcnemar_vs_ours") for m in others}, indent=1))
    print(json.dumps(tests, indent=1))
    print(json.dumps(boot, indent=1))
    print(json.dumps({m: out["models"][m]["own_policy"] for m in models}, indent=1))
    print(json.dumps({m: {k: (v["net_loss"] if v else None) for k, v in out["models"][m]["cost_curve"].items()}
                      for m in models}, indent=1))


if __name__ == "__main__":
    main((ROOT / sys.argv[1]).resolve())
