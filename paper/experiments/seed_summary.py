"""MG-ECFM across model seeds (42 = the paper's run, plus 1-4); data sample fixed.

PaySim uses the same 2,000,000-row sample (sample seed 42) for every model seed,
so every seed is scored on the same test stream as the baselines (seed 42).
IEEE-CIS uses all rows, so only the model seed changes.

Per seed: pooled PR-AUC / ROC-AUC / Brier, the router's intervention rate and
loss, its gain over the best fixed price chosen with hindsight, and the
equal-friction loss at each intervention cap. Each seed is also compared with
the baselines' seed-42 scores: PR-AUC rank and whether MG-ECFM has the lowest
loss at every cap.

Run:  python paper/experiments/seed_summary.py
Out:  reports/paper_runs/v2/seed_summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper" / "experiments"))

from analyze_run import hindsight_fixed_price  # noqa: E402
from experiments.compare_with_prior_work import BUDGETS, cost_curve, pooled  # noqa: E402

V2 = ROOT / "reports/paper_runs/v2"
SEEDS = [42, 1, 2, 3, 4]
SETS = {
    "paysim": {"seed42": V2 / "paysim_parts/mg_ecfm", "merged": V2 / "paysim_fast"},
    "ieee_cis": {"seed42": V2 / "ieee_cis_parts/mg_ecfm", "merged": V2 / "ieee_cis_full"},
}
BASELINES = ["bp1", "bp2", "bp3", "bp4"]


def load(run: Path, model: str = "mg_ecfm") -> pd.DataFrame:
    d = pd.read_csv(run / "drift_evaluation_predictions.csv")
    return d[d.model == model].sort_values("tx_id").reset_index(drop=True)


def caps(d: pd.DataFrame) -> dict:
    return {k: (v["net_loss"] if v else None) for k, v in cost_curve(d).items()}


def one_seed(d: pd.DataFrame, base: dict) -> dict:
    m = pooled(d)
    h = hindsight_fixed_price(d)
    best = h["best_fixed_at_router_rate"]
    c = caps(d)
    lowest = {k: all(c[k] is not None and (base[b]["caps"][k] is None or c[k] < base[b]["caps"][k])
                     for b in BASELINES) for k in c}
    pr_rank = 1 + sum(base[b]["pr_auc"] > m["pr_auc"] for b in BASELINES)
    return {"pr_auc": m["pr_auc"], "roc_auc": m["roc_auc"], "brier": m["brier"],
            "router_rate_pct": 100 * h["router_intervention_rate"], "router_loss": h["router_net_loss"],
            "router_gain_vs_hindsight_pct": 100 * (best["net_loss"] - h["router_net_loss"]) / best["net_loss"],
            "cap_loss": c, "lowest_loss_at_cap": lowest, "pr_auc_rank_of_5": int(pr_rank)}


def spread(vals):
    v = np.asarray([x for x in vals if x is not None], float)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if v.size > 1 else 0.0,
            "min": float(v.min()), "max": float(v.max()), "n": int(v.size)}


def main() -> None:
    out = {"seeds": SEEDS, "caps": [f"{b:.2f}" for b in BUDGETS], "datasets": {}}
    for name, cfg in SETS.items():
        merged = pd.read_csv(cfg["merged"] / "drift_evaluation_predictions.csv")
        base = {}
        for b in BASELINES:
            d = merged[merged.model == b].sort_values("tx_id").reset_index(drop=True)
            base[b] = {"pr_auc": pooled(d)["pr_auc"], "caps": caps(d)}
        runs = {42: cfg["seed42"]} | {s: V2 / f"seeds/{name}_seed{s}" for s in SEEDS[1:]}
        per = {}
        ref_ids = None
        for s, run in runs.items():
            d = load(run)
            ids = d.tx_id.to_numpy()
            if ref_ids is None:
                ref_ids = ids
            elif not np.array_equal(ids, ref_ids):
                raise SystemExit(f"{name} seed {s}: test stream differs from seed 42")
            per[s] = one_seed(d, base)
            print(name, s, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in per[s].items()
                            if k not in ("cap_loss", "lowest_loss_at_cap")}, flush=True)
        keys = ["pr_auc", "roc_auc", "brier", "router_rate_pct", "router_loss", "router_gain_vs_hindsight_pct"]
        summ = {k: spread([per[s][k] for s in SEEDS]) for k in keys}
        summ["cap_loss"] = {k: spread([per[s]["cap_loss"][k] for s in SEEDS]) for k in out["caps"]}
        summ["seeds_lowest_loss_at_every_cap"] = int(sum(all(per[s]["lowest_loss_at_cap"].values()) for s in SEEDS))
        summ["seeds_lowest_loss_at_cap"] = {k: int(sum(per[s]["lowest_loss_at_cap"][k] for s in SEEDS))
                                            for k in out["caps"]}
        summ["pr_auc_rank_of_5"] = [per[s]["pr_auc_rank_of_5"] for s in SEEDS]
        out["datasets"][name] = {"per_seed": {str(s): per[s] for s in SEEDS}, "summary": summ,
                                 "baselines_seed42": base}
    dst = V2 / "seed_summary.json"
    dst.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote", dst)


if __name__ == "__main__":
    main()
