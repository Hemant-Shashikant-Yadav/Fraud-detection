"""IEEE-CIS: MG-ECFM (seeds 42, 1-4) against BP1-BP4 (seeds 42, 1, 2).

Round 2 compared five MG-ECFM seeds with the baselines' seed-42 run only. Here the
baselines vary too. All runs use every IEEE-CIS row, so the test stream is the same
for every model and seed (checked on tx_id).

Per model and seed: pooled PR-AUC, equal-friction loss at each intervention cap,
and the router replay at rho = 3 % (same protocol as router_replay.py, windows 2..W).
Robustness of "MG-ECFM has the lowest loss at cap c":
  * pairwise: share of (MG-ECFM seed, baseline seed) pairs where MG-ECFM is lower;
  * strict: MG-ECFM's worst seed is below every baseline's best seed.

Run:  python paper/experiments/baseline_seed_summary.py
Out:  reports/paper_runs/v2/baseline_seed_summary.json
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

from experiments.compare_with_prior_work import BUDGETS, cost_curve, pooled  # noqa: E402
from router_replay import replay  # noqa: E402

V2 = ROOT / "reports/paper_runs/v2"
MG_SEEDS = [42, 1, 2, 3, 4]
BP_SEEDS = [42, 1, 2]
BASELINES = ["bp1", "bp2", "bp3", "bp4"]
RHO = 0.03


def run_dir(model: str, seed: int) -> Path:
    if seed == 42:
        return V2 / "ieee_cis_full"
    return V2 / (f"seeds/ieee_cis_seed{seed}" if model == "mg_ecfm" else f"seeds/ieee_cis_{model}_seed{seed}")


def load(model: str, seed: int) -> pd.DataFrame:
    d = pd.read_csv(run_dir(model, seed) / "drift_evaluation_predictions.csv")
    return d[d.model == model].sort_values("tx_id").reset_index(drop=True)


def spread(vals) -> dict:
    v = np.asarray(vals, float)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if v.size > 1 else 0.0,
            "min": float(v.min()), "max": float(v.max()), "n": int(v.size)}


def main() -> None:
    caps = [f"{b:.2f}" for b in BUDGETS]
    per: dict = {}
    ref = None
    for model in ["mg_ecfm"] + BASELINES:
        per[model] = {}
        for s in (MG_SEEDS if model == "mg_ecfm" else BP_SEEDS):
            d = load(model, s)
            ids = d.tx_id.to_numpy()
            if ref is None:
                ref = ids
            elif not np.array_equal(ids, ref):
                raise SystemExit(f"{model} seed {s}: test stream differs")
            c = cost_curve(d)
            r = replay(d, RHO)
            per[model][s] = {"pr_auc": pooled(d)["pr_auc"],
                             "cap_loss": {k: (v["net_loss"] if v else None) for k, v in c.items()},
                             "router_rate_pct": r["router"]["intervention_rate_pct"],
                             "router_loss": r["router"]["net_loss"],
                             "router_gain_vs_hindsight_pct": r["router_gain_vs_hindsight_pct"]}
            print(model, s, round(per[model][s]["pr_auc"], 4), per[model][s]["cap_loss"],
                  round(per[model][s]["router_loss"]), flush=True)

    summ = {}
    for model, rows in per.items():
        summ[model] = {"pr_auc": spread([r["pr_auc"] for r in rows.values()]),
                       "router_loss": spread([r["router_loss"] for r in rows.values()]),
                       "router_rate_pct": spread([r["router_rate_pct"] for r in rows.values()]),
                       "router_gain_vs_hindsight_pct": spread([r["router_gain_vs_hindsight_pct"] for r in rows.values()]),
                       "cap_loss": {k: spread([r["cap_loss"][k] for r in rows.values()]) for k in caps}}

    mg = per["mg_ecfm"]
    robust = {}
    for k in caps:
        pairs = wins = 0
        strict = True
        for b in BASELINES:
            for sm in mg.values():
                for sb in per[b].values():
                    pairs += 1
                    wins += sm["cap_loss"][k] < sb["cap_loss"][k]
            strict &= summ["mg_ecfm"]["cap_loss"][k]["max"] < summ[b]["cap_loss"][k]["min"]
        robust[k] = {"pairwise_win_share": wins / pairs, "pairs": pairs, "mg_worst_below_every_baseline_best": bool(strict),
                     "closest_baseline_by_mean": min(BASELINES, key=lambda b: summ[b]["cap_loss"][k]["mean"])}
    pr_rank = {s: 1 + sum(summ[b]["pr_auc"]["mean"] > per["mg_ecfm"][s]["pr_auc"] for b in BASELINES) for s in MG_SEEDS}
    out = {"rho": RHO, "caps": caps, "mg_seeds": MG_SEEDS, "bp_seeds": BP_SEEDS,
           "per_seed": {m: {str(s): v for s, v in rows.items()} for m, rows in per.items()},
           "summary": summ, "mg_lowest_at_cap": robust, "mg_pr_auc_rank_vs_baseline_means": pr_rank}
    dst = V2 / "baseline_seed_summary.json"
    dst.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({"summary": summ, "mg_lowest_at_cap": robust, "pr_rank": pr_rank}, indent=1))
    print("wrote", dst)


if __name__ == "__main__":
    main()
