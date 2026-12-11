"""Diagnosis of the router's step-size selection (post hoc, after the full PaySim run).

On the full PaySim log the label-free rule that picks the budget step size gamma_b
(closest operating intervention rate to rho, see run_drift_eval.select_budget_step)
chose the largest grid value (0.03) for MG-ECFM seeds 1-3 and the smallest (0.001)
for seeds 42 and 4, and the router lost far more than the best hindsight fixed price
in the first group. This script replays the router (router_replay.replay, rho = 3 %,
window 1 = label-free burn-in, one-window label delay, windows 2..50 evaluated) on
the saved scores of every model and seed, once with the selection rule and once with
each grid value held fixed. It is a diagnosis made after seeing the test results:
none of its fixed settings is the method's reported result.

Run:  python paper/experiments/step_size_check.py
Out:  reports/paper_runs/v3_full_gpu/summaries/step_size_check.json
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

from router_replay import GRID, replay  # noqa: E402
from runs import BP_SEEDS, MG_SEEDS, out, part  # noqa: E402

RHO = 0.03
MODELS = ["mg_ecfm", "bp1", "bp2", "bp3", "bp4"]


def load(ds: str, model: str, seed: int) -> pd.DataFrame:
    d = pd.read_csv(part(ds, model, seed) / "drift_evaluation_predictions.csv")
    return d[d.model == model].sort_values("tx_id").reset_index(drop=True)


def main() -> None:
    res: dict = {"rho": RHO, "grid": GRID, "datasets": {}}
    for ds in ("paysim", "ieee_cis"):
        rows = []
        for m in MODELS:
            for s in (MG_SEEDS if m == "mg_ecfm" else BP_SEEDS[ds][m]):
                d = load(ds, m, s)
                row = {"model": m, "seed": s}
                r = replay(d, RHO)
                row["selected"] = {"gamma_b": r["selected_gamma_b"], "rate_pct": r["router"]["intervention_rate_pct"],
                                   "loss": r["router"]["net_loss"], "gain_vs_hindsight_pct": r["router_gain_vs_hindsight_pct"]}
                for g in GRID:
                    q = replay(d, RHO, grid=[g])
                    row[f"fixed_{g:g}"] = {"rate_pct": q["router"]["intervention_rate_pct"], "loss": q["router"]["net_loss"],
                                          "gain_vs_hindsight_pct": q["router_gain_vs_hindsight_pct"]}
                rows.append(row)
                print(ds, m, s, "selected", row["selected"]["gamma_b"],
                      " | ".join(f"{k}: {v['rate_pct']:.2f}% gain {v['gain_vs_hindsight_pct']:+.1f}%"
                                 for k, v in row.items() if isinstance(v, dict)), flush=True)
        summ = {}
        for key in ["selected"] + [f"fixed_{g:g}" for g in GRID]:
            gains = np.array([r[key]["gain_vs_hindsight_pct"] for r in rows], float)
            rates = np.array([r[key]["rate_pct"] for r in rows], float)
            summ[key] = {"gain_mean": float(gains.mean()), "gain_min": float(gains.min()), "gain_max": float(gains.max()),
                         "cases_beating_hindsight": int((gains > 0).sum()), "cases": int(gains.size),
                         "rate_min": float(rates.min()), "rate_max": float(rates.max())}
            mg = [r for r in rows if r["model"] == "mg_ecfm"]
            summ[key]["mg_gain_mean"] = float(np.mean([r[key]["gain_vs_hindsight_pct"] for r in mg]))
            summ[key]["mg_gain_min"] = float(np.min([r[key]["gain_vs_hindsight_pct"] for r in mg]))
        sel_counts = {f"{g:g}": int(sum(r["selected"]["gamma_b"] == g for r in rows)) for g in GRID}
        res["datasets"][ds] = {"rows": rows, "summary": summ, "selected_counts": sel_counts}
        print(ds, json.dumps(summ, indent=1), sel_counts, flush=True)
    dst = out("step_size_check.json")
    dst.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("wrote", dst)


if __name__ == "__main__":
    main()
