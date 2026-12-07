"""Full MG-ECFM pipeline at intervention budgets rho = 1 %, 3 %, 5 % (seed 42).

rho = 3 % is the main run; 1 % and 5 % are re-runs with --intervention-budget, same data and seed.
For each run: the router's realised intervention rate and loss on the whole test stream, and its
gain over the best fixed price chosen with hindsight at the router's own rate (analyze_run).

Run:  python paper/experiments/budget_sweep_summary.py
Out:  reports/paper_runs/v2/budget_sweep/summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper" / "experiments"))

from analyze_run import hindsight_fixed_price  # noqa: E402

V2 = ROOT / "reports/paper_runs/v2"
RUNS = {"paysim": {0.01: V2 / "budget_sweep/paysim_rho0.01", 0.03: V2 / "paysim_parts/mg_ecfm",
                   0.05: V2 / "budget_sweep/paysim_rho0.05"},
        "ieee_cis": {0.01: V2 / "budget_sweep/ieee_cis_rho0.01", 0.03: V2 / "ieee_cis_parts/mg_ecfm",
                     0.05: V2 / "budget_sweep/ieee_cis_rho0.05"}}


def main() -> None:
    out = {}
    for ds, runs in RUNS.items():
        out[ds] = {}
        for rho, run in runs.items():
            man = json.loads((run / "drift_evaluation_manifest.json").read_text())
            d = pd.read_csv(run / "drift_evaluation_predictions.csv")
            d = d[d.model == "mg_ecfm"]
            h = hindsight_fixed_price(d)
            best = h["best_fixed_at_router_rate"]
            out[ds][f"{rho:.2f}"] = {
                "run_dir": str(run.relative_to(ROOT)).replace("\\", "/"),
                "selected_gamma_b": man["fit_reports"]["mg_ecfm"]["router_selection"]["selected_gamma_b"],
                "router_rate_pct": 100 * h["router_intervention_rate"], "router_loss": h["router_net_loss"],
                "best_fixed_at_router_rate": best,
                "router_gain_vs_hindsight_pct": 100 * (best["net_loss"] - h["router_net_loss"]) / best["net_loss"]}
            print(ds, rho, {k: v for k, v in out[ds][f"{rho:.2f}"].items() if k != "best_fixed_at_router_rate"})
    dst = V2 / "budget_sweep/summary.json"
    dst.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote", dst)


if __name__ == "__main__":
    main()
