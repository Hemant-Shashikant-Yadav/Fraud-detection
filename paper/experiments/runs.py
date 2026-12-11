"""Where the paper's runs live (one place, used by every analysis script).

Two run sets; choose with the environment variable PAPER_RUNS (default "v4"):

  v3  MG-ECFM with the earlier "closest" step-size rule. PaySim: full log, run
      2026-12-10/11 by run_full_paysim.sh (reports/paper_runs/v3_full_gpu/);
      IEEE-CIS: 2026-12-06/07 runs (reports/paper_runs/v2/).
  v4  MG-ECFM with the Proposition-1 ("horizon") step-size rule, run by
      run_router_v4.sh into reports/paper_runs/v4_router/. The baselines do not
      use the router and are not re-run: PaySim baselines from v3, IEEE-CIS
      baselines from v2.

Summaries written by the analysis scripts go to <run set>/summaries/.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "reports/paper_runs/v2"
V3 = ROOT / "reports/paper_runs/v3_full_gpu"
V4 = ROOT / "reports/paper_runs/v4_router"
RUN_SET = os.environ.get("PAPER_RUNS", "v4").strip().lower()
if RUN_SET not in ("v3", "v4"):
    raise SystemExit("PAPER_RUNS must be v3 or v4")
HOME = V3 if RUN_SET == "v3" else V4
OUT = HOME / "summaries"

if RUN_SET == "v3":
    MERGED = {"paysim": V3 / "paysim_full", "ieee_cis": V2 / "ieee_cis_full"}
    ABLATION = {"paysim": V3 / "paysim_ablation"}
else:
    MERGED = {"paysim": V4 / "paysim_full", "ieee_cis": V4 / "ieee_cis_full"}
    ABLATION = {"paysim": V4 / "paysim_ablation"}


def _baseline_part(dataset: str, model: str, seed: int) -> Path:
    if dataset == "paysim":
        return V3 / "paysim_parts" / (model if seed == 42 else f"{model}_seed{seed}")
    if seed == 42:
        return V2 / "ieee_cis_parts" / model
    return V2 / "seeds" / f"ieee_cis_{model}_seed{seed}"


def part(dataset: str, model: str, seed: int = 42) -> Path:
    """Run folder of one model and seed."""
    if model != "mg_ecfm":
        return _baseline_part(dataset, model, seed)
    if RUN_SET == "v4":
        return V4 / f"{dataset}_parts" / ("mg_ecfm" if seed == 42 else f"mg_ecfm_seed{seed}")
    if dataset == "paysim":
        return V3 / "paysim_parts" / ("mg_ecfm" if seed == 42 else f"mg_ecfm_seed{seed}")
    return V2 / "ieee_cis_parts" / "mg_ecfm" if seed == 42 else V2 / "seeds" / f"ieee_cis_seed{seed}"


def budget_run(dataset: str, rho: float) -> Path:
    if abs(rho - 0.03) < 1e-12:
        return part(dataset, "mg_ecfm")
    if RUN_SET == "v4":
        root = V4 / "budget_sweep"
    else:
        root = V3 / "budget_sweep" if dataset == "paysim" else V2 / "budget_sweep"
    return root / f"{dataset}_rho{rho:.2f}"


MG_SEEDS = [42, 1, 2, 3, 4]
BP_SEEDS = {"paysim": {"bp1": [42, 1, 2], "bp2": [42, 1, 2], "bp3": [42], "bp4": [42, 1, 2]},
            "ieee_cis": {b: [42, 1, 2] for b in ("bp1", "bp2", "bp3", "bp4")}}


def out(name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    return OUT / name
