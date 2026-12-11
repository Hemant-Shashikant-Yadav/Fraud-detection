"""Where the paper's runs live (one place, used by every analysis script).

PaySim: the full-log run (all 6,362,620 rows) of 2026-12-10/11 made by
run_full_paysim.sh, in reports/paper_runs/v3_full_gpu/.
IEEE-CIS: the 2026-12-06/07 runs in reports/paper_runs/v2/ (every row already).
Summaries written by the analysis scripts go to reports/paper_runs/v3_full_gpu/summaries/.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "reports/paper_runs/v2"
V3 = ROOT / "reports/paper_runs/v3_full_gpu"
OUT = V3 / "summaries"

MERGED = {"paysim": V3 / "paysim_full", "ieee_cis": V2 / "ieee_cis_full"}
ABLATION = {"paysim": V3 / "paysim_ablation"}


def part(dataset: str, model: str, seed: int = 42) -> Path:
    """Run folder of one model and seed (seed 42: the model's own part of the merged run)."""
    if dataset == "paysim":
        return V3 / "paysim_parts" / (model if seed == 42 else f"{model}_seed{seed}")
    if seed == 42:
        return V2 / "ieee_cis_parts" / model
    return V2 / "seeds" / (f"ieee_cis_seed{seed}" if model == "mg_ecfm" else f"ieee_cis_{model}_seed{seed}")


def budget_run(dataset: str, rho: float) -> Path:
    if abs(rho - 0.03) < 1e-12:
        return part(dataset, "mg_ecfm")
    root = V3 / "budget_sweep" if dataset == "paysim" else V2 / "budget_sweep"
    return root / f"{dataset}_rho{rho:.2f}"


MG_SEEDS = [42, 1, 2, 3, 4]
BP_SEEDS = {"paysim": {"bp1": [42, 1, 2], "bp2": [42, 1, 2], "bp3": [42], "bp4": [42, 1, 2]},
            "ieee_cis": {b: [42, 1, 2] for b in ("bp1", "bp2", "bp3", "bp4")}}


def out(name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    return OUT / name
