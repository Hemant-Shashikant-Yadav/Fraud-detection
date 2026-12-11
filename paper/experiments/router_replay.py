"""Replays the MG-ECFM decision layer (v2 budgeted Bayes router) on saved test scores.

Two questions, one protocol:
  * detector-agnostic: does the router lower the loss of *any* detector's scores
    (MG-ECFM and BP1-BP4), compared with the best fixed price chosen with hindsight?
  * budget sweep: does it track the budget rho for rho = 1 %, 3 %, 5 %?

Protocol (the same for every detector; no label is used to set the router):
  * window 1 of the test stream is a label-free burn-in. The price step size is
    selected and the price warm-started on its scores exactly as the pipeline
    does on the operating split (``select_budget_step``); theta starts at 0.
  * windows 2..W are routed one transaction at a time through the unchanged
    ``PreTransactionRouter`` (decision-time price updates). Labels of window j
    are released before window j + 1 + delay is routed (delay = 1, as in the
    pipeline) and update theta only.
  * everything is evaluated on windows 2..W. Comparators on the same rows and
    scores: a static price (the burn-in price, never updated, theta = 0), the best
    fixed price chosen with hindsight on these rows (``analyze_run``), and the
    detector's own logged policy (BP: approve/block at its threshold tau).

A check first replays MG-ECFM from its logged test-start state (price, theta,
step size) over all windows; the actions must equal the logged ones.

Run:  python paper/experiments/router_replay.py
Out:  reports/paper_runs/v2/router_replay.json
"""
from __future__ import annotations

import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper" / "experiments"))

from analyze_run import hindsight_fixed_price, own_policy  # noqa: E402
from experiments.compare_with_prior_work import realised_loss  # noqa: E402
from experiments.run_drift_eval import select_budget_step  # noqa: E402
from src.conformal.budgeted_crc import build_controller  # noqa: E402
from src.conformal.router import PreTransactionRouter  # noqa: E402

from runs import MERGED, out as out_path  # noqa: E402

RUNS = dict(MERGED)
MODELS = ["mg_ecfm", "bp1", "bp2", "bp3", "bp4"]
BUDGETS = [0.01, 0.03, 0.05]
DELAY = 1
HP = json.loads((ROOT / "configs/hyperparams.json").read_text())
PC = json.loads((ROOT / "configs/project_config.json").read_text())
GRID = HP["conformal_crc"]["budgeted_bayes"]["gamma_budget_grid"]
RULE = HP["conformal_crc"]["budgeted_bayes"].get("gamma_budget_rule", "closest")
EPS = float(HP["conformal_crc"]["budgeted_bayes"].get("budget_epsilon", 1.0))


def make_router(rho: float):
    hp = copy.deepcopy(HP)
    hp["conformal_crc"]["budgeted_bayes"]["intervention_budget"] = rho
    ctrl = build_controller(hp, PC, mode="adaptive", record_history=False)
    return ctrl, PreTransactionRouter.from_config(hp, PC, controller=ctrl)


def stream(ctrl, router, y, p, a, w, start_k: int, act: np.ndarray, pending: list) -> np.ndarray:
    """Route windows start_k.. with delayed label release (same order as the pipeline)."""
    wins = np.unique(w)
    for k in range(start_k, len(wins)):
        due = [it for it in pending if it[0] <= k]
        pending[:] = [it for it in pending if it[0] > k]
        for _, idx in sorted(due, key=lambda it: it[0]):
            ctrl.update_batch(act[idx], y[idx], a[idx], p[idx])
        idx = np.flatnonzero(w == wins[k])
        act[idx] = [int(router.route(float(p[i]), 0.0, float(a[i]), None).action) for i in idx]
        pending.append((k + 1 + DELAY, idx))
    return act


def check_exact_replay(d: pd.DataFrame, manifest: dict, results: pd.DataFrame) -> dict:
    """MG-ECFM from its logged test-start state must reproduce its logged actions."""
    sel = manifest["fit_reports"]["mg_ecfm"]["router_selection"]
    theta0 = float(results[results.model == "mg_ecfm"].sort_values("window").calibration_shift_theta.iloc[0])
    ctrl, router = make_router(HP["conformal_crc"]["budgeted_bayes"]["intervention_budget"])
    ctrl.gamma_b = float(sel["selected_gamma_b"])
    ctrl._eta = math.log1p(float(sel["nu_test_start"]))
    ctrl._theta = theta0
    y, p, a, w = d.y.to_numpy(int), d.p.to_numpy(float), d.amount.to_numpy(float), d.window.to_numpy()
    act = stream(ctrl, router, y, p, a, w, 0, np.zeros(len(d), np.int64), [])
    logged = d.action.to_numpy(int)
    return {"n": int(len(d)), "agreement": float((act == logged).mean()),
            "n_different": int((act != logged).sum())}


def replay(d: pd.DataFrame, rho: float, grid=None) -> dict:
    y, p, a, w = d.y.to_numpy(int), np.clip(d.p.to_numpy(float), 0, 1), d.amount.to_numpy(float), d.window.to_numpy()
    wins = np.unique(w)
    burn = w == wins[0]
    ctrl, router = make_router(rho)
    # label-free, window 1 only; the budget is accounted over the evaluated windows.
    # A given grid (step_size_check.py) holds the step fixed.
    sel = select_budget_step(ctrl, p[burn], a[burn], grid or GRID, rule="closest" if grid else RULE,
                             horizon=int((~burn).sum()), epsilon=EPS)
    act = np.zeros(len(d), np.int64)
    act[burn] = ctrl.decide_batch(p[burn], a[burn])              # burn-in actions (for label bookkeeping)
    eta_burn = ctrl._eta
    act = stream(ctrl, router, y, p, a, w, 1, act, [(1 + DELAY, np.flatnonzero(burn))])
    ev = ~burn
    # Static comparator: the burn-in price, frozen, theta = 0.
    sc, _ = make_router(rho)
    sc._eta, sc._theta = eta_burn, 0.0
    act_static = sc.decide_batch(p[ev], a[ev])
    sub = d.loc[ev].copy()
    sub["p"] = p[ev]
    logged = own_policy(sub)
    sub["action"] = act[ev]
    hs = hindsight_fixed_price(sub)
    hs.pop("frontier")
    r_loss, r_rate = hs["router_net_loss"], hs["router_intervention_rate"]
    best_r = hs["best_fixed_at_router_rate"]
    return {
        "rho": rho, "selected_gamma_b": sel["selected_gamma_b"], "nu_after_burn_in": float(np.expm1(eta_burn)),
        "router": {"intervention_rate_pct": 100 * r_rate, "net_loss": r_loss},
        "static_burn_in_price": {"intervention_rate_pct": 100 * float((act_static >= 1).mean()),
                                 "net_loss": float(realised_loss(act_static, y[ev], a[ev]).sum())},
        "best_fixed_hindsight_at_router_rate": best_r,
        "best_fixed_hindsight_at_rho": hs["best_fixed_at_rho"],
        "router_gain_vs_hindsight_pct": (100 * (best_r["net_loss"] - r_loss) / best_r["net_loss"]) if best_r else None,
        "own_policy": {"intervention_rate_pct": logged["intervention_rate_pct"], "net_loss": logged["net_loss"]},
    }


def main() -> None:
    out = {"protocol": __doc__.split("Run:")[0].strip(), "budgets": BUDGETS, "label_delay_windows": DELAY,
           "gamma_grid": GRID, "datasets": {}}
    for name, run in RUNS.items():
        t0 = time.time()
        preds = pd.read_csv(run / "drift_evaluation_predictions.csv")
        manifest = json.loads((run / "drift_evaluation_manifest.json").read_text())
        results = pd.read_csv(run / "drift_evaluation_results.csv")
        data = {m: preds[preds.model == m].sort_values(["window", "tx_id"]).reset_index(drop=True) for m in MODELS}
        n_ev = int((data["mg_ecfm"].window != data["mg_ecfm"].window.min()).sum())
        ds = {"run_dir": str(run.relative_to(ROOT)), "n_test": int(len(data["mg_ecfm"])), "n_evaluated": n_ev,
              "exact_replay_check": check_exact_replay(data["mg_ecfm"], manifest, results), "models": {}}
        print(name, "exact replay check:", ds["exact_replay_check"], flush=True)
        for m in MODELS:
            ds["models"][m] = {f"{r:.2f}": replay(data[m], r) for r in BUDGETS}
            for r in BUDGETS:
                q = ds["models"][m][f"{r:.2f}"]
                print(f"  {name:8s} {m:7s} rho={r:.2f}  router {q['router']['intervention_rate_pct']:.2f}% "
                      f"loss {q['router']['net_loss']:,.0f} | hindsight-same-rate "
                      f"{(q['best_fixed_hindsight_at_router_rate'] or {}).get('net_loss', float('nan')):,.0f} "
                      f"gain {q['router_gain_vs_hindsight_pct'] if q['router_gain_vs_hindsight_pct'] is None else round(q['router_gain_vs_hindsight_pct'], 1)}% | "
                      f"static {q['static_burn_in_price']['intervention_rate_pct']:.2f}% "
                      f"{q['static_burn_in_price']['net_loss']:,.0f} | own {q['own_policy']['intervention_rate_pct']:.1f}% "
                      f"{q['own_policy']['net_loss']:,.0f}", flush=True)
        ds["seconds"] = time.time() - t0
        out["datasets"][name] = ds
    dst = out_path("router_replay.json")
    dst.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote", dst)


if __name__ == "__main__":
    main()
