"""Checks a reviewer is likely to ask for, all on the saved seed-42 test scores (no retraining).

Same protocol as router_replay.py: window 1 is a label-free burn-in, labels of window j are released
before window j + 1 + delay (delay = 1), and windows 2..W are evaluated. For every detector and
rho in {1, 3, 5} %:

  A. Simple online controllers, label-free, same cost matrix and actions as the router:
       * rolling-price: before each window the price is re-fitted (bisection, theta = 0) so that the
         Bayes rule would have met rho on the most recent >= POOL_MIN scores;
       * rolling top-rho score: Hold every transaction whose score is above the (1 - rho) quantile
         of the most recent >= POOL_MIN scores (amount-blind; the usual "review the top x %" rule).
  B. Window-block bootstrap (N_BOOT resamples of the evaluated windows) of the router's saving
     against each comparator, and of MG-ECFM + router against each baseline + router.
  C. The router with the intercept shift switched off (theta fixed at 0; price still updated at
     decision time), to measure what the shift contributes.
  D. Calibration fairness: every detector's scores are re-calibrated with isotonic regression on
     the labelled windows 1-5; the equal-friction loss at each cap is then compared on windows
     7-50 (window 5's labels are released before window 7) with and without re-calibration.

Run:  python paper/experiments/reviewer_checks.py
Out:  reports/paper_runs/v2/reviewer_checks.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper" / "experiments"))

from analyze_run import hindsight_fixed_price  # noqa: E402
from experiments.compare_with_prior_work import cost_curve, realised_loss  # noqa: E402
from experiments.run_drift_eval import select_budget_step  # noqa: E402
from router_replay import DELAY, EPS, GRID, MODELS, RULE, RUNS, make_router, stream  # noqa: E402

BUDGETS = [0.01, 0.03, 0.05]
POOL_MIN = 500
N_BOOT = 2000
CAL_WINDOWS = 5
RNG_SEED = 42


def router_actions(d: pd.DataFrame, rho: float, shift: bool = True) -> np.ndarray:
    y, p, a, w = d.y.to_numpy(int), np.clip(d.p.to_numpy(float), 0, 1), d.amount.to_numpy(float), d.window.to_numpy()
    burn = w == np.unique(w)[0]
    ctrl, router = make_router(rho)
    select_budget_step(ctrl, p[burn], a[burn], GRID, rule=RULE, horizon=int((~burn).sum()), epsilon=EPS)
    if not shift:
        ctrl.calibration_shift = False
    act = np.zeros(len(d), np.int64)
    act[burn] = ctrl.decide_batch(p[burn], a[burn])
    return stream(ctrl, router, y, p, a, w, 1, act, [(1 + DELAY, np.flatnonzero(burn))])


def recent_pool(w: np.ndarray, wins: np.ndarray, k: int) -> np.ndarray:
    """Rows of windows k-1, k-2, ... until at least POOL_MIN rows (label-free)."""
    j = k - 1
    mask = w == wins[j]
    while mask.sum() < POOL_MIN and j > 0:
        j -= 1
        mask |= w == wins[j]
    return np.flatnonzero(mask)


def rolling_price_actions(d: pd.DataFrame, rho: float) -> np.ndarray:
    p, a, w = np.clip(d.p.to_numpy(float), 0, 1), d.amount.to_numpy(float), d.window.to_numpy()
    wins = np.unique(w)
    ctrl, _ = make_router(rho)
    ctrl.calibration_shift = False
    act = np.zeros(len(d), np.int64)
    for k in range(1, len(wins)):
        pool = recent_pool(w, wins, k)
        ctrl.warm_start(p[pool], a[pool])
        idx = np.flatnonzero(w == wins[k])
        act[idx] = ctrl.decide_batch(p[idx], a[idx])
    return act


def rolling_score_actions(d: pd.DataFrame, rho: float) -> np.ndarray:
    p, w = d.p.to_numpy(float), d.window.to_numpy()
    wins = np.unique(w)
    act = np.zeros(len(d), np.int64)
    for k in range(1, len(wins)):
        t = np.quantile(p[recent_pool(w, wins, k)], 1.0 - rho)
        idx = np.flatnonzero(w == wins[k])
        act[idx] = np.where(p[idx] > t, 2, 0)     # Hold
    return act


def hindsight_actions(sub: pd.DataFrame) -> tuple[np.ndarray, dict]:
    h = hindsight_fixed_price(sub)
    best = h["best_fixed_at_router_rate"]
    ctrl, _ = make_router(0.03)
    ctrl.calibration_shift = False
    ctrl._eta = best["eta"]
    return ctrl.decide_batch(np.clip(sub.p.to_numpy(float), 0, 1), sub.amount.to_numpy(float)), best


def summarise(act: np.ndarray, sub: pd.DataFrame) -> dict:
    loss = realised_loss(act, sub.y.to_numpy(), sub.amount.to_numpy())
    return {"intervention_rate_pct": 100 * float((act >= 1).mean()), "net_loss": float(loss.sum()),
            "_by_window": pd.Series(loss).groupby(sub.window.to_numpy()).sum()}


def boot_saving(lw_a: pd.Series, lw_b: pd.Series, rng) -> dict:
    """Saving of a relative to b, % of b's loss, with a window-block bootstrap CI."""
    a, b = lw_a.to_numpy(), lw_b.reindex(lw_a.index).to_numpy()
    est = 100 * (b.sum() - a.sum()) / b.sum()
    idx = rng.integers(0, a.size, size=(N_BOOT, a.size))
    sa, sb = a[idx].sum(1), b[idx].sum(1)
    bs = 100 * (sb - sa) / sb
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"saving_pct": float(est), "ci95": [float(lo), float(hi)], "p_one_sided": float((bs <= 0).mean()),
            "significant": bool(lo > 0 or hi < 0)}


def calibration_check(data: dict) -> dict:
    out = {}
    for m, d in data.items():
        w = d.window.to_numpy()
        wins = np.unique(w)
        cal = d[np.isin(w, wins[:CAL_WINDOWS])]
        ev = d[w >= wins[CAL_WINDOWS + 1]].copy()
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(cal.p, cal.y)
        rec = ev.copy()
        rec["p"] = np.clip(iso.predict(ev.p), 0, 1)
        brier = lambda q: float(np.mean((q.p - q.y) ** 2))
        out[m] = {"raw": {k: (v["net_loss"] if v else None) for k, v in cost_curve(ev).items()},
                  "recalibrated": {k: (v["net_loss"] if v else None) for k, v in cost_curve(rec).items()},
                  "brier_raw": brier(ev), "brier_recalibrated": brier(rec),
                  "n_cal_rows": int(len(cal)), "n_cal_frauds": int(cal.y.sum()), "n_eval": int(len(ev))}
    caps = list(out["mg_ecfm"]["raw"])
    for kind in ("raw", "recalibrated"):
        out[f"mg_lowest_{kind}"] = {c: all(out["mg_ecfm"][kind][c] < out[b][kind][c] for b in MODELS[1:]) for c in caps}
    best_bp = {c: min(MODELS[1:], key=lambda b: out[b]["recalibrated"][c]) for c in caps}
    out["gap_to_best_recalibrated_bp_pct"] = {
        c: 100 * (out[best_bp[c]]["recalibrated"][c] - out["mg_ecfm"]["recalibrated"][c]) / out[best_bp[c]]["recalibrated"][c]
        for c in caps}
    out["best_recalibrated_bp"] = best_bp
    return out


def main() -> None:
    rng = np.random.default_rng(RNG_SEED)
    out = {"protocol": __doc__.split("Run:")[0].strip(), "budgets": BUDGETS, "pool_min": POOL_MIN,
           "n_boot": N_BOOT, "datasets": {}}
    for name, run in RUNS.items():
        t0 = time.time()
        preds = pd.read_csv(run / "drift_evaluation_predictions.csv")
        data = {m: preds[preds.model == m].sort_values(["window", "tx_id"]).reset_index(drop=True) for m in MODELS}
        ds = {"models": {}, "cross_detector": {}}
        windows = {}
        for m in MODELS:
            d = data[m]
            ev = (d.window != d.window.min()).to_numpy()
            sub = d.loc[ev].reset_index(drop=True)
            ds["models"][m] = {}
            for rho in BUDGETS:
                acts = {"router": router_actions(d, rho), "router_no_shift": router_actions(d, rho, shift=False),
                        "rolling_price": rolling_price_actions(d, rho), "rolling_top_score": rolling_score_actions(d, rho)}
                res = {k: summarise(v[ev], sub) for k, v in acts.items()}
                s2 = sub.copy()
                s2["action"] = acts["router"][ev]
                h_act, best = hindsight_actions(s2)
                res["hindsight_fixed_price"] = summarise(h_act, sub)
                res["hindsight_fixed_price"]["eta"] = best["eta"]
                cmp_ = {k: boot_saving(res["router"]["_by_window"], res[k]["_by_window"], rng)
                        for k in ("router_no_shift", "rolling_price", "rolling_top_score", "hindsight_fixed_price")}
                windows[(m, rho)] = res["router"]["_by_window"]
                ds["models"][m][f"{rho:.2f}"] = {
                    "controllers": {k: {kk: vv for kk, vv in v.items() if kk != "_by_window"} for k, v in res.items()},
                    "router_saving_vs": cmp_}
                line = " | ".join(f"{k} {v['intervention_rate_pct']:.2f}% {v['net_loss']:,.0f}" for k, v in res.items())
                print(f"{name:8s} {m:7s} rho={rho:.2f}  {line}", flush=True)
                print("      router saving vs: " + "; ".join(
                    f"{k} {v['saving_pct']:+.1f}% [{v['ci95'][0]:+.1f}, {v['ci95'][1]:+.1f}]" for k, v in cmp_.items()), flush=True)
        for rho in BUDGETS:
            ds["cross_detector"][f"{rho:.2f}"] = {b: boot_saving(windows[("mg_ecfm", rho)], windows[(b, rho)], rng)
                                                  for b in MODELS[1:]}
        ds["calibration_fairness"] = calibration_check(data)
        print(name, "cross-detector (MG-ECFM+router vs BP+router, rho=3%):",
              {b: round(v["saving_pct"], 1) for b, v in ds["cross_detector"]["0.03"].items()}, flush=True)
        print(name, "calibration fairness:", {k: v for k, v in ds["calibration_fairness"].items() if k.startswith(("mg_", "gap", "best"))}, flush=True)
        ds["seconds"] = time.time() - t0
        out["datasets"][name] = ds
    from runs import out as out_path
    dst = out_path("reviewer_checks.json")
    dst.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote", dst)


if __name__ == "__main__":
    main()
