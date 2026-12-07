"""Router budget-tracking sensitivity (paper, Section V-C).

Fits the MG-ECFM pipeline once on the PaySim 2M sample (fast profile, the same
code path as ``experiments/run_drift_eval.py``), stops before the operating
split, and then refits (same seed) one variant at a time that differ only in the
router's dual step size ``gamma_b`` and in the label-free warm start of the
budget price. Each branch runs the operating split (block by block, as in
``MGECFMSystem.fit``) and then the 50-window test stream with a one-window
label delay.

Selection rule, fixed before the test run: the step size whose per-block
intervention rate on the OPERATING split has the smallest mean absolute
deviation from the budget rho (ties -> smaller gamma_b). The test results of
every branch are reported as a sensitivity analysis; only the selected branch
may be quoted as a tuned setting.

Run from the repository root:
    MG_ECFM_DEVICE=cpu python paper/experiments/router_sensitivity.py
Output: paper/experiments/router_sensitivity.json
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.run_drift_eval import (  # noqa: E402
    SEED, DriftEvaluator, PlattCalibrator, build_systems, load_configs, make_loss,
    prepare_splits, profile_settings, select_operating_threshold)
from src.conformal.loss_functions import Action  # noqa: E402
from src.data.causal_preprocessor import set_global_seed  # noqa: E402

OUT = Path(__file__).resolve().parent / "router_sensitivity.json"
GAMMAS = (0.001, 0.003, 0.01, 0.03)


def fit_until_operating(system, splits):
    """``MGECFMSystem.fit`` up to (not including) the operating-split pass."""
    set_global_seed(system.seed)
    if system.gate is not None:
        now = int(splits.train["step"].max())
        for rule in system.candidates:
            system.gate.submit_candidate(rule, now)
        system._replay_history(splits.train)
    system._sync_encoder()
    system.classifier.fit(splits.train, splits.calibration, rules=system.active_rules(),
                          rule_weights=system.rule_weights(), graph_epochs=system.graph_epochs,
                          ae_epochs=system.ae_epochs)
    if system.calibration == "platt":
        z = system.classifier.transform(splits.calibration)
        system.classifier.tabular.calibrator = PlattCalibrator().fit(
            system.classifier.tabular.predict_margin(z), splits.calibration["label"].to_numpy())
    if system.gate is not None:
        system._replay_history(splits.calibration)
        system._sync_encoder()
    cal = splits.calibration
    p_cal = system.classifier.predict_proba(cal)
    return p_cal, cal["amount"].to_numpy(dtype=np.float64)


def operating_pass(system, splits, rho):
    """Operating split block by block (score -> route -> feedback); returns diagnostics."""
    op = splits.operating
    steps = op["step"].to_numpy()
    block = ((steps - steps.min()) // system.gate_cycle_steps).astype(int)
    p_all, a_all, dev = [], [], []
    for b in np.unique(block):
        part = op.loc[block == b].reset_index(drop=True)
        p = system.classifier.predict_proba(part)
        acts = system._route(part, p)
        system._feedback(part, acts, p)
        p_all.append(p)
        a_all.append(acts)
        dev.append(abs(float((acts >= int(Action.STEP_UP)).mean()) - rho))
    p_op = np.concatenate(p_all)
    acts = np.concatenate(a_all)
    system.threshold_ = select_operating_threshold(op["label"].to_numpy(), p_op)
    system.is_fitted_ = True
    return p_op, {"op_intervention_rate": float((acts >= int(Action.STEP_UP)).mean()),
                  "op_mean_abs_block_deviation": float(np.mean(dev)),
                  "op_blocks": int(len(dev))}


def main() -> int:
    t0 = time.perf_counter()
    set_global_seed(SEED)
    hyperparams, pc = load_configs()
    hp, _ = profile_settings("fast", hyperparams)
    rho = float(hp["conformal_crc"]["budgeted_bayes"]["intervention_budget"])
    splits = prepare_splits("paysim", 50, pc, None, None, sample_rows=2_000_000, sample_seed=SEED)
    loss_fn = make_loss(pc)
    variants = [(g, "calibration") for g in GAMMAS] + [(g, "operating") for g in (0.001, 0.01)]
    diag, all_preds = {}, []
    # One variant at a time, each from its own seeded fit: deep copies of the fitted
    # pipeline do not fit in memory next to the original on a 16 GB machine.
    for g, warm in variants:
        t1 = time.perf_counter()
        name = f"gb{g:g}_warm-{warm}"
        s = build_systems(splits, hp, pc, None, ["mg_ecfm"], 0.10, 1, SEED)["mg_ecfm"]
        p_cal, amt_cal = fit_until_operating(s, splits)
        s.name = name
        ctrl = s.router.controller
        ctrl.gamma_b = float(g)
        ctrl.warm_start(p_cal, amt_cal)                       # label-free, as in MGECFMSystem.fit
        p_op, d = operating_pass(s, splits, rho)
        if warm == "operating":                               # label-free re-warm on the latest scores
            ctrl.warm_start(p_op, splits.operating["amount"].to_numpy(dtype=np.float64))
        d.update({"gamma_b": g, "warm_start": warm, "tau": float(s.threshold_), "nu_test_start": float(ctrl.nu)})
        _, preds = DriftEvaluator(splits, {name: s}, loss_fn).evaluate(verbose=False)
        pr = preds[preds["model"] == name]
        acts = pr["action"].to_numpy().astype(int)
        y = pr["y"].to_numpy().astype(int)
        amt = pr["amount"].to_numpy(dtype=np.float64)
        d.update({
            "test_intervention_rate": float((acts >= int(Action.STEP_UP)).mean()),
            "test_net_loss": float(loss_fn.batch(acts, y, amt).sum()),
            "test_fraud_value_stopped_pct": float(100 * (amt[(y == 1) & (acts >= int(Action.HOLD))].sum()
                                                         + (1 - loss_fn.costs.beta_bypass)
                                                         * amt[(y == 1) & (acts == int(Action.STEP_UP))].sum())
                                                  / amt[y == 1].sum()),
            "test_genuine_friction_pct": float(100 * (acts[y == 0] >= int(Action.STEP_UP)).mean()),
        })
        diag[name] = d
        all_preds.append(pr)
        print(f"[variant] {name} {time.perf_counter() - t1:.0f}s {json.dumps(d)}", flush=True)
        del s, preds, pr
        gc.collect()
    preds = pd.concat(all_preds, ignore_index=True)
    cal_only = {k: v for k, v in diag.items() if v["warm_start"] == "calibration"}
    selected = min(cal_only, key=lambda k: (round(cal_only[k]["op_mean_abs_block_deviation"], 6),
                                            cal_only[k]["gamma_b"]))
    out = {"rho": rho, "selection_rule": "min mean |block intervention rate - rho| on the operating split",
           "selected": selected, "variants": diag, "runtime_seconds": time.perf_counter() - t0}
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    preds.to_csv(OUT.with_suffix(".predictions.csv"), index=False)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
