"""Why TD-TPF recovers nothing on the PaySim 2M sample (paper, Section V-E).

Replays, case by case, the recovery accounting of
``experiments/run_ablation_study.py::recovery_accounting`` for the frauds that
MG-ECFM approved or stepped up in the drift evaluation, and records for each
case the edge class, the detection delay, whether detection fell inside the
24 h window, how many onward hops the taint reached and how much value was
still liquid or had exited. A second pass sets every detection delay to the
step-up alert delay (1 h) to show what recovery could do with immediate
detection on this data.

Run:  python paper/experiments/recovery_diagnosis.py reports/paper_runs/paysim_fast
Output: <run_dir>/recovery_diagnosis.json
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.run_drift_eval import SEED, load_configs, make_loss, prepare_splits  # noqa: E402
from src.closed_loop.verification_queue import LatencyModel  # noqa: E402
from src.conformal.loss_functions import Action  # noqa: E402
from src.recovery.action_simulator import RecoverySimulator  # noqa: E402
from src.recovery.tainted_flow import EDGE_INTERNAL, EdgeSchema, TaintedFlowTracker  # noqa: E402


def main(run_dir: Path) -> None:
    hp, pc = load_configs()
    loss_fn = make_loss(pc)
    beta = loss_fn.costs.beta_bypass
    preds = pd.read_csv(run_dir / "drift_evaluation_predictions.csv")
    pr = preds[preds.model == "mg_ecfm"].reset_index(drop=True)
    sp = json.loads((run_dir / "drift_evaluation_manifest.json").read_text())["splits"]
    rows = sp.get("sample_rows")            # None = the full log; the same sample as the run otherwise
    splits = prepare_splits("paysim", 50, pc, None, None, sample_rows=rows,
                            sample_seed=sp.get("sample_seed") or SEED)
    if not np.array_equal(np.sort(splits.test["tx_id"].to_numpy()), np.sort(pr.tx_id.unique())):
        raise SystemExit("recovery_diagnosis: data sample differs from the run's test stream")
    canon = splits.canonical
    tracker = TaintedFlowTracker.from_frame(canon, "canonical", schema=EdgeSchema.by_name("paysim"),
                                            **TaintedFlowTracker.config_kwargs(hp, pc))
    sim = RecoverySimulator.from_config(tracker, hp, pc)
    latency = LatencyModel.from_config(hp, pc)
    y, act = pr.y.to_numpy().astype(int), pr.action.to_numpy().astype(int)
    elig = np.flatnonzero((y == 1) & (act <= int(Action.STEP_UP)))
    out = {"n_frauds": int(y.sum()), "n_eligible": int(elig.size),
           "n_approved": int(((y == 1) & (act == int(Action.APPROVE))).sum()),
           "n_stepped_up": int(((y == 1) & (act == int(Action.STEP_UP))).sum())}
    for mode in ("as_run", "immediate_1h"):
        rng = np.random.default_rng([SEED, 24])
        cases = []
        for i in elig:
            stepped = act[i] == int(Action.STEP_UP)
            delay = 1.0 if (stepped or mode == "immediate_1h") else float(latency.sample(1, rng)[0])
            edge = tracker.edge(int(pr.tx_id[i]))
            kind = tracker.schema.classify(edge, tracker.external_accounts)
            rec = {"tx_type": str(edge.tx_type).upper(), "edge_kind": kind, "stepped": bool(stepped),
                   "delay_h": delay, "amount": float(edge.amount)}
            if kind != EDGE_INTERNAL or edge.amount <= 0:
                rec.update({"traceable": False, "within_window": None, "recovered": 0.0, "max_hop": 0,
                            "n_tainted_nodes": 0, "liquid": 0.0, "exited": 0.0})
            else:
                res = sim.simulate(edge, edge.tau + delay)
                tr = res.trace
                rec.update({"traceable": True, "within_window": bool(res.within_window),
                            "recovered": float((beta if stepped else 1.0) * res.recovered),
                            "max_hop": int(max(tr.min_hop().values())) if tr is not None else 0,
                            "n_tainted_nodes": int(len(tr.node_taint())) if tr is not None else 0,
                            "liquid": float(sum(tr.liquid_recoverable().values())) if tr is not None else 0.0,
                            "exited": float(tr.exited_total) if tr is not None else 0.0})
            cases.append(rec)
        df = pd.DataFrame(cases)
        tr = df[df.traceable]
        out[mode] = {
            "n_untraceable": int((~df.traceable).sum()),
            "untraceable_by_type": dict(Counter(df.loc[~df.traceable, "tx_type"])),
            "n_traceable": int(len(tr)),
            "traceable_by_type": dict(Counter(tr.tx_type)),
            "traceable_within_window": int(tr.within_window.sum()) if len(tr) else 0,
            "traceable_delay_h_median": float(tr.delay_h.median()) if len(tr) else None,
            "traced_with_onward_hop": int((tr.max_hop >= 1).sum()) if len(tr) else 0,
            "max_hop_distribution": {int(k): int(v) for k, v in tr.max_hop.value_counts().items()},
            "liquid_value": float(tr.liquid.sum()), "exited_value": float(tr.exited.sum()),
            "recovered_value": float(df.recovered.sum()),
            "n_recovered_cases": int((df.recovered > 0).sum()),
        }
    (run_dir / "recovery_diagnosis.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main((ROOT / sys.argv[1]).resolve())
