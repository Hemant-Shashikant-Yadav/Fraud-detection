"""Single-transaction latency of the MG-ECFM authorisation path (paper, Section V).

Loads the service saved by the PaySim drift evaluation
(``--save-service models/paysim_fast_service.pkl``) and scores real PaySim
transactions from the test period (steps 632-743) one at a time with
``MGECFMService.score_transaction(explain=False)``. Two times are recorded
per transaction, both measured inside the service with ``time.perf_counter``:

* featurisation: causal features of the incoming event (``featurize``);
* authorisation: fusion scoring (graph embedding, DAE residual, KB triggers,
  calibrated XGBoost) plus budgeted CS-ACRC routing.

Scoring is what-if (the live state is not modified). Single process, CPU.

Run from the repository root:
    MG_ECFM_DEVICE=cpu python paper/experiments/latency_profile.py [--n 2000]
Output: paper/experiments/latency_profile.json
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.orchestrator.service import MGECFMService  # noqa: E402

OUT = Path(__file__).resolve().parent / "latency_profile.json"


def cpu_name() -> str:
    try:
        import subprocess
        txt = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "(Get-CimInstance Win32_Processor).Name"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        return txt or platform.processor()
    except Exception:  # pragma: no cover
        return platform.processor()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=ROOT / "models" / "paysim_fast_service.pkl")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    args.model = (ROOT / args.model).resolve()

    service = MGECFMService.load(args.model)
    raw = pd.read_csv(ROOT / "data/raw/paysim/PS_20174392719_1491204439457_log.csv",
                      usecols=["step", "type", "amount", "nameOrig", "nameDest"])
    test = raw[(raw["step"] >= 632) & (raw["step"] <= 743)]
    rows = test.sample(n=args.n + args.warmup, random_state=42)
    step = int(service.last_step) + 1
    feat_ms, auth_ms = [], []
    for i, r in enumerate(rows.itertuples(index=False)):
        out = service.score_transaction(r.nameOrig, r.nameDest, float(r.amount), r.type, step=step,
                                        explain=False)
        if i >= args.warmup:
            feat_ms.append(float(out["featurize_ms"]))
            auth_ms.append(float(out["latency_ms"]))
    f, a = np.asarray(feat_ms), np.asarray(auth_ms)

    def stats(x):
        x = x[np.isfinite(x)]
        return {"n": int(x.size), "mean": float(x.mean()), "p50": float(np.percentile(x, 50)),
                "p95": float(np.percentile(x, 95)), "p99": float(np.percentile(x, 99)),
                "max": float(x.max())} if x.size else {}

    res = {"model": str(args.model.relative_to(ROOT)), "n_scored": int(a.size), "warmup": args.warmup,
           "authorisation_ms": stats(a), "featurisation_ms": stats(f),
           "end_to_end_ms": stats(a + f) if np.isfinite(f).all() else {},
           "hardware": {"cpu": cpu_name(), "logical_cores": os.cpu_count(),
                        "python": platform.python_version(), "os": platform.platform(),
                        "torch_threads": __import__("torch").get_num_threads()}}
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
