"""Why published PaySim scores are often near-perfect: random splits and balance columns.

One XGBoost model (the paper's fast settings: 120 trees, depth 4, learning rate 0.05) on the full
PaySim log with plain raw features, under four setups:

  split   x  balance columns (oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest)
  random 80/20 (stratified, seed 42)   |   by time (train steps 1-631, test steps 632-743 = the
                                            paper's test period)

Base features in every setup: log amount, transaction type (one-hot) and hour of day. The balance
columns are recorded after the transaction, so they reveal whether the money actually left the
account; the paper removes them. This script only illustrates the effect; it is not part of the
paper's pipeline.

Run:  python paper/experiments/leakage_demo.py
Out:  reports/paper_runs/v2/leakage_demo.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/paysim/PS_20174392719_1491204439457_log.csv"
BAL = ["oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
TEST_START = 632
SEED = 42


def main() -> None:
    raw = pd.read_csv(RAW, usecols=["step", "type", "amount", "isFraud"] + BAL)
    X = pd.get_dummies(raw["type"], prefix="type", dtype=np.float32)
    X["log_amount"] = np.log1p(raw["amount"]).astype(np.float32)
    X["hour"] = (raw["step"] % 24).astype(np.float32)
    for c in BAL:
        X[c] = raw[c].astype(np.float32)
    y = raw["isFraud"].to_numpy()
    base = [c for c in X.columns if c not in BAL]
    idx = np.arange(len(raw))
    tr_r, te_r = train_test_split(idx, test_size=0.2, stratify=y, random_state=SEED)
    tr_t, te_t = idx[raw.step.to_numpy() < TEST_START], idx[raw.step.to_numpy() >= TEST_START]
    out = {"n_rows": int(len(raw)), "n_frauds": int(y.sum()), "model": "XGBoost 120 trees, depth 4, lr 0.05",
           "setups": {}}
    for split, (tr, te) in {"random": (tr_r, te_r), "time": (tr_t, te_t)}.items():
        for bal in (False, True):
            cols = base + (BAL if bal else [])
            t0 = time.time()
            m = XGBClassifier(n_estimators=120, max_depth=4, learning_rate=0.05, tree_method="hist",
                              n_jobs=-1, random_state=SEED, eval_metric="aucpr")
            m.fit(X.iloc[tr][cols], y[tr])
            p = m.predict_proba(X.iloc[te][cols])[:, 1]
            key = f"{split}_split_{'with' if bal else 'without'}_balances"
            out["setups"][key] = {"pr_auc": float(average_precision_score(y[te], p)),
                                  "roc_auc": float(roc_auc_score(y[te], p)),
                                  "f1_at_0.5": float(f1_score(y[te], (p >= 0.5).astype(int))),
                                  "n_train": int(len(tr)), "n_test": int(len(te)), "test_frauds": int(y[te].sum()),
                                  "seconds": time.time() - t0}
            print(key, {k: round(v, 4) if isinstance(v, float) else v for k, v in out["setups"][key].items()}, flush=True)
    dst = ROOT / "reports/paper_runs/v2/leakage_demo.json"
    dst.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote", dst)


if __name__ == "__main__":
    main()
