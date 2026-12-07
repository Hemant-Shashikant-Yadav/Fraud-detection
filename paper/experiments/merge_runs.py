"""Merge per-model drift-evaluation runs into one run folder.

On Colab each model is run as its own job (``--models mg_ecfm`` etc.) so a
disconnect loses at most one model. All jobs use the same data, seed and
split, so their outputs can be stacked:

    python paper/experiments/merge_runs.py OUT_DIR PART_DIR [PART_DIR ...]

Writes OUT_DIR/drift_evaluation_{results,predictions}.csv and
OUT_DIR/drift_evaluation_manifest.json. The split summaries of all parts must
be identical (same rows, same frauds), otherwise the merge stops.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

MODEL_ORDER = ["mg_ecfm", "bp1", "bp2", "bp3", "bp4"]


def main(out_dir: Path, parts: list[Path]) -> None:
    res, pred, mans = [], [], []
    for p in parts:
        res.append(pd.read_csv(p / "drift_evaluation_results.csv"))
        pred.append(pd.read_csv(p / "drift_evaluation_predictions.csv"))
        mans.append(json.loads((p / "drift_evaluation_manifest.json").read_text(encoding="utf-8")))
    ref = mans[0]["splits"]
    for p, m in zip(parts, mans):
        if m["splits"] != ref:
            raise SystemExit(f"split summary of {p} differs from {parts[0]}; parts are not comparable")
    models = [m for man in mans for m in man["models"]]
    if len(set(models)) != len(models):
        raise SystemExit(f"a model appears in more than one part: {models}")
    order = {m: i for i, m in enumerate(MODEL_ORDER)}
    models = sorted(models, key=lambda m: order.get(m, 99))
    merged = dict(mans[0])
    merged["models"] = models
    merged["fit_reports"] = {k: v for man in mans for k, v in man.get("fit_reports", {}).items()}
    merged["runtime_seconds"] = sum(float(man.get("runtime_seconds", 0.0)) for man in mans)
    merged["summary"] = [row for man in mans for row in (man.get("summary") or [])] \
        if isinstance(mans[0].get("summary"), list) else mans[0].get("summary")
    merged["merged_from"] = [str(p) for p in parts]
    for man in mans:
        if man["models"] == ["mg_ecfm"] or "mg_ecfm" in man["models"]:
            merged["service_path"] = man.get("service_path")
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(res, ignore_index=True).to_csv(out_dir / "drift_evaluation_results.csv", index=False)
    pd.concat(pred, ignore_index=True).to_csv(out_dir / "drift_evaluation_predictions.csv", index=False)
    (out_dir / "drift_evaluation_manifest.json").write_text(json.dumps(merged, indent=2), encoding="utf-8")
    print(f"merged {models} -> {out_dir}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]), [Path(a) for a in sys.argv[2:]])
