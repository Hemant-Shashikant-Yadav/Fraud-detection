#!/usr/bin/env bash
# Paper v2 runs (router with decision-time price updates; IEEE-CIS full file with standard features).
# Sequential (15 GB machine). From the repository root:  bash paper/experiments/run_v2_local.sh
# PaySim baselines are not re-run: their code and data are unchanged, so their predictions
# are taken from reports/paper_runs/paysim_fast (v1) and merged with the new MG-ECFM part.
set -eu
export MG_ECFM_DEVICE=${MG_ECFM_DEVICE:-cpu} PYTHONIOENCODING=utf-8
R=reports/paper_runs; V2=$R/v2
mkdir -p $V2/paysim_parts/mg_ecfm $V2/paysim_parts/baselines_v1 $V2/ieee_cis_parts $V2/paysim_fast_ablation
done_() { [ -f "$1" ] && echo "[skip] $1"; }

echo "[$(date +%H:%M)] 1 PaySim MG-ECFM (new router)"
done_ $V2/paysim_parts/mg_ecfm/drift_evaluation_manifest.json || \
  python experiments/run_drift_eval.py --source paysim --sample-rows 2000000 --models mg_ecfm \
    --output $V2/paysim_parts/mg_ecfm/drift_evaluation_results.csv > $V2/paysim_parts/mg_ecfm/run.log 2>&1

echo "[$(date +%H:%M)] 2 merge with v1 baselines + analysis + recovery"
python - <<'PY'
import json, pandas as pd, pathlib
src = pathlib.Path("reports/paper_runs/paysim_fast"); dst = pathlib.Path("reports/paper_runs/v2/paysim_parts/baselines_v1")
p = pd.read_csv(src/"drift_evaluation_predictions.csv"); p[p.model != "mg_ecfm"].to_csv(dst/"drift_evaluation_predictions.csv", index=False)
r = pd.read_csv(src/"drift_evaluation_results.csv"); r[r.model != "mg_ecfm"].to_csv(dst/"drift_evaluation_results.csv", index=False)
m = json.loads((src/"drift_evaluation_manifest.json").read_text())
m["models"] = [x for x in m["models"] if x != "mg_ecfm"]
m["fit_reports"] = {k: v for k, v in m["fit_reports"].items() if k != "mg_ecfm"}
m["summary"] = [s for s in m["summary"] if s["model"] != "mg_ecfm"]
m["runtime_seconds"] = sum(v.get("fit_seconds", 0) for v in m["fit_reports"].values())
(dst/"drift_evaluation_manifest.json").write_text(json.dumps(m, indent=2))
PY
python paper/experiments/merge_runs.py $V2/paysim_fast $V2/paysim_parts/mg_ecfm $V2/paysim_parts/baselines_v1
python paper/experiments/analyze_run.py $V2/paysim_fast > $V2/paysim_fast/analysis.log 2>&1
python paper/experiments/recovery_diagnosis.py $V2/paysim_fast > $V2/paysim_fast/recovery.log 2>&1

echo "[$(date +%H:%M)] 3 IEEE-CIS full file, all models"
for m in mg_ecfm bp1 bp2 bp3 bp4; do
  d=$V2/ieee_cis_parts/$m; mkdir -p $d
  done_ $d/drift_evaluation_manifest.json || \
    python experiments/run_drift_eval.py --source ieee_cis --models $m \
      --output $d/drift_evaluation_results.csv > $d/run.log 2>&1
  echo "[$(date +%H:%M)]   ieee $m done"
done
python paper/experiments/merge_runs.py $V2/ieee_cis_full $V2/ieee_cis_parts/{mg_ecfm,bp1,bp2,bp3,bp4}
python paper/experiments/analyze_run.py $V2/ieee_cis_full > $V2/ieee_cis_full/analysis.log 2>&1

echo "[$(date +%H:%M)] 4 PaySim ablation"
done_ $V2/paysim_fast_ablation/ablation_study_results.csv || \
  python experiments/run_ablation_study.py --source paysim --sample-rows 2000000 \
    --output $V2/paysim_fast_ablation/ablation_study_results.csv > $V2/paysim_fast_ablation/run.log 2>&1
echo "[$(date +%H:%M)] done"
