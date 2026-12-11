#!/usr/bin/env bash
# Full-data PaySim runs (all 6,362,620 rows, no sampling), resumable, one command.
#
#   cd "<repository root>"
#   bash paper/experiments/run_full_paysim.sh
#
# Run it again after a crash or reboot: finished steps are skipped (each step writes a
# .done marker only when it exits successfully) and the interrupted step starts again.
# A failed step is logged and the script goes on with the next one; run it again later to retry.
# Progress, with times and each model's headline numbers: $OUT/progress.log
#
# Order (cheap and most useful first; BP3 is by far the slowest, so it runs last):
#   1  seed 42: MG-ECFM, BP1, BP2, BP4
#   2  ablation (MG-ECFM arms)
#   3  MG-ECFM seeds 1-4
#   4  seed 42: BP3
#   5  merge the five seed-42 models + analysis + recovery diagnosis (needs all five)
#   6  BP1, BP2, BP4 seeds 1-2
#
# Optional environment variables:
#   OUT=...            output folder              (default reports/paper_runs/v3_full_gpu)
#   MG_ECFM_DEVICE=cpu run every model on the CPU (default auto: the NVIDIA GPU when
#                      PyTorch has CUDA; the k-NN search then picks CPU or GPU per index)
#   MG_DEVICE=cpu      device for MG-ECFM and its ablation (default cpu: they are fast on
#                      the CPU and this keeps them identical to the earlier CPU runs)
#   SAMPLE_ROWS=N      draw N rows instead of the full log (only for a quick test of this script)
#   SKIP="bp3 ..."     step names to skip, e.g. SKIP="bp3 bp_seeds"
#   MG_SEEDS="1 2 3 4"  BP_SEEDS="1 2"
set -u -o pipefail
cd "$(dirname "$0")/../.."
export MG_ECFM_DEVICE=${MG_ECFM_DEVICE:-auto} PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1

OUT=${OUT:-reports/paper_runs/v3_full_gpu}
SAMPLE_ROWS=${SAMPLE_ROWS:-}
SKIP=" ${SKIP:-} "
MG_SEEDS=${MG_SEEDS:-"1 2 3 4"}
MG_DEVICE=${MG_DEVICE:-cpu}
BP_SEEDS=${BP_SEEDS:-"1 2"}
SAMPLE_ARG=()
[ -n "$SAMPLE_ROWS" ] && SAMPLE_ARG=(--sample-rows "$SAMPLE_ROWS")
mkdir -p "$OUT"
LOG="$OUT/progress.log"
FAILED=()

note() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
skipped() { case "$SKIP" in *" $1 "*) return 0 ;; esac; return 1; }

# step NAME DIR CMD...  : run CMD once; log to DIR/run.log; mark DIR/.done on success
step() {
  local name=$1 dir=$2; shift 2
  if skipped "$name"; then note "SKIP  $name (in SKIP)"; return 0; fi
  if [ -f "$dir/.done" ]; then note "DONE  $name (already finished, skipped)"; return 0; fi
  mkdir -p "$dir"
  note "START $name -> $dir"
  local t0=$SECONDS
  if "$@" > "$dir/run.log" 2>&1; then
    date '+%Y-%m-%d %H:%M:%S' > "$dir/.done"
    note "OK    $name in $(( (SECONDS - t0) / 60 )) min"
    grep -E '^\[fit\]|^ *(mg_ecfm|bp[1-4]) +[0-9.]' "$dir/run.log" | sed 's/^/        /' | tee -a "$LOG" || true
  else
    FAILED+=("$name")
    note "FAIL  $name after $(( (SECONDS - t0) / 60 )) min (see $dir/run.log); continuing"
    tail -5 "$dir/run.log" | sed 's/^/        /' | tee -a "$LOG"
  fi
}

drift() {  # drift NAME MODEL SEED
  local d=$OUT/paysim_parts/$1 dev=$MG_ECFM_DEVICE
  [ "$2" = mg_ecfm ] && dev=$MG_DEVICE
  step "$1" "$d" env MG_ECFM_DEVICE="$dev" python experiments/run_drift_eval.py --source paysim "${SAMPLE_ARG[@]}" \
    --models "$2" --seed "$3" --output "$d/drift_evaluation_results.csv"
}

note "===== run_full_paysim.sh started (OUT=$OUT, SAMPLE_ROWS=${SAMPLE_ROWS:-all}) ====="

note "--- 1  seed 42: MG-ECFM, BP1, BP2, BP4"
for m in mg_ecfm bp1 bp2 bp4; do drift "$m" "$m" 42; done

note "--- 2  ablation"
step ablation "$OUT/paysim_ablation" env MG_ECFM_DEVICE="$MG_DEVICE" python experiments/run_ablation_study.py --source paysim "${SAMPLE_ARG[@]}" \
  --output "$OUT/paysim_ablation/ablation_study_results.csv"

note "--- 3  MG-ECFM seeds: $MG_SEEDS"
if ! skipped mg_seeds; then for s in $MG_SEEDS; do drift "mg_ecfm_seed$s" mg_ecfm "$s"; done; fi

note "--- 4  seed 42: BP3"
drift bp3 bp3 42

note "--- 5  merge + analysis"
parts=()
for m in mg_ecfm bp1 bp2 bp3 bp4; do [ -f "$OUT/paysim_parts/$m/.done" ] && parts+=("$OUT/paysim_parts/$m"); done
if [ ${#parts[@]} -eq 5 ]; then
  rm -f "$OUT/paysim_full/.done"   # always re-merge, so a re-run of any model is picked up
  step merge "$OUT/paysim_full" python paper/experiments/merge_runs.py "$OUT/paysim_full" "${parts[@]}"
  step analysis "$OUT/paysim_full/analysis" python paper/experiments/analyze_run.py "$OUT/paysim_full"
  step recovery "$OUT/paysim_full/recovery" python paper/experiments/recovery_diagnosis.py "$OUT/paysim_full"
  rm -f "$OUT/paysim_full/analysis/.done" "$OUT/paysim_full/recovery/.done"
else
  note "WAIT  merge needs all five seed-42 models; finished: ${#parts[@]}/5 (run the script again later)"
fi

note "--- 6  baseline seeds: $BP_SEEDS"
if ! skipped bp_seeds; then
  for s in $BP_SEEDS; do for m in bp1 bp2 bp4; do drift "${m}_seed$s" "$m" "$s"; done; done
fi

if [ ${#FAILED[@]} -eq 0 ]; then
  note "===== finished; no failures in this pass ====="
else
  note "===== finished with failures: ${FAILED[*]} (run the script again to retry them) ====="
fi
