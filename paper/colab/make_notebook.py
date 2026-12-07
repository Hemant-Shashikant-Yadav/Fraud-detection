"""Writes paper/colab/MG_ECFM_Colab_T4.ipynb (run: python paper/colab/make_notebook.py)."""
import json
from pathlib import Path

cells = []
def md(t): cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)})
def code(t): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                           "source": t.strip("\n").splitlines(True)})

md("""
# MG-ECFM paper runs on Colab (T4 GPU)

Runtime: **Runtime -> Change runtime type -> T4 GPU**.

The code is cloned from GitHub (branch `paper-v2-runs`). Upload only the data to Google Drive, folder `MyDrive/mg_ecfm/`:

| File | From |
|---|---|
| `data/paysim/PS_20174392719_1491204439457_log.csv` | Kaggle dataset *ealaxi/paysim1* |
| `data/ieee_cis/train_transaction.csv`, `data/ieee_cis/train_identity.csv` | Kaggle competition *ieee-fraud-detection* |

Every job writes into `MyDrive/mg_ecfm/runs/` and is skipped when its output already exists,
so after a disconnect just run all cells again. Each model is a separate job.
When everything is done, download `MyDrive/mg_ecfm/runs.zip` and unzip it into `reports/paper_runs/` locally.
""")
code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv
""")
code("""
from google.colab import drive
drive.mount('/content/drive')
DRIVE = '/content/drive/MyDrive/mg_ecfm'
OUT = f'{DRIVE}/runs'
import os; os.makedirs(OUT, exist_ok=True)
""")
code("""
# Code from GitHub + data copied to the local Colab disk (much faster than reading from Drive).
REPO = 'https://github.com/Hemant-Shashikant-Yadav/Fraud-detection.git'
BRANCH = 'paper-v2-runs'
!rm -rf /content/mg_ecfm && git clone -q --depth 1 -b $BRANCH $REPO /content/mg_ecfm
!cd /content/mg_ecfm && git log --oneline -1
!mkdir -p /content/mg_ecfm/data/raw/paysim /content/mg_ecfm/data/raw/ieee_cis
!cp -n "$DRIVE/data/paysim/"*.csv /content/mg_ecfm/data/raw/paysim/
!cp -n "$DRIVE/data/ieee_cis/"*.csv /content/mg_ecfm/data/raw/ieee_cis/
!ls -la /content/mg_ecfm/data/raw/*
""")
code("""
# Torch with CUDA is preinstalled on Colab. Versions pinned to the local run where it matters.
!pip -q install "xgboost==3.4.1" "scikit-learn==1.7.2" "torch_geometric==2.8.1" scipy pyarrow
import torch, xgboost; print(torch.__version__, torch.cuda.is_available(), xgboost.__version__)
""")
code("""
import subprocess, time, pathlib, os
os.chdir('/content/mg_ecfm')
ENV = dict(os.environ, MG_ECFM_DEVICE='cuda', PYTHONIOENCODING='utf-8')

def job(name, args, done_file):
    done = pathlib.Path(done_file)
    if done.exists():
        print(f'[skip] {name}: {done} exists'); return
    log = pathlib.Path(OUT) / 'logs' / f'{name}.log'; log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); print(f'[run ] {name} ...', flush=True)
    with open(log, 'w') as fh:
        r = subprocess.run(['python'] + args, stdout=fh, stderr=subprocess.STDOUT, env=ENV)
    print(f'[{"ok" if r.returncode == 0 else "FAIL"}] {name} in {(time.time()-t0)/60:.1f} min  (log: {log})')
    if r.returncode != 0:
        print(open(log).read()[-3000:]); raise SystemExit(name + ' failed')

MODELS = ['mg_ecfm', 'bp1', 'bp2', 'bp3', 'bp4']
""")
md("""
## 1. IEEE-CIS: full 590,540 transactions, standard features (all five models)
""")
code("""
for m in MODELS:
    d = f'{OUT}/ieee_cis_parts/{m}'
    job(f'ieee_{m}', ['experiments/run_drift_eval.py', '--source', 'ieee_cis', '--models', m,
                      '--output', f'{d}/drift_evaluation_results.csv'],
        f'{d}/drift_evaluation_manifest.json')
parts = [f'{OUT}/ieee_cis_parts/{m}' for m in MODELS]
job('ieee_merge', ['paper/experiments/merge_runs.py', f'{OUT}/ieee_cis_full'] + parts,
    f'{OUT}/ieee_cis_full/drift_evaluation_manifest.json')
job('ieee_analysis', ['paper/experiments/analyze_run.py', f'{OUT}/ieee_cis_full'],
    f'{OUT}/ieee_cis_full/paper_analysis.json')
""")
md("""
## 2. PaySim (2M-row sample): MG-ECFM with the new router, and the ablation

The baselines' code and data are unchanged, so their earlier predictions stay valid.
Set `RERUN_PAYSIM_BASELINES = True` to re-run them on the GPU anyway (CARE-GNN is the slow one).
""")
code("""
RERUN_PAYSIM_BASELINES = False
ps_models = MODELS if RERUN_PAYSIM_BASELINES else ['mg_ecfm']
for m in ps_models:
    d = f'{OUT}/paysim_parts/{m}'
    job(f'paysim_{m}', ['experiments/run_drift_eval.py', '--source', 'paysim', '--sample-rows', '2000000',
                        '--models', m, '--output', f'{d}/drift_evaluation_results.csv'],
        f'{d}/drift_evaluation_manifest.json')
job('paysim_ablation', ['experiments/run_ablation_study.py', '--source', 'paysim', '--sample-rows', '2000000',
                        '--output', f'{OUT}/paysim_fast_ablation/ablation_study_results.csv'],
    f'{OUT}/paysim_fast_ablation/ablation_study_results.csv')
if RERUN_PAYSIM_BASELINES:
    parts = [f'{OUT}/paysim_parts/{m}' for m in MODELS]
    job('paysim_merge', ['paper/experiments/merge_runs.py', f'{OUT}/paysim_fast'] + parts,
        f'{OUT}/paysim_fast/drift_evaluation_manifest.json')
    job('paysim_analysis', ['paper/experiments/analyze_run.py', f'{OUT}/paysim_fast'],
        f'{OUT}/paysim_fast/paper_analysis.json')
    job('paysim_recovery', ['paper/experiments/recovery_diagnosis.py', f'{OUT}/paysim_fast'],
        f'{OUT}/paysim_fast/recovery_diagnosis.json')
""")
md("""
## 3. Package the results
""")
code("""
!cd "$DRIVE" && rm -f runs.zip && zip -qr runs.zip runs -x "runs/*/service*" && ls -la runs.zip
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = Path(__file__).with_name("MG_ECFM_Colab_T4.ipynb")
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out)
