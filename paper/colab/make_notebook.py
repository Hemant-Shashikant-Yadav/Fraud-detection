"""Writes paper/colab/MG_ECFM_Colab_T4.ipynb (run: python paper/colab/make_notebook.py).

Code comes from GitHub (branch paper-v2-runs); data comes from Google Drive
(MyDrive/fraud_data/data/raw/...). Every cell is plain Python (no shell magics
with $-expansion), so it behaves the same on every Colab image.
"""
import json
from pathlib import Path

cells = []


def md(t):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)})


def code(t):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": t.strip("\n").splitlines(True)})


md("""
# MG-ECFM paper runs on Colab (T4 GPU)

**Before you start:** Runtime → Change runtime type → **T4 GPU**.

* Code: cloned from GitHub, branch `paper-v2-runs`.
* Data: read from Google Drive, `MyDrive/fraud_data/data/raw/` (`paysim/`, `ieee_cis/`).
* Results: every job writes to the Colab disk (`/content/runs`) and, once it finishes, is copied to
  `MyDrive/fraud_data/runs/`. If Google Drive disconnects, the notebook remounts it and keeps going.
  Finished jobs are skipped, so after a runtime reset just do **Runtime → Run all** again.

Run the cells in order (or Run all). Cell 5 is a 5-minute GPU test on a small slice of IEEE-CIS;
if it fails, stop and send the error shown there.
""")

md("## 1. GPU check")
code("""
import subprocess
print(subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv'],
                     capture_output=True, text=True).stdout or 'NO GPU - set Runtime > Change runtime type > T4 GPU')
""")

md("## 2. Mount Google Drive and check the data files")
code("""
from google.colab import drive
drive.mount('/content/drive')

from pathlib import Path
DATA = Path('/content/drive/MyDrive/fraud_data/data')
OUT = Path('/content/drive/MyDrive/fraud_data/runs')   # finished results are copied here
LOCAL = Path('/content/runs')                          # jobs write here (the Colab disk)
OUT.mkdir(parents=True, exist_ok=True)

NEEDED = {
    'paysim':   ['PS_20174392719_1491204439457_log.csv'],
    'ieee_cis': ['train_transaction.csv', 'train_identity.csv'],
}
missing = []
for sub, files in NEEDED.items():
    for f in files:
        p = DATA / 'raw' / sub / f
        print(('OK      ' if p.is_file() else 'MISSING ') + str(p),
              f'({p.stat().st_size / 1e6:.0f} MB)' if p.is_file() else '')
        if not p.is_file():
            missing.append(str(p))
if missing:
    raise FileNotFoundError('Upload these files to Google Drive first:\\n' + '\\n'.join(missing))
""")

md("## 3. Get the code from GitHub and copy the data to the local disk")
code("""
import os, shutil, subprocess
REPO = 'https://github.com/Hemant-Shashikant-Yadav/Fraud-detection.git'
BRANCH = 'paper-v2-runs'
CODE = Path('/content/mg_ecfm')

def sh(*cmd, cwd=None):
    r = subprocess.run(list(cmd), cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(' '.join(cmd) + '\\n' + r.stdout + r.stderr)
    return r.stdout.strip()

if (CODE / '.git').is_dir():
    sh('git', 'fetch', '-q', 'origin', BRANCH, cwd=CODE)
    sh('git', 'reset', '-q', '--hard', f'origin/{BRANCH}', cwd=CODE)
else:
    if CODE.exists():
        shutil.rmtree(CODE)
    sh('git', 'clone', '-q', '--depth', '1', '-b', BRANCH, REPO, str(CODE))
print('code at commit:', sh('git', 'log', '--oneline', '-1', cwd=CODE))

# Raw CSVs -> local disk (reading 1 GB from Drive inside the run is slow and can time out).
for sub, files in NEEDED.items():
    dst_dir = CODE / 'data' / 'raw' / sub
    dst_dir.mkdir(parents=True, exist_ok=True)
    for f in files:
        src, dst = DATA / 'raw' / sub / f, dst_dir / f
        if not dst.is_file() or dst.stat().st_size != src.stat().st_size:
            print('copying', f, '...', flush=True)
            shutil.copyfile(src, dst)
        print('ready  ', dst)
os.chdir(CODE)
""")

md("## 4. Python packages")
code("""
# Colab already has torch (CUDA), xgboost, scikit-learn, scipy, pandas and pyarrow.
# Only torch_geometric is added; nothing is pinned, so no session restart is needed.
import sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'torch_geometric'], check=True)
import torch, xgboost, sklearn, numpy, pandas
print('torch', torch.__version__, '| cuda', torch.cuda.is_available(),
      '| xgboost', xgboost.__version__, '| sklearn', sklearn.__version__,
      '| numpy', numpy.__version__, '| pandas', pandas.__version__)
assert torch.cuda.is_available(), 'No GPU: Runtime > Change runtime type > T4 GPU, then Run all again'
""")

md("## 5. Job runner and a short GPU test (about 5 minutes)")
code("""
import time
MODELS = ['mg_ecfm', 'bp1', 'bp2', 'bp3', 'bp4']
# MG-ECFM (and its ablation) runs on the CPU: it is fast, and its temporal graph memory is a
# sequential CPU store. The four baselines, which are the slow part, run on the GPU.
DEVICE = {'mg_ecfm': 'cpu', 'bp1': 'cuda', 'bp2': 'cuda', 'bp3': 'cuda', 'bp4': 'cuda'}

LOCAL.mkdir(parents=True, exist_ok=True)
try:   # stop jobs left running by an interrupted cell, so two copies never share the CPU/GPU
    subprocess.run(['pkill', '-f', 'experiments/run_'], check=False)
except FileNotFoundError:
    pass

def drive_ok():
    try:
        OUT.mkdir(parents=True, exist_ok=True); next(OUT.iterdir(), None); return True
    except OSError:
        return False

def ensure_drive():
    \"\"\"Remount Google Drive if it dropped (OSError 107: Transport endpoint is not connected).\"\"\"
    if drive_ok():
        return True
    print('Google Drive is disconnected - remounting ...', flush=True)
    try:
        drive.flush_and_unmount()
    except Exception:
        pass
    try:
        drive.mount('/content/drive', force_remount=True)
    except Exception as e:
        print('remount failed:', e)
    return drive_ok()

def save_to_drive(folder, mark=True):
    \"\"\"Copy a folder under LOCAL to the same place under OUT; '.saved' marks a complete copy.\"\"\"
    rel = Path(folder).relative_to(LOCAL)
    for attempt in range(3):
        try:
            if ensure_drive():
                shutil.copytree(LOCAL / rel, OUT / rel, dirs_exist_ok=True)
                if mark:
                    (OUT / rel / '.saved').touch()
                return True
        except OSError as e:
            print('copy to Drive failed:', e)
        time.sleep(15)
    print(f'WARNING: {rel} is only on the Colab disk for now; cell 8 copies everything again.')
    return False

# Jobs finished in an earlier session come back from Drive and are skipped. A folder counts as
# finished if it has '.saved' or, from the older notebook, the manifest (always written last).
if ensure_drive():
    done_dirs = {m.parent for m in OUT.rglob('.saved')}
    done_dirs |= {m.parent for m in OUT.rglob('drift_evaluation_manifest.json')}
    for d in sorted(done_dirs):
        shutil.copytree(d, LOCAL / d.relative_to(OUT), dirs_exist_ok=True)
        print('restored from Drive:', d.relative_to(OUT))

def job(name, args, done_file, show_every=60, device='cuda'):
    \"\"\"Run one script as its own process; skip if done_file exists; save the result to Drive.\"\"\"
    ENV = dict(os.environ, MG_ECFM_DEVICE=device, PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1',
               PYTHONPATH=str(CODE))
    done = Path(done_file)
    if done.exists():
        print(f'[skip] {name}  ({done.name} exists)'); return
    log = LOCAL / 'logs' / f'{name}.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); print(f'[run ] {name}  (device: {device})', flush=True)
    p = None
    try:
        with open(log, 'w') as fh:
            p = subprocess.Popen([sys.executable] + args, stdout=fh, stderr=subprocess.STDOUT,
                                 env=ENV, cwd=CODE)
            last = 0
            while p.poll() is None:
                time.sleep(5)
                if time.time() - last > show_every:
                    last = time.time()
                    tail = log.read_text(errors='ignore').strip().splitlines()[-1:] or ['']
                    print(f'   {(time.time() - t0) / 60:5.1f} min | {tail[0][:150]}', flush=True)
    finally:
        if p is not None and p.poll() is None:   # cell stopped by hand or by an error
            p.kill(); print(f'[stop] {name}', flush=True)
    ok = p.returncode == 0 and done.exists()
    save_to_drive(log.parent, mark=False)
    if ok:
        save_to_drive(done.parent)
    print(f'[{"ok" if ok else "FAIL"}] {name} in {(time.time() - t0) / 60:.1f} min   log: {log}', flush=True)
    if not ok:
        print(log.read_text(errors='ignore')[-4000:])
        raise RuntimeError(f'{name} failed - see the log above')

SMOKE = LOCAL / 'smoke_ieee_40k_v2'
small = ['experiments/run_drift_eval.py', '--source', 'ieee_cis', '--max-rows', '40000', '--n-windows', '10']
job('smoke_mg_ecfm', small + ['--models', 'mg_ecfm', '--output', str(SMOKE / 'mg' / 'drift_evaluation_results.csv')],
    SMOKE / 'mg' / 'drift_evaluation_manifest.json', show_every=30, device='cpu')
job('smoke_baselines', small + ['--models', 'bp1', 'bp2', 'bp3', 'bp4',
                                '--output', str(SMOKE / 'bp' / 'drift_evaluation_results.csv')],
    SMOKE / 'bp' / 'drift_evaluation_manifest.json', show_every=30, device='cuda')
job('smoke_merge', ['paper/experiments/merge_runs.py', str(SMOKE / 'all'), str(SMOKE / 'mg'), str(SMOKE / 'bp')],
    SMOKE / 'all' / 'drift_evaluation_manifest.json', device='cpu')
job('smoke_analysis', ['paper/experiments/analyze_run.py', str(SMOKE / 'all')], SMOKE / 'all' / 'paper_analysis.json',
    device='cpu')
print('GPU test passed.')
""")

md("""
## 6. IEEE-CIS: all 590,540 transactions, all five models

Locally on a laptop CPU this took about 75 minutes (BP4 alone about 35).
""")
code("""
for m in MODELS:
    d = LOCAL / 'ieee_cis_parts' / m
    job(f'ieee_{m}', ['experiments/run_drift_eval.py', '--source', 'ieee_cis', '--models', m,
                      '--output', str(d / 'drift_evaluation_results.csv')],
        d / 'drift_evaluation_manifest.json', device=DEVICE[m])
parts = [str(LOCAL / 'ieee_cis_parts' / m) for m in MODELS]
job('ieee_merge', ['paper/experiments/merge_runs.py', str(LOCAL / 'ieee_cis_full')] + parts,
    LOCAL / 'ieee_cis_full' / 'drift_evaluation_manifest.json')
job('ieee_analysis', ['paper/experiments/analyze_run.py', str(LOCAL / 'ieee_cis_full')],
    LOCAL / 'ieee_cis_full' / 'paper_analysis.json')
""")

md("""
## 7. PaySim (2-million-row sample): MG-ECFM with the new router, and the ablation

The baselines' code and data did not change, so their earlier predictions stay valid and are not
re-run here. Set `RERUN_PAYSIM_BASELINES = True` to re-run them on the GPU as well
(CARE-GNN took 10 hours on the laptop CPU).
""")
code("""
RERUN_PAYSIM_BASELINES = False
ps_models = MODELS if RERUN_PAYSIM_BASELINES else ['mg_ecfm']
for m in ps_models:
    d = LOCAL / 'paysim_parts' / m
    job(f'paysim_{m}', ['experiments/run_drift_eval.py', '--source', 'paysim', '--sample-rows', '2000000',
                        '--models', m, '--output', str(d / 'drift_evaluation_results.csv')],
        d / 'drift_evaluation_manifest.json', device=DEVICE[m])
job('paysim_ablation', ['experiments/run_ablation_study.py', '--source', 'paysim', '--sample-rows', '2000000',
                        '--output', str(LOCAL / 'paysim_fast_ablation' / 'ablation_study_results.csv')],
    LOCAL / 'paysim_fast_ablation' / 'ablation_study_results.csv', device='cpu')
if RERUN_PAYSIM_BASELINES:
    parts = [str(LOCAL / 'paysim_parts' / m) for m in MODELS]
    job('paysim_merge', ['paper/experiments/merge_runs.py', str(LOCAL / 'paysim_fast')] + parts,
        LOCAL / 'paysim_fast' / 'drift_evaluation_manifest.json')
    job('paysim_analysis', ['paper/experiments/analyze_run.py', str(LOCAL / 'paysim_fast')],
        LOCAL / 'paysim_fast' / 'paper_analysis.json')
    job('paysim_recovery', ['paper/experiments/recovery_diagnosis.py', str(LOCAL / 'paysim_fast')],
        LOCAL / 'paysim_fast' / 'recovery_diagnosis.json')
""")

md("## 8. Pack the results into `MyDrive/fraud_data/runs.zip`")
code("""
archive = shutil.make_archive('/content/runs', 'zip', root_dir=LOCAL.parent, base_dir=LOCAL.name)
print(archive, f'{Path(archive).stat().st_size / 1e6:.1f} MB')
for attempt in range(3):
    try:
        if ensure_drive():
            shutil.copyfile(archive, OUT.parent / 'runs.zip'); print('saved', OUT.parent / 'runs.zip'); break
    except OSError as e:
        print('copy to Drive failed:', e); time.sleep(15)
else:
    from google.colab import files
    files.download(archive)   # Drive is unreachable: download the zip in the browser instead
""")

nb = {"cells": cells,
      "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = Path(__file__).with_name("MG_ECFM_Colab_T4.ipynb")
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out)
