"""G5 spike — PPLAD on Colab / Kaggle / anywhere (browser first, no local install needed).

Runs the UNTOUCHED upstream repo github.com/infogroup502/PPLAD (IEEE TII 2025) on SKAB (shipped in-repo).

HOW TO USE (browser, today)
  colab.research.google.com  ->  New notebook  ->  paste this whole file into the first cell  ->  Run.
  (Kaggle works the same way.) It prints the version info, clones the repo, installs einops,
  writes a tkinter shim, runs a 1-epoch smoke test, then the full 3-epoch run, then parses the metrics.

HOW TO USE (local)
  python G5_spike_colab.py        # from the workspace root, with PPLAD_DIR pointing at the clone if needed

Set PPLAD_DIR to reuse an existing checkout (default: /content/PPLAD on Linux, nsr-pplad-iot on Windows).
"""

import json
import os
import platform
import subprocess
import sys
import time

REPO = 'https://github.com/infogroup502/PPLAD.git'
DEFAULT_DIR = '/content/PPLAD' if os.name == 'posix' else 'nsr-pplad-iot'
DIR = os.environ.get('PPLAD_DIR', DEFAULT_DIR)


def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    return r


# ---------------------------------------------------------------- 1. environment
print('=== 1. environment ===')
print('python  :', sys.version.replace('\n', ' '))
print('platform:', platform.platform())
try:
    import torch
    print('torch   :', torch.__version__, '| cuda:', torch.cuda.is_available())
    if torch.cuda.is_available():
        print('device  :', torch.cuda.get_device_name(0))
except Exception as e:  # noqa: BLE001
    print('torch missing:', repr(e))

# ---------------------------------------------------------------- 2. clone upstream
print('\n=== 2. clone / locate repo ===')
if not os.path.isdir(DIR):
    print('cloning', REPO, '->', DIR)
    print(run(['git', 'clone', REPO, DIR], check=True).returncode)
os.chdir(DIR)
r = run(['git', 'log', '-1', '--format=%H %ad %s', '--date=iso'])
print('pinned commit:', r.stdout.strip() or '(not a git repo — record the SHA from the API instead)')

# ---------------------------------------------------------------- 3. missing deps
# Attempt 1 failed at import: main.py -> solver.py -> metrics.metrics -> metrics.vus.models.feature,
# which does `from tsfresh import extract_features`, `from statsmodels.tsa.seasonal import
# seasonal_decompose`, `from hurst import compute_Hc`; metrics.vus.models.distance does
# `from arch import arch_model`. Colab preinstalls none of them; `einops` and `torch` are not in
# requirements.txt at all. So install the whole set explicitly.
print('\n=== 3. install the packages the import chain needs ===')
SHIM = os.path.join(os.path.dirname(os.path.abspath(DIR)), 'shims') if os.name == 'posix' else os.path.join(os.getcwd(), '_shims')
os.makedirs(SHIM, exist_ok=True)
os.environ['PYTHONPATH'] = SHIM + os.pathsep + os.environ.get('PYTHONPATH', '')
ENV = dict(os.environ)

for pkg in ['einops', 'hurst', 'statsmodels', 'arch', 'tsfresh']:
    r = run([sys.executable, '-m', 'pip', 'install', '-q', pkg])
    tail = (r.stderr or '').strip().splitlines()
    print('{:10s} pip exit {}  {}'.format(pkg, r.returncode, tail[-1][:150] if tail else ''))

# Fallback for a package with no wheel on this Python (3.13): write a minimal stub into the shim dir so
# the module-level import succeeds. SKAB never calls these functions at run time; the stub raises if it is.
STUBS = {
    'hurst': 'def compute_Hc(*a, **k):\n    raise NotImplementedError("hurst stub - real package unavailable")\n',
    'tsfresh': 'def extract_features(*a, **k):\n    raise NotImplementedError("tsfresh stub - real package unavailable")\n',
}
for mod, body in STUBS.items():
    chk = run([sys.executable, '-c', 'import ' + mod], env=ENV)
    if chk.returncode != 0:
        with open(os.path.join(SHIM, mod + '.py'), 'w', encoding='utf-8') as f:
            f.write(body)
        print('STUBBED (not installable here):', mod)
    else:
        print('ok import:', mod)

for mod in ('einops', 'statsmodels', 'arch'):
    chk = run([sys.executable, '-c', 'import ' + mod], env=ENV)
    print('ok import:' if chk.returncode == 0 else 'MISSING (must fix):', mod,
          '' if chk.returncode == 0 else (chk.stderr or '').strip().splitlines()[-1][:160])
# ---------------------------------------------------------------- 4. tkinter shim
# model/PPLAD.py does `from tkinter import _flatten`. Linux (Colab/Kaggle) has no tkinter -> shim on PYTHONPATH.
# On Windows python.org builds tkinter ships with the interpreter, so this is harmless.
print('\n=== 4. tkinter shim ===')
with open(os.path.join(SHIM, 'tkinter.py'), 'w', encoding='utf-8') as f:
    f.write('def _flatten(seq):\n'
            '    out = []\n'
            '    for item in seq:\n'
            '        if isinstance(item, (tuple, list)):\n'
            '            out.extend(_flatten(item))\n'
            '        else:\n'
            '            out.append(item)\n'
            '    return out\n')
os.environ['PYTHONPATH'] = SHIM + os.pathsep + os.environ.get('PYTHONPATH', '')
print('shim written:', os.path.join(SHIM, 'tkinter.py'))
print('PYTHONPATH  :', os.environ['PYTHONPATH'])

ENV = dict(os.environ)
# belt and braces: unbuffer the child process as well (we still read result/SKAB.log, see step 6)
ENV['PYTHONUNBUFFERED'] = '1'

# ---------------------------------------------------------------- 5. smoke run
# 1 epoch instead of upstream default 3. NEVER pass --use_gpu False: argparse type=bool turns 'False' into True.
# The default is already False, and solver.py picks CUDA automatically when available.
print('\n=== 5. SMOKE RUN: python main.py --num_epochs 1 ===')
t0 = time.time()
p = run([sys.executable, 'main.py', '--num_epochs', '1'], env=ENV, timeout=3600)
print('exit:', p.returncode, '| wall s:', round(time.time() - t0, 1))
print('---- stdout (tail) ----')
print(p.stdout[-4000:])
print('---- stderr (tail) ----')
print(p.stderr[-2000:])

# ---------------------------------------------------------------- 6. full run
print('\n=== 6. FULL RUN: python main.py (defaults, 3 epochs) ===')
os.makedirs(os.path.join(DIR, 'base_repro', 'screenshots'), exist_ok=True)
t0 = time.time()
p = run([sys.executable, 'main.py'], env=ENV)
wall = time.time() - t0

# main.py replaces sys.stdout with its own Logger whose flush() is a no-op, so when stdout is a pipe
# (not a terminal) the buffered text is discarded at exit. The Logger DOES write every line to
# result/SKAB.log immediately => the real transcript is on disk. Read that instead of p.stdout.
log_path = os.path.join(DIR, 'result', 'SKAB.log')
log_txt = ''
if os.path.exists(log_path):
    with open(log_path, encoding='utf-8', errors='replace') as f:
        log_txt = f.read()

out = os.path.join(DIR, 'base_repro', 'run_stdout.txt')
with open(out, 'w', encoding='utf-8') as f:
    f.write('=== result/SKAB.log (upstream Logger output) ===\n' + log_txt)
    f.write('\n=== subprocess stdout ===\n' + p.stdout)
    f.write('\n=== subprocess stderr ===\n' + p.stderr)
print('exit:', p.returncode, '| wall s:', round(wall, 1))
print('---- result/SKAB.log (tail) ----')
print(log_txt[-5000:] or '(log file empty - see subprocess stdout below)')
print(p.stdout[-2000:])
print('saved ->', out)

csv_path = os.path.join(DIR, 'result', 'SKAB.csv')
if os.path.exists(csv_path):
    print('---- result/SKAB.csv ----')
    print(open(csv_path, encoding='utf-8', errors='replace').read()[-2000:])

# ---------------------------------------------------------------- 7. parse metrics
print('\n=== 7. parse the last metric line ===')
txt = open(out, encoding='utf-8').read()
lines = [ln for ln in txt.splitlines() if 'F-score' in ln]
print('metric lines:', len(lines))
if lines:
    toks = lines[-1].replace(':', ' ').split()
    vals = {}
    for i, t in enumerate(toks):
        if t in ('Accuracy', 'Precision', 'Recall', 'F-score'):
            vals[t] = float(toks[i + 1])
    print(vals)
    mpath = os.path.join(DIR, 'base_repro', 'metrics_reproduced.json')
    with open(mpath, 'w', encoding='utf-8') as f:
        json.dump(vals, f, indent=2)
    print('saved ->', mpath)

# ---------------------------------------------------------------- 8. download (Colab only)
try:
    from google.colab import files  # type: ignore
    files.download(out)
except Exception as e:  # noqa: BLE001
    print('download skipped (not on Colab):', repr(e))

print('\nDONE. Next: compare the 4 numbers with the paper\'s SKAB row -> results/tables/table_base_repro.csv;')
print('      copy the pinned commit SHA from step 2 into base_repro/UPSTREAM.txt;')
print('      screenshot steps 1/5/6 for the A1 evidence pack (01_env, 02_train, 03_table).')
