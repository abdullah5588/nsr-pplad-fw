# ============================================================================
# Assignment 2 — 2x2 factorial matrix on PPLAD  (PASTE THIS WHOLE FILE INTO ONE
# COLAB CELL AND RUN IT. Nothing to upload.)
#
# Needs: the same session where notebooks/G5_spike_colab.py ran before
#        (repo at /content/PPLAD with deps installed, SKAB data present).
# Time : ~8-10 min (4 arms x 3 seeds, ~40 s per run).
# Output: 12 lines "DONE ..." + "===== ALL RECORDS =====" + one JSON list.
# ============================================================================

import os
import sys
import io
import re
import json
import time
import random
import contextlib
from types import SimpleNamespace

PPLAD_DIR = '/content/PPLAD'
assert os.path.isdir(PPLAD_DIR), 'repo not found at /content/PPLAD - run the G5 spike cell first'
os.chdir(PPLAD_DIR)
if PPLAD_DIR not in sys.path:
    sys.path.insert(0, PPLAD_DIR)

import numpy as np
import torch
import solver as solver_mod
import main as main_mod

# ---------------------------------------------------------------- FW1 --------
# rank-normalised similarity input (PPLAD Sec. V limitation 1)
_ORIG_CAL_SIMILAR = solver_mod.cal_similar
_ORIG_NP = solver_mod.np


def fw1_patched(orig):
    def cal_similar_rank(similar, in_size, x, num):
        s = orig(similar, in_size, x, num)                       # (B, L, num)
        order = torch.argsort(torch.argsort(s, dim=-1), dim=-1).float()
        return order / max(int(num) - 1, 1)
    return cal_similar_rank


# ---------------------------------------------------------------- FW2 --------
# Otsu automatic threshold (PPLAD Sec. V limitation 2)
def otsu_threshold(values, bins=256):
    x = np.asarray(values, dtype=np.float64).ravel()
    lo, hi = float(x.min()), float(x.max())
    if not np.isfinite(lo) or hi <= lo:
        return lo
    hist, edges = np.histogram(x, bins=bins, range=(lo, hi))
    p = hist.astype(np.float64)
    total = p.sum()
    if total == 0:
        return (lo + hi) / 2.0
    p /= total
    centers = 0.5 * (edges[:-1] + edges[1:])
    omega = np.cumsum(p)
    mu = np.cumsum(p * centers)
    mu_t = mu[-1]
    denom = omega * (1.0 - omega)
    with np.errstate(divide='ignore', invalid='ignore'):
        sigma_b = (mu_t * omega - mu) ** 2 / denom
    sigma_b[~np.isfinite(sigma_b)] = -1.0
    k = int(np.argmax(sigma_b))
    return float(edges[k + 1])


class _NPProxy(object):
    def __init__(self, real, percentile_fn):
        self._real = real
        self.percentile = percentile_fn

    def __getattr__(self, name):
        return getattr(self._real, name)


def fw2_proxy(real_np):
    def percentile(a, q, *args, **kwargs):
        return otsu_threshold(a)
    return _NPProxy(real_np, percentile)


# ------------------------------------------------------------- runner --------
METRIC_KEYS = ['pa_accuracy', 'pa_precision', 'pa_recall', 'pa_f_score', 'MCC_score',
               'Affiliation precision', 'Affiliation recall',
               'R_AUC_ROC', 'R_AUC_PR', 'VUS_ROC', 'VUS_PR']


def configure(fw1_on, fw2_on):
    solver_mod.cal_similar = fw1_patched(_ORIG_CAL_SIMILAR) if fw1_on else _ORIG_CAL_SIMILAR
    solver_mod.np = fw2_proxy(_ORIG_NP) if fw2_on else _ORIG_NP


def make_config(num_epochs=3):
    return SimpleNamespace(
        win_size=60, local_size=[3], global_size=[20], lr=1e-4, d_model=128,
        rec_timeseries=True, similar='MSE', use_gpu=False, gpu=0,
        use_multi_gpu=True, devices='0,1,2,3', loss_fuc='MSE', index=137,
        num_epochs=int(num_epochs), batch_size=128, input_c=8, output_c=8,
        dataset='SKAB', mode='train', data_path='SKAB',
        model_save_path='checkpoints', r=0.5, anormly_ratio=0.5,
    )


def parse_output(txt):
    res = {}
    m = re.search(r'Threshold\s*:\s*([0-9.eE+\-]+)', txt)
    res['threshold'] = float(m.group(1)) if m else None
    res['epoch_cost_s'] = [float(v) for v in re.findall(r'Epoch:\s*\d+,\s*Cost time:\s*([0-9.]+)s', txt)]
    m = re.search(r'Accuracy\s*:\s*([0-9.]+),\s*Precision\s*:\s*([0-9.]+),\s*Recall\s*:\s*([0-9.]+),\s*F-score\s*:\s*([0-9.]+)', txt)
    if m:
        res['Accuracy'] = float(m.group(1))
        res['Precision'] = float(m.group(2))
        res['Recall'] = float(m.group(3))
        res['F1'] = float(m.group(4))
    for key in METRIC_KEYS:
        mm = re.search(re.escape(key) + r'\s*:\s*([0-9.]+)', txt)
        res[key] = float(mm.group(1)) if mm else None
    return res


def run_once(fw1_on, fw2_on, seed, num_epochs=3, outdir='fw_runs'):
    configure(bool(fw1_on), bool(fw2_on))
    main_mod.set_seed(int(seed))
    random.seed(int(seed))

    buf = io.StringIO()
    t0 = time.time()
    with contextlib.redirect_stdout(buf):
        main_mod.main(make_config(num_epochs))
    wall = time.time() - t0
    txt = buf.getvalue()

    metrics = parse_output(txt)
    tag = 'fw1{}_fw2{}_s{}'.format(int(fw1_on), int(fw2_on), int(seed))
    rec = {'tag': tag, 'fw1': int(bool(fw1_on)), 'fw2': int(bool(fw2_on)),
           'seed': int(seed), 'num_epochs': int(num_epochs),
           'wall_s': round(wall, 1), 'metrics': metrics}

    outdir_abs = os.path.join(PPLAD_DIR, outdir)
    os.makedirs(outdir_abs, exist_ok=True)
    with open(os.path.join(outdir_abs, tag + '.json'), 'w', encoding='utf-8') as f:
        json.dump(rec, f, indent=2)
    with open(os.path.join(outdir_abs, tag + '.log.txt'), 'w', encoding='utf-8') as f:
        f.write(txt)
    return rec


# ------------------------------------------------------------- matrix --------
ARMS = [(0, 0), (1, 0), (0, 1), (1, 1)]
SEEDS = [42, 1337, 2024]

records = []
for a1, a2 in ARMS:
    for s in SEEDS:
        rec = run_once(a1, a2, s)
        records.append(rec)
        m = rec['metrics']
        print('DONE %s  ACC=%s  P=%s  R=%s  F1=%s  wall=%ss' % (
            rec['tag'], m.get('Accuracy'), m.get('Precision'), m.get('Recall'),
            m.get('F1'), rec['wall_s']), flush=True)

with open(os.path.join(PPLAD_DIR, 'fw_runs', 'all_records.json'), 'w', encoding='utf-8') as f:
    json.dump(records, f, indent=2)

print('===== ALL RECORDS =====')
print(json.dumps(records))
