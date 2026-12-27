"""Runner for the Assignment-2 2x2 factorial (base / FW1 / FW2 / both) on PPLAD.

Run from the folder that contains run_fw.py, with the PPLAD checkout at PPLAD_DIR (default /content/PPLAD):

    python run_matrix.py                 # 4 arms x 3 seeds, ~40 s per run
    python run_fw.py --fw1 1 --fw2 1 --seed 42   # single run

No upstream file is edited: FW1 rebinds solver.cal_similar and FW2 rebinds solver.np for the process.
With fw1=0 and fw2=0 the run must reproduce the published baseline numbers (checked at start of matrix).
"""

import argparse
import contextlib
import io
import json
import os
import random
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

PPLAD_DIR = os.environ.get('PPLAD_DIR', '/content/PPLAD')
if not os.path.isdir(PPLAD_DIR):
    PPLAD_DIR = os.getcwd()
os.chdir(PPLAD_DIR)
if PPLAD_DIR not in sys.path:
    sys.path.insert(0, PPLAD_DIR)

import solver as solver_mod          # noqa: E402
import main as main_mod              # noqa: E402
from fw import fw1 as fw1_mod        # noqa: E402
from fw import fw2 as fw2_mod        # noqa: E402

_ORIG_CAL_SIMILAR = solver_mod.cal_similar
_ORIG_NP = solver_mod.np

METRIC_KEYS = [
    'pa_accuracy', 'pa_precision', 'pa_recall', 'pa_f_score', 'MCC_score',
    'Affiliation precision', 'Affiliation recall',
    'R_AUC_ROC', 'R_AUC_PR', 'VUS_ROC', 'VUS_PR',
]


def configure(fw1_on, fw2_on):
    solver_mod.cal_similar = fw1_mod.patched(_ORIG_CAL_SIMILAR) if fw1_on else _ORIG_CAL_SIMILAR
    solver_mod.np = fw2_mod.proxy(_ORIG_NP) if fw2_on else _ORIG_NP


def make_config(num_epochs=3):
    from types import SimpleNamespace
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
    m = re.search(
        r'Accuracy\s*:\s*([0-9.]+),\s*Precision\s*:\s*([0-9.]+),\s*Recall\s*:\s*([0-9.]+),\s*F-score\s*:\s*([0-9.]+)',
        txt)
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
    rec = {
        'tag': tag,
        'fw1': int(bool(fw1_on)),
        'fw2': int(bool(fw2_on)),
        'seed': int(seed),
        'num_epochs': int(num_epochs),
        'wall_s': round(wall, 1),
        'metrics': metrics,
    }

    outdir_abs = os.path.join(PPLAD_DIR, outdir)
    os.makedirs(outdir_abs, exist_ok=True)
    with open(os.path.join(outdir_abs, tag + '.json'), 'w', encoding='utf-8') as f:
        json.dump(rec, f, indent=2)
    with open(os.path.join(outdir_abs, tag + '.log.txt'), 'w', encoding='utf-8') as f:
        f.write(txt)
    return rec


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--fw1', type=int, default=0)
    p.add_argument('--fw2', type=int, default=0)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--num_epochs', type=int, default=3)
    a = p.parse_args()

    rec = run_once(a.fw1, a.fw2, a.seed, a.num_epochs)
    print('RUN', json.dumps(rec))


if __name__ == '__main__':
    main()
