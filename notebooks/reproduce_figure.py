"""Reproduce a SKAB result figure from the files solver.test() leaves behind.

Run this in the SAME notebook session right after main.py has finished (the files already exist there):

    cd /content/PPLAD
    !python /content/reproduce_figure.py            # or paste the body into a cell

Inputs written by solver.test() (untouched upstream):  score.txt, fact.txt, pred.txt
Outputs:                                                base_repro/fig_repro_skab.pdf  (+ .png for the screenshot)
"""

import os

import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

# threshold printed by solver.test() for the 3-epoch run (2026-12-27, seed 42):
THRESH = float(os.environ.get('PPLAD_THRESH', '0.042145442'))

DIR = os.environ.get('PPLAD_DIR', '/content/PPLAD' if os.path.isdir('/content/PPLAD') else '.')
os.chdir(DIR)

score = np.loadtxt('score.txt')
gt = np.loadtxt('fact.txt').astype(int)
pred = np.loadtxt('pred.txt').astype(int)
n = len(score)
x = np.arange(n)

fig, axes = plt.subplots(2, 1, figsize=(12, 5), sharex=True,
                         gridspec_kw={'height_ratios': [2, 1]})

axes[0].plot(x, score, lw=0.6, color='tab:blue', label='anomaly score')
axes[0].axhline(THRESH, color='tab:red', ls='--', lw=1.0, label='threshold (%.4f)' % THRESH)
axes[0].set_ylabel('anomaly score')
axes[0].set_title('PPLAD on SKAB — reproduced from the unmodified upstream repo (seed 42, 3 epochs)')
axes[0].legend(loc='upper right', fontsize=8)

axes[1].fill_between(x, 0, gt, step='mid', color='tab:orange', alpha=0.6, label='ground truth')
axes[1].plot(x, pred, color='k', lw=0.6, label='prediction')
axes[1].set_ylabel('label')
axes[1].set_xlabel('test timestamp index')
axes[1].set_yticks([0, 1])
axes[1].legend(loc='upper right', fontsize=8)

fig.tight_layout()
outdir = os.path.join(DIR, 'base_repro')
os.makedirs(outdir, exist_ok=True)
fig.savefig(os.path.join(outdir, 'fig_repro_skab.pdf'))
fig.savefig(os.path.join(outdir, 'fig_repro_skab.png'), dpi=150)
print('wrote', os.path.join(outdir, 'fig_repro_skab.pdf'), 'and .png')
print('n points:', n, '| positives in gt:', int(gt.sum()), '| predicted:', int(pred.sum()))
