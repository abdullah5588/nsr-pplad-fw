# ============================================================================
# Figures for the paper -> paper/figures/fig1_framework.pdf, fig2_bar_f1.pdf
# PASTE THIS WHOLE FILE INTO ONE COLAB CELL AND RUN (same session as the matrix).
# Then download the two PDFs from /content/PPLAD/paper_figures/ and upload them
# into the Overleaf project under figures/.
# ============================================================================

import os
import json

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

BASE = '/content/PPLAD'
OUT = os.path.join(BASE, 'paper_figures')
os.makedirs(OUT, exist_ok=True)


# ---------------------------------------------------------------- Figure 1 --
def box(ax, x, y, w, h, text, dashed=False, fc='#eef3f8'):
    p = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.08',
                       linewidth=1.3, edgecolor='#1f3b57', facecolor=fc,
                       linestyle='--' if dashed else '-')
    ax.add_patch(p)
    ax.text(x + w / 2.0, y + h / 2.0, text, ha='center', va='center', fontsize=8.5)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', lw=1.2, color='#1f3b57'))


fig, ax = plt.subplots(figsize=(9.2, 4.0))
ax.set_xlim(0, 10.2)
ax.set_ylim(0, 4.35)
ax.axis('off')

w, h = 1.72, 0.95
xs = [0.10, 2.16, 4.22, 6.28, 8.34]
y_top, y_bot = 3.05, 0.95
cy_top, cy_bot = y_top + h / 2, y_bot + h / 2

top = [
    ("Input window\n" r"$X \in \mathbb{R}^{L \times M}$", False),
    ("Initial similarity\n" r"$\phi$: MSE / cos / KL", False),
    ("FW1 (ours)\nrank-normalise " r"$s_t$", True),
    ("softmax\nlocal / global split", False),
    (r"MLP $\rightarrow \sigma_t$" "\nGaussian kernels", False),
]
bot = [
    (r"Adversarial losses" "\n" r"$L_1,\ \ldots,\ L_4$", False),
    ("Anomaly energy\n" r"$e_t = |L_1 - L_3|$", False),
    ("FW2 (ours)\nOtsu threshold " r"$\tau^{\star}$", True),
    ("Prediction\n" r"$\hat{y}_t = \mathbf{1}[e_t > \tau]$", False),
    ("Evaluation\nACC / P / R / F1", False),
]

for x, (txt, dashed) in zip(xs, top):
    box(ax, x, y_top, w, h, txt, dashed=dashed)
for x, (txt, dashed) in zip(xs, bot):
    box(ax, x, y_bot, w, h, txt, dashed=dashed)

for i in range(4):
    arrow(ax, xs[i] + w, cy_top, xs[i + 1], cy_top)
    arrow(ax, xs[i] + w, cy_bot, xs[i + 1], cy_bot)

# elbow connector: end of the top row -> start of the bottom row
xe, xb, ym = xs[4] + w / 2.0, xs[0] + w / 2.0, 2.42
ax.plot([xe, xe], [y_top, ym], color='#1f3b57', lw=1.2)
ax.plot([xe, xb], [ym, ym], color='#1f3b57', lw=1.2)
arrow(ax, xb, ym, xb, y_bot + h)

ax.text(0.10, 0.30, 'solid = reproduced baseline    dashed = modules added in this work',
        fontsize=8, style='italic', color='#444444')

fig.tight_layout()
fig.savefig(os.path.join(OUT, 'fig1_framework.pdf'))
plt.close(fig)


# ---------------------------------------------------------------- Figure 2 --
ARMS = [(0, 0), (1, 0), (0, 1), (1, 1)]
LABELS = ['Base', 'Base+FW1', 'Base+FW2', 'Base+FW1+FW2']

# fallback: per-seed F1 from evidence/a2_matrix_2026-12-27.md (seeds 42, 1337, 2024)
F1 = np.array([
    [0.9945, 0.9950, 0.7473],
    [0.9933, 0.7464, 0.9963],
    [0.9735, 0.9725, 0.9744],
    [0.9709, 0.9709, 0.9709],
])

rj = os.path.join(BASE, 'fw_runs', 'all_records.json')
if os.path.exists(rj):
    with open(rj) as f:
        recs = json.load(f)
    d = {}
    for r in recs:
        d.setdefault((r['fw1'], r['fw2']), []).append(r['metrics']['F1'])
    if all(k in d for k in ARMS):
        F1 = np.array([d[k] for k in ARMS])

means = F1.mean(axis=1)
stds = F1.std(axis=1, ddof=1)

fig, ax = plt.subplots(figsize=(7.0, 2.9))
x = np.arange(4)
ax.bar(x, means, width=0.55, color=['#9e9e9e', '#f4a261', '#2a9d8f', '#264653'], alpha=0.88,
       label='mean F1 over 3 seeds')
ax.errorbar(x, means, yerr=stds, fmt='none', ecolor='black', capsize=4, lw=1.2)
for i in range(4):
    ax.scatter(x[i] + np.array([-0.12, 0.0, 0.12]), F1[i], s=20, color='black', zorder=3,
               label='individual seeds' if i == 0 else None)
for i in range(4):
    ax.text(x[i], min(means[i] + stds[i] + 0.012, 1.03), '%.4f' % means[i],
            ha='center', va='bottom', fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels(LABELS)
ax.set_ylim(0.70, 1.04)
ax.set_ylabel('F1 (point-adjusted)')
ax.set_title('SKAB, three seeds: bars = mean, whiskers = $\\pm$1 std, dots = seeds', fontsize=9)
ax.legend(loc='lower right', fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'fig2_bar_f1.pdf'))
plt.close(fig)

print('wrote', os.path.join(OUT, 'fig1_framework.pdf'))
print('wrote', os.path.join(OUT, 'fig2_bar_f1.pdf'))
print('F1 means:', np.round(means, 4))
print('F1 stds :', np.round(stds, 4))
