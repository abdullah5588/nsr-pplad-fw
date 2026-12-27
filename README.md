# nsr-pplad-fw — two additive modules on PPLAD (Assignment 2 / Assignment 3 code)

Code for the paper **“PPLAD-RT: Improving Lightweight Privacy-Preserving Time-Series Anomaly
Detection for Industrial IoT Edge Devices”** (Abdullah, M. K. Shahzad — NUST SEECS).

It extends the released code of PPLAD (Chen et al., IEEE TII 21(6):4435–4446, 2025,
<https://github.com/infogroup502/PPLAD>, pinned at `3794e9516cf06287e7ccba0d889e740096c6cc4a>)
with two modules, **without editing any upstream file** (both are process-level rebindings):

| Flag | Module | Idea |
|---|---|---|
| `--fw1 1` | FW1 — rank-normalised similarity input | replace each similarity row by `rank/(K-1)` before the softmax |
| `--fw2 1` | FW2 — Otsu automatic threshold | replace the fixed percentile `anormly_ratio` by the Otsu threshold of the energy histogram |
| `--fw1 0 --fw2 0` | baseline | untouched upstream — reproduces `python main.py` bit-for-bit |

## Results (SKAB, 3 seeds 42 / 1337 / 2024, mean ± std, point-adjusted)

| Arm | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Baseline | 0.9500 ± 0.0802 | 0.9890 ± 0.0012 | 0.8670 ± 0.2309 | 0.9123 ± 0.1429 |
| Base + FW1 | 0.9498 ± 0.0806 | 0.9879 ± 0.0042 | 0.8670 ± 0.2309 | 0.9120 ± 0.1434 |
| Base + FW2 | 0.9809 ± 0.0007 | 0.9483 ± 0.0018 | 1.0000 ± 0.0000 | 0.9735 ± 0.0010 |
| Base + FW1 + FW2 | 0.9789 ± 0.0000 | 0.9434 ± 0.0000 | 1.0000 ± 0.0000 | 0.9709 ± 0.0000 |

Baseline validation (seed 42, 3 epochs): ACC 0.9961, P 0.9891, R 1.0000, F1 0.9945, threshold 0.042145442
(= the value reported in the paper's Table IV is 0.9963 / 0.9952 / 1.0000 / 0.9948).

## Files

```
fw/fw1.py                  rank-normalised similarity (wraps solver.cal_similar)
fw/fw2.py                  Otsu threshold (histogram, 256 bins) + numpy-proxy
run_fw.py                  runner: python run_fw.py --fw1 {0,1} --fw2 {0,1} --seed S --num_epochs 3
run_matrix.py              4 arms x 3 seeds, prints one JSON per run + the final JSON list
notebooks/A2_matrix_colab.py   the same matrix as one self-contained Colab cell (no uploads needed)
notebooks/G5_spike_colab.py    first reproduction of the baseline (PPLAD) in Colab
notebooks/reproduce_figure.py  score/threshold/prediction figure from result/score.txt, fact.txt, pred.txt
notebooks/make_figures_colab.py  framework diagram + F1 bar chart (vector PDF)
```

## Setup (Colab, CPU)

```bash
# 1) upstream PPLAD checkout (pinned commit)
git clone https://github.com/infogroup502/PPLAD.git /content/PPLAD
cd /content/PPLAD && git checkout 3794e9516cf06287e7ccba0d889e740096c6cc4a

# 2) dependencies the upstream requirements.txt misses, plus the VUS-metric stack
pip install torch einops hurst statsmodels tsfresh arch

# 3) two upstream traps (Linux / py3.13):
#    a) model/PPLAD.py does `from tkinter import _flatten` (absent on Linux) -> shim on PYTHONPATH
mkdir -p /content/shim/tkinter && cat > /content/shim/tkinter/__init__.py <<'PY'
def _flatten(x):
    out = []
    for i in x:
        out.extend(_flatten(i) if isinstance(i, (list, tuple)) else [i])
    return out
PY
export PYTHONPATH=/content/shim:$PYTHONPATH
#    b) if a wheel is missing for py3.13, a stub module for that one import is enough to run (see notebooks/)
```

## Run

```bash
# from the folder that contains run_fw.py (PPLAD checkout at $PPLAD_DIR, default /content/PPLAD)
python run_fw.py --fw1 1 --fw2 0 --seed 42 --num_epochs 3     # one arm, ~30-40 s on CPU
python run_fw.py --fw1 0 --fw2 0 --seed 42 --num_epochs 3     # baseline (validation)
python run_matrix.py                                          # 4 arms x 3 seeds, ~8-10 min
```

Outputs: `<PPLAD_DIR>/fw_runs/fw1{a}_fw2{b}_s{seed}.json` (+ `.log.txt` with the captured stdout).
On Colab, `notebooks/A2_matrix_colab.py` runs the whole matrix in one cell and writes
`fw_runs/all_records.json`.

## Notes

- Only `pa_accuracy / pa_precision / pa_recall / pa_f_score` are point-adjusted; `MCC_score`,
  `Affiliation precision/recall`, `R_AUC_ROC`, `R_AUC_PR`, `VUS_ROC`, `VUS_PR` are also parsed.
- `main.set_seed(seed)` is called before `main.main(config)`; upstream `main.py` itself is unchanged.
- `n = 3` seeds → mean ± std (ddof = 1), no p-values; 95 % t-CI instead.
