"""2x2 factorial matrix: 4 arms x 3 seeds, prints one JSON per run and a final JSON list.

    python run_matrix.py        (expect ~8-10 min on CPU; each run ~40 s)
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import run_fw  # noqa: E402

ARMS = [(0, 0), (1, 0), (0, 1), (1, 1)]
SEEDS = [42, 1337, 2024]

records = []
for a1, a2 in ARMS:
    for s in SEEDS:
        rec = run_fw.run_once(a1, a2, s)
        records.append(rec)
        m = rec['metrics']
        print('DONE {}  ACC={}  P={}  R={}  F1={}  wall={}s'.format(
            rec['tag'], m.get('Accuracy'), m.get('Precision'), m.get('Recall'), m.get('F1'), rec['wall_s']),
            flush=True)

print('===== ALL RECORDS =====')
print(json.dumps(records))
