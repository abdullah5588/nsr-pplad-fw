"""FW1 - rank-normalised similarity input.

Base paper: PPLAD, IEEE TII 21(6):4435-4446, 2025.
Limitation (quoted, Sec. V Conclusion p. 4445): "the performance of PPLAD is sensitive to the ACC of the
initialization similarity. Inaccurate initial similarity can significantly degrade performance."

Hook point (solver.py line 136/216/279/345):
    in_size = cal_similar(self.similar, in_size, x, num)   # (B, L, num) raw similarity
    in_size = torch.softmax(in_size, dim=-1)               # caller, untouched
We keep the base similarity computation, then replace every similarity row by its within-row rank
scaled to [0, 1]. Nothing upstream is edited; the patch is a module-level rebinding done by run_fw.py.
"""

import torch


def patched(orig_cal_similar):
    """Return a drop-in replacement for solver.cal_similar."""

    def cal_similar_rank(similar, in_size, x, num):
        s = orig_cal_similar(similar, in_size, x, num)          # (B, L, num)
        order = torch.argsort(torch.argsort(s, dim=-1), dim=-1).float()
        return order / max(int(num) - 1, 1)

    return cal_similar_rank
