"""FW2 - Otsu automatic threshold.

Base paper: PPLAD, IEEE TII 21(6):4435-4446, 2025.
Limitation (quoted, Sec. V Conclusion p. 4445): "another goal is to design a lightweight optimization
mechanism for the proposed model to automatically select appropriate parameters for different datasets."

Hook point (solver.py line 310):
    thresh = np.percentile(combined_energy, 100 - self.anormly_ratio)
We replace that one percentile call (via a proxy for the module-level `np` name inside solver.py) by the
threshold that maximises the between-class variance of the energy histogram (Otsu, IEEE TSMC 1979).
Label-free, O(N + B), no hand-set anomaly ratio. Nothing upstream is edited.
"""

import numpy as np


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
    """Delegates everything to the real numpy module except `percentile`."""

    def __init__(self, real, percentile_fn):
        self._real = real
        self.percentile = percentile_fn

    def __getattr__(self, name):
        return getattr(self._real, name)


def proxy(real_np):
    def percentile(a, q, *args, **kwargs):
        return otsu_threshold(a)

    return _NPProxy(real_np, percentile)
