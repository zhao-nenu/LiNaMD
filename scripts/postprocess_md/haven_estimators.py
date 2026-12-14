"""Paired all-origin displacement curves, in Angstrom and ps.

Inputs are continuous, frame-corrected mobile coordinates in the MD supercell.
No centering across ions or detrending is performed.
"""
import numpy as np
from scipy.fft import rfft, irfft, next_fast_len

COMPONENTS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def _inputs(x, dt, max_lag_ps):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 3 or x.shape[2] != 3 or x.shape[0] < 2 or x.shape[1] < 1:
        raise ValueError("coordinates require (frames>=2, ions>=1, 3)")
    if not np.isfinite(x).all() or not np.isfinite(dt) or dt <= 0:
        raise ValueError("finite coordinates and positive dt required")
    if not np.isfinite(max_lag_ps) or max_lag_ps < 0:
        raise ValueError("nonnegative finite maximum lag required")
    # Float64 subtraction happens before FFT and the collective sum.
    x = x - x[:1]
    kmax = min(x.shape[0] - 1, int(np.floor(max_lag_ps / dt + 1e-10)))
    return x, np.arange(kmax + 1)


def _fft_tensor(x, k):
    f = len(x)
    fft = rfft(x, n=next_fast_len(2 * f - 1), axis=0)
    result = np.empty((len(k), 6))
    for j, (a, b) in enumerate(COMPONENTS):
        q = np.sum(x[:, :, a] * x[:, :, b], axis=1)
        prefix = np.r_[0., np.cumsum(q)]
        cross = np.sum(np.conj(fft[:, :, a]) * fft[:, :, b]
                       + np.conj(fft[:, :, b]) * fft[:, :, a], axis=1)
        g = irfft(cross, n=next_fast_len(2 * f - 1))[:len(k)]
        result[:, j] = (prefix[f] - prefix[k] + prefix[f-k] - g) / (f-k)
    result[0] = 0.
    return result


def _pack(x, dt, k, s, c):
    st, ct = s[:, :3].sum(axis=1), c[:, :3].sum(axis=1)
    return dict(lag_ps=k * dt, n_origins=len(x)-k,
                S_trace=st, C_trace=ct, X_trace=ct-st,
                S_tensor6=s, C_tensor6=c, X_tensor6=c-s,
                S_per_ion=st/x.shape[1], C_per_ion=ct/x.shape[1],
                X_per_ion=(ct-st)/x.shape[1],
                collective_displacement_path_A=x.sum(axis=1, dtype=np.float64),
                trajectory_span_ps=(len(x)-1)*dt,
                tensor_components=np.array(['xx', 'yy', 'zz', 'xy', 'xz', 'yz']))


def curves(x, dt, max_lag_ps, atom_block_size=64):
    """FFT with zero padding; blocks change memory use, never ion membership."""
    x, k = _inputs(x, dt, max_lag_ps)
    if not isinstance(atom_block_size, (int, np.integer)) or atom_block_size < 1:
        raise ValueError("atom_block_size must be a positive integer")
    s = np.zeros((len(k), 6))
    for start in range(0, x.shape[1], atom_block_size):
        s += _fft_tensor(x[:, start:start+atom_block_size], k)
    c = _fft_tensor(x.sum(axis=1, dtype=np.float64)[:, None, :], k)
    return _pack(x, dt, k, s, c)


def direct_curves(x, dt, max_lag_ps):
    """Small-array gold standard. Never use for large production trajectories."""
    x, k = _inputs(x, dt, max_lag_ps)
    s = np.zeros((len(k), 6))
    c = np.zeros_like(s)
    collective = x.sum(axis=1, dtype=np.float64)
    for lag in k[1:]:
        dx = x[lag:] - x[:-lag]
        da = collective[lag:] - collective[:-lag]
        for j, (a, b) in enumerate(COMPONENTS):
            s[lag, j] = np.sum(dx[:, :, a] * dx[:, :, b]) / len(dx)
            c[lag, j] = np.sum(da[:, a] * da[:, b]) / len(dx)
    return _pack(x, dt, k, s, c)
