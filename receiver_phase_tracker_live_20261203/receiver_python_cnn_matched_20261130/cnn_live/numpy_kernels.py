"""NumPy equivalents of kernels.c for recorded-IQ replay, without a DLL."""
import numpy as np


def viterbi(coded, *, soft=False, terminated=False):
    from python_rx.phy import viterbi_reference
    return viterbi_reference(coded, soft=soft, terminated=terminated)


def prepare(iq, rms, w1):
    iq = np.asarray(iq, dtype=np.complex128)
    w1 = np.asarray(w1, dtype=np.complex128)
    if iq.shape[-1] != 64 or w1.ndim != 2 or w1.shape[1] != 3 or w1.shape[0] not in (2, 4) or not np.isfinite(rms) or rms <= 0:
        raise ValueError('Invalid NumPy CNN input')
    out = np.zeros((*iq.shape, w1.shape[0]), dtype=np.complex128)
    for q in range(3):
        out += (np.roll(iq, q, axis=-1) / rms)[..., None] * w1[:, q]
    return out


def time_features(pre, b, w2, derivative, expanded):
    pre = np.asarray(pre, dtype=np.complex128)
    b = np.asarray(b, dtype=np.float64)
    w2 = np.asarray(w2, dtype=np.complex128)
    if pre.ndim < 2 or pre.shape[-2] != 64 or pre.shape[-1] not in (2, 4) or pre.size // (64 * pre.shape[-1]) > 3 or b.shape != (pre.shape[-1],) or w2.shape != (pre.shape[-1], 3):
        raise ValueError('Invalid NumPy CNN feature shape')
    amp = np.abs(pre)
    activation = (amp + b > 0).astype(float) if derivative else np.maximum(amp + b, 0.)
    hidden = pre / np.maximum(amp, 1e-12) * activation
    if expanded:
        return np.stack([np.roll(hidden, q, axis=-2) for q in range(3)], axis=-1)
    out = np.zeros_like(pre)
    for q in range(3):
        out += np.roll(hidden, q, axis=-2) * w2[:, q]
    return out
