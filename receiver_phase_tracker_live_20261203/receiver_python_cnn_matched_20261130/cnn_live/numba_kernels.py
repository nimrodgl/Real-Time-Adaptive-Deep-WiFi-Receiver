"""Numba ports of kernels.c; float64/complex128, original trellis tie policy.

No fastmath or parallel reductions: retain the scalar kernel operation order.
The CNN implementation also supports the compact width-two receiver.
"""
import math
import numpy as np
from numba import njit

BACKEND = 'numba'
NATIVE = False
NUMBA = True
LIB = None


@njit(cache=True, nogil=True)
def _parity(x):
    x ^= x >> 4
    x ^= x >> 2
    x ^= x >> 1
    return x & 1


@njit(cache=True, nogil=True)
def _viterbi(values, terminated):
    count = len(values)
    history = np.empty((count, 64), np.uint8)
    metrics = np.full(64, 1e12)
    metrics[0] = 0.
    following = np.empty(64, np.float64)
    signs = np.empty((64, 2, 2), np.float64)
    for s in range(64):
        for choice in range(2):
            register = ((s // 2 + 32 * choice) << 1) | (s & 1)
            signs[s, choice, 0] = 2 * _parity(register & 0o155) - 1
            signs[s, choice, 1] = 2 * _parity(register & 0o117) - 1
    for t in range(count):
        a, b = values[t, 0], values[t, 1]
        for s in range(64):
            parent = s // 2
            m0 = metrics[parent] + (-(a * signs[s, 0, 0] + b * signs[s, 0, 1]))
            m1 = metrics[parent + 32] + (-(a * signs[s, 1, 0] + b * signs[s, 1, 1]))
            choice = m1 < m0
            following[s] = m1 if choice else m0
            history[t, s] = choice
        metrics[:] = following
    state = 0
    if not terminated:
        for s in range(1, 64):
            if metrics[s] < metrics[state]:
                state = s
    distance = metrics[state]
    decoded = np.empty(count, np.uint8)
    for t in range(count - 1, -1, -1):
        decoded[t] = state & 1
        state = state // 2 + 32 * int(history[t, state])
    return decoded, distance


@njit(cache=True, nogil=True)
def _prepare(iq, rms, w1):
    blocks, width = iq.shape[0], w1.shape[0]
    out = np.empty((blocks, 64, width), np.complex128)
    for k in range(blocks):
        for n in range(64):
            for h in range(width):
                re, im = 0., 0.
                for q in range(3):
                    u, weight = iq[k, (n + 64 - q) & 63], w1[h, q]
                    ur, ui = u.real / rms, u.imag / rms
                    re += ur * weight.real - ui * weight.imag
                    im += ur * weight.imag + ui * weight.real
                out[k, n, h] = complex(re, im)
    return out


@njit(cache=True, nogil=True)
def _hidden(pre, thresholds, derivative):
    out = np.empty_like(pre)
    for k in range(pre.shape[0]):
        for n in range(64):
            for h in range(pre.shape[2]):
                p = pre[k, n, h]
                amp = math.hypot(p.real, p.imag)
                den = amp if amp > 1e-12 else 1e-12
                activation = (1. if amp + thresholds[h] > 0. else 0.) if derivative else max(amp + thresholds[h], 0.)
                out[k, n, h] = complex(p.real / den * activation, p.imag / den * activation)
    return out


@njit(cache=True, nogil=True)
def _features(hidden, w2):
    out = np.empty_like(hidden)
    for k in range(hidden.shape[0]):
        for n in range(64):
            for h in range(hidden.shape[2]):
                re, im = 0., 0.
                for q in range(3):
                    z, weight = hidden[k, (n + 64 - q) & 63, h], w2[h, q]
                    re += z.real * weight.real - z.imag * weight.imag
                    im += z.real * weight.imag + z.imag * weight.real
                out[k, n, h] = complex(re, im)
    return out


@njit(cache=True, nogil=True)
def _expanded(hidden):
    out = np.empty((*hidden.shape, 3), np.complex128)
    for k in range(hidden.shape[0]):
        for n in range(64):
            for h in range(hidden.shape[2]):
                for q in range(3):
                    out[k, n, h, q] = hidden[k, (n + 64 - q) & 63, h]
    return out


def viterbi(coded, *, soft=False, terminated=False):
    if not soft:
        raise ValueError('The experimental common decoder requires soft Viterbi')
    values = np.ascontiguousarray(coded, dtype=np.float64).reshape(-1, 2)
    if not len(values):
        raise ValueError('Empty convolutional-code observation')
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite soft Viterbi observations')
    decoded, distance = _viterbi(values, bool(terminated))
    return decoded, float(distance)


def prepare(iq, rms, w1):
    iq = np.ascontiguousarray(iq, dtype=np.complex128)
    w1 = np.ascontiguousarray(w1, dtype=np.complex128)
    if iq.ndim < 1 or iq.shape[-1] != 64 or w1.ndim != 2 or w1.shape[1] != 3 or w1.shape[0] not in (2, 4) or not np.isfinite(rms) or rms <= 0:
        raise ValueError('Invalid Numba CNN input')
    return _prepare(iq.reshape(-1, 64), float(rms), w1).reshape((*iq.shape, w1.shape[0]))


def time_features(pre, b, w2, derivative, expanded):
    pre = np.ascontiguousarray(pre, dtype=np.complex128)
    b = np.ascontiguousarray(b, dtype=np.float64)
    w2 = np.ascontiguousarray(w2, dtype=np.complex128)
    if pre.ndim < 2 or pre.shape[-2] != 64 or pre.shape[-1] not in (2, 4):
        raise ValueError('Invalid Numba CNN feature shape')
    width = pre.shape[-1]
    if pre.size // (64 * width) > 3 or b.shape != (width,) or w2.shape != (width, 3):
        raise ValueError('Invalid Numba CNN feature shape')
    hidden = _hidden(pre.reshape(-1, 64, width), b, bool(derivative))
    if expanded:
        return _expanded(hidden).reshape((*pre.shape, 3))
    return _features(hidden, w2).reshape(pre.shape)
