# SPDX-License-Identifier: MIT
"""Per-carrier Bayesian gain state for the BONG lane (16-QAM first).

Model per data carrier k and DATA symbol n (equalized domain):
    z[n,k] = a[k] * g[n,k] * x[n,k] + e[n,k],   e ~ CN(0, v[n,k])
g and v are what the live lane already hands its demapper (LTF/MMSE gain with
the CNN likelihood evidence, and the pilot-floored noise). a[k] is a complex
correction with prior CN(1, p[k]), p[k] = c * v/|g|^2 (LTF estimation noise
relative to the carrier gain; c = 1/2 for a two-LTF average).

online: one assumed-density (Kalman/BONG) update per DATA symbol as it
        arrives, using the soft posterior over the 16 points under the current
        predictive (no hard decisions).
final:  at packet end (the Viterbi decoder needs the whole packet anyway),
        re-demap every symbol with the final posterior; gain uncertainty is
        added to the noise variance. Optionally `em` batch refinements.
Cost: O(symbols x 48 x 16) per pass; no training data, no DATA labels.
"""
import numpy as np

_LEV = np.array([-3., -1., 1., 3.]) / np.sqrt(10)
_AX = [0, 2, 3, 1]
POINTS = np.array([_LEV[i] + 1j * _LEV[q] for q in range(4) for i in range(4)])  # index = 4*q + i


_LEV64 = np.arange(-7., 8., 2) / np.sqrt(42)
POINTS64 = (_LEV64[None, :] + 1j * _LEV64[:, None]).ravel()
POINTS2 = np.array([1. + 0j, -1. + 0j])
POINTS4 = np.array([1 + 1j, -1 + 1j, -1 - 1j, 1 - 1j]) / np.sqrt(2)
_ACTIVE = {'points': POINTS}


def constellation(bits):
    """Select the unit-energy point set used by the soft posteriors (BPSK, QPSK, 16- or 64-QAM)."""
    _ACTIVE['points'] = {1: POINTS2, 2: POINTS4, 4: POINTS, 6: POINTS64}[bits]


def _posterior(z, g, v):
    pts = _ACTIVE['points']
    d = abs(z[..., None] - g[..., None] * pts) ** 2 / v[..., None]
    d -= d.min(-1, keepdims=True)
    w = np.exp(-d); w /= w.sum(-1, keepdims=True)
    m = w @ pts; s = w @ (abs(pts) ** 2)
    return m, s


def _accum_rot(Z0, Z):
    r = np.sum(Z0 * Z.conj(), 1, keepdims=True)
    return r / np.maximum(abs(r), 1e-12)




def refine(Z, G, V, *, c=.5, em=0, var_scale=False, freq_smooth=0., online=True, carrier_var=0., symbol_phase=False, var_pool=False):
    """Return (gain, variance) arrays shaped like Z for the final demap."""
    Z = np.asarray(Z, complex); G = np.asarray(G, complex); V = np.asarray(V, float)
    if var_pool:  # stationary noise: pool the per-symbol pilot-floored variance over the packet
        V = np.broadcast_to(np.median(V, 0), V.shape).copy()
    Z0 = Z.copy(); rot = np.ones((len(Z), 1), complex)  # per-symbol common phase (data-aided, soft)
    p0 = c * V[0] / np.maximum(abs(G[0]) ** 2, 1e-12)
    a = np.ones(Z.shape[1], complex); P = p0.copy()
    if online:
        for n in range(len(Z)):
            g = G[n] * a; ve = V[n] + P * abs(G[n]) ** 2
            m, s = _posterior(Z[n], g, ve)
            h = G[n] * m                               # regressor for a
            r = V[n] + abs(G[n] * a) ** 2 * np.maximum(s - abs(m) ** 2, 0)
            k = P * h.conj() / (abs(h) ** 2 * P + r)
            a = a + k * (Z[n] - h * a); P = np.maximum((1 - (k * h).real) * P, 1e-12)
    beta = np.ones(Z.shape[1])  # per-carrier noise scale, prior IG(mean 1, strength carrier_var)
    for _ in range(em):  # batch MAP refinements with the same prior
        Vb = V * beta; ve = Vb + P * abs(G) ** 2
        if symbol_phase:
            m, s = _posterior(Z, G * a * rot, ve)
            q = np.sum((G * a * m).conj() * Z / ve, 1, keepdims=True); rot = q / np.maximum(abs(q), 1e-12)
        Z = Z * rot.conj(); rot_applied = rot; rot = np.ones_like(rot)
        m, s = _posterior(Z, G * a, ve)
        prec = 1 / p0 + np.sum(abs(G) ** 2 * s / Vb, 0)
        a = (1 / p0 + np.sum((G * m).conj() * Z / Vb, 0)) / prec; P = 1 / prec
        if carrier_var:
            m, s = _posterior(Z, G * a, Vb + P * abs(G) ** 2)
            r = (abs(Z - G * a * m) ** 2 + abs(G * a) ** 2 * np.maximum(s - abs(m) ** 2, 0) + P * abs(G) ** 2 * s) / V
            beta = (carrier_var + r.sum(0)) / (carrier_var + len(Z))
    V = V * beta
    if freq_smooth:
        # neighbours share the LTF smoothing error: precision-weighted blend
        w = 1 / P; num = w * (a - 1); k = np.array([freq_smooth, 1, freq_smooth])
        num = np.convolve(num, k, 'same'); den = np.convolve(w, k, 'same')
        a = 1 + num / den; P = 1 / den
    gain = G * a; var = V + P * abs(G) ** 2
    if symbol_phase:
        gain = gain * _accum_rot(Z0, Z)
    if var_scale:
        m, s = _posterior(Z, gain, var)
        resid = (abs(Z - gain * m) ** 2 + abs(gain) ** 2 * np.maximum(s - abs(m) ** 2, 0)) / var
        beta = (len(Z) * Z.shape[1] * 1. + 50) / (resid.sum() + 50)  # weak prior at 1
        var = var / beta
    return gain, var




