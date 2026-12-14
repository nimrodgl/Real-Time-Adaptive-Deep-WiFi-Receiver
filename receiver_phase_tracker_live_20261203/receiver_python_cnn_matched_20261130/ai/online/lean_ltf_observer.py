"""Packet-local analytic LTF inverse for the dedicated pilot BONG path."""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass

from ai.common.data_io import seq_mask
from ai.online.ltf_inverse_bong import LTF_REF, LtfInverseBONG


@dataclass(frozen=True)
class PacketLtfObservation:
    """Two observed LTF repetitions, owned only by the current packet."""
    h0: np.ndarray
    h1: np.ndarray


def observe_packet(packet) -> PacketLtfObservation:
    h0 = np.asarray(packet[0], dtype=np.complex128)[seq_mask] * LTF_REF[seq_mask]
    h1 = np.asarray(packet[1], dtype=np.complex128)[seq_mask] * LTF_REF[seq_mask]
    h0.flags.writeable = h1.flags.writeable = False
    return PacketLtfObservation(h0, h1)


def _smooth_halves(channel: np.ndarray, weight: float) -> np.ndarray:
    if weight == 0.0:
        return channel.copy()
    result = channel.copy()
    # The two 26-carrier groups must not mix across the inactive DC bin.
    for start, stop in ((0, 26), (26, 52)):
        part = channel[start:stop]
        left = np.r_[part[0], part[:-1]]
        right = np.r_[part[1:], part[-1]]
        result[start:stop] = (1.0 - 2.0 * weight) * part + weight * (left + right)
    return result


def estimate_channel(observation: PacketLtfObservation, n_bpsc: int) -> np.ndarray:
    """Expose the same packet-local channel used by the Lean inverse."""
    return _smooth_halves(0.5 * (observation.h0 + observation.h1),
                          0.15 if n_bpsc == 2 else 0.0)


def project_bpsk_short_delay(observation: PacketLtfObservation, n_taps: int = 6) -> np.ndarray:
    """Packet-local LTF projection; default six taps, two precursor taps."""
    if isinstance(n_taps, bool) or not isinstance(n_taps, (int, np.integer)) or not 6 <= n_taps <= 16:
        raise ValueError("LTF tap count must be an integer in [6, 16]")
    channel = .5 * (observation.h0 + observation.h1)
    bins = np.zeros(64, dtype=complex)
    bins[seq_mask] = channel
    peak = int(np.argmax(abs(np.fft.ifft(np.fft.ifftshift(bins)))))
    delays = peak + np.arange(-2, n_taps - 2)
    carriers = np.r_[np.arange(-26, 0), np.arange(1, 27)]
    design = np.exp(-2j * np.pi * carriers[:, None] * delays[None, :] / 64.)
    return design @ np.linalg.lstsq(design, channel, rcond=None)[0]


def data_channel_taps(n_bpsc: int) -> int:
    """DATA fit rank; zero selects the opt-in per-carrier 16-QAM estimate."""
    import os
    if n_bpsc in (4,6) and os.environ.get('WIFI_LTF_ASSISTED')=='1':
        return 8
    if n_bpsc == 4:
        mode=os.environ.get('WIFI_16QAM_LTF_ESTIMATOR','six_tap')
        if mode not in ('six_tap','per_carrier'):
            raise ValueError('WIFI_16QAM_LTF_ESTIMATOR must be six_tap or per_carrier')
        return 0 if mode=='per_carrier' else 6
    if n_bpsc != 6:
        return 6
    estimator = os.environ.get('WIFI_64QAM_LTF_ESTIMATOR', 'projected')
    if estimator not in ('projected', 'per_carrier'):
        raise ValueError('WIFI_64QAM_LTF_ESTIMATOR must be projected or per_carrier')
    if estimator == 'per_carrier':
        return 0
    value = int(os.environ.get("WIFI_64QAM_LTF_TAPS", "6"))
    if not 6 <= value <= 16:
        raise ValueError("WIFI_64QAM_LTF_TAPS must be in [6, 16]")
    return value


def equalize_packet(
    packet: np.ndarray, n_bpsc: int, weight: float | None = None,
    *, observation: PacketLtfObservation | None = None,
    channel_estimate: np.ndarray | None = None,
    inverse_cap: float = 3.,
) -> list[np.ndarray]:
    """Return LTF-inverse-equalized symbols; no CNN-L state or update.

    The offline-selected exploratory policy uses neighbor weight 0.15 for
    QPSK and the raw averaged LTF observation for BPSK and 16-QAM.
    """
    if weight is None:
        weight = 0.15 if n_bpsc == 2 else 0.0
    if not 0.0 <= weight <= 0.5:
        raise ValueError("Neighbor weight must be between 0 and 0.5")
    observation = observe_packet(packet) if observation is None else observation
    h0, h1 = observation.h0, observation.h1
    h = (_smooth_halves(0.5 * (h0 + h1), weight)
         if channel_estimate is None else np.asarray(channel_estimate, dtype=complex))
    if h.shape != (52,) or not np.all(np.isfinite(h)):
        raise ValueError("Invalid packet-local channel estimate")
    rms = float(np.sqrt(np.mean(np.abs(h) ** 2)))
    if not np.isfinite(rms) or rms < 1e-8:
        raise ValueError("Invalid averaged LTF channel RMS")
    normalized = h / rms
    if n_bpsc in (1, 2):
        regularizer = np.full(52, 0.04, dtype=np.float64)
    elif n_bpsc in (4, 6):
        regularizer = np.maximum(np.abs(h0 - h1) ** 2 / (4.0 * rms * rms), 1e-8)
    else:
        raise ValueError(f"Unsupported bits per subcarrier: {n_bpsc}")
    inverse_norm = np.conj(normalized) / (np.abs(normalized) ** 2 + regularizer)
    if not np.isfinite(inverse_cap) or inverse_cap<=0:raise ValueError('Invalid inverse cap')
    inverse_norm = np.minimum(np.abs(inverse_norm), inverse_cap) * np.exp(1j * np.angle(inverse_norm))
    return LtfInverseBONG._apply_inverse(packet, inverse_norm / rms)
