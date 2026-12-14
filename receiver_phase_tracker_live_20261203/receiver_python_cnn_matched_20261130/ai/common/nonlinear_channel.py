"""Shared waveform-domain stationary indoor nonlinear channel model.

The model is intentionally an RX/channel-emulator residual, not a model of
the Pluto PA. It is shared by the packet receiver block and offline generator.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class MemoryPolynomialCalibration:
    """Packet-stable parameters for the nonlinear residual."""

    reference_rms: float
    error_scale: float
    output_gain: float
    target_evm_pct: float


def add_narrowband_interference(
    samples: np.ndarray,
    sir_db: float | None,
    tone_offset_subcarriers: float = 7.25,
    *,
    start_sample: int = 0,
    reference_rms: float | None = None,
    initial_phase_rad: float = 0.0,
    fft_size: int = 64,
) -> np.ndarray:
    """Add a deterministic complex tone at a requested signal/interference ratio.

    Frequency is expressed in OFDM subcarrier spacings. A fractional offset
    creates leakage across adjacent FFT bins, matching a narrowband interferer
    whose carrier is not synchronized to this Wi-Fi receiver.
    """
    x = np.asarray(samples, dtype=np.complex64).reshape(-1)
    if sir_db is None or x.size == 0:
        return x.copy()
    if not np.isfinite(float(sir_db)):
        raise ValueError("sir_db must be finite or None")
    if fft_size <= 0:
        raise ValueError("fft_size must be positive")
    if reference_rms is None:
        signal_rms = float(np.sqrt(np.mean(np.abs(x) ** 2)))
    else:
        signal_rms = max(0.0, float(reference_rms))
    amplitude = signal_rms * 10.0 ** (-float(sir_db) / 20.0)
    indices = np.arange(x.size, dtype=np.float64) + int(start_sample)
    phase = (
        float(initial_phase_rad)
        + 2.0 * np.pi * float(tone_offset_subcarriers) * indices / int(fft_size)
    )
    tone = amplitude * np.exp(1j * phase)
    return (x.astype(np.complex128) + tone).astype(np.complex64)


def _history_and_full(
    samples: np.ndarray, memory_depth: int, state: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray, int]:
    x = np.asarray(samples, dtype=np.complex64).reshape(-1)
    depth = max(0, int(memory_depth))
    if depth == 0:
        history = np.empty(0, dtype=np.complex64)
    elif state is None:
        history = np.zeros(depth, dtype=np.complex64)
    else:
        history = np.asarray(state, dtype=np.complex64).reshape(-1)[-depth:]
        if history.size < depth:
            history = np.pad(history, (depth - history.size, 0))
    return x, np.concatenate((history, x)), depth


def _error_basis(
    full: np.ndarray,
    sample_count: int,
    depth: int,
    reference_rms: float,
    ampm_deg: float,
) -> np.ndarray:
    """Build instantaneous and delayed nonlinear terms in sample units."""
    if sample_count == 0 or reference_rms <= 1e-12:
        return np.zeros(sample_count, dtype=np.complex128)

    start = depth
    current = full[start:start + sample_count].astype(np.complex128) / reference_rms
    basis = current * np.abs(current) ** 2
    basis += 0.18 * current * np.abs(current) ** 4
    for delay in range(1, depth + 1):
        delayed = full[start - delay:start + sample_count - delay].astype(np.complex128)
        delayed /= reference_rms
        basis += (0.18 / delay) * delayed * np.abs(delayed) ** 2

    return reference_rms * np.exp(1j * np.deg2rad(float(ampm_deg))) * basis


def _normalized_candidate(
    x: np.ndarray, basis: np.ndarray, error_scale: float, reference_rms: float
) -> tuple[np.ndarray, float]:
    candidate = x.astype(np.complex128) + float(error_scale) * basis
    candidate_rms = float(np.sqrt(np.mean(np.abs(candidate) ** 2)))
    gain = reference_rms / max(candidate_rms, 1e-12)
    return gain * candidate, gain


def calibrate_memory_polynomial(
    samples: np.ndarray,
    *,
    evm_pct: float = 0.0,
    ampm_deg: float = 0.0,
    memory_depth: int = 0,
    state: np.ndarray | None = None,
) -> MemoryPolynomialCalibration:
    """Solve one distortion scale and output gain for a complete packet.

    Both the instantaneous and memory branches are included in the requested
    EVM. The returned values must be reused for every chunk of that packet.
    """
    x, full, depth = _history_and_full(samples, memory_depth, state)
    reference_rms = float(np.sqrt(np.mean(np.abs(x) ** 2))) if x.size else 0.0
    target = max(0.0, float(evm_pct)) / 100.0
    if x.size == 0 or reference_rms <= 1e-12 or target == 0.0:
        return MemoryPolynomialCalibration(reference_rms, 0.0, 1.0, target * 100.0)

    basis = _error_basis(full, x.size, depth, reference_rms, ampm_deg)

    def achieved(scale: float) -> tuple[float, float]:
        y, gain = _normalized_candidate(x, basis, scale, reference_rms)
        evm = float(np.sqrt(np.mean(np.abs(y - x) ** 2))) / reference_rms
        return evm, gain

    low = 0.0
    high = target
    high_evm, _ = achieved(high)
    while high_evm < target and high < 64.0:
        high *= 2.0
        high_evm, _ = achieved(high)

    for _ in range(64):
        middle = 0.5 * (low + high)
        middle_evm, _ = achieved(middle)
        if middle_evm < target:
            low = middle
        else:
            high = middle

    error_scale = 0.5 * (low + high)
    _y, output_gain = _normalized_candidate(x, basis, error_scale, reference_rms)
    return MemoryPolynomialCalibration(
        reference_rms, error_scale, output_gain, target * 100.0
    )


def memory_polynomial(
    samples: np.ndarray,
    *,
    evm_pct: float = 0.0,
    ampm_deg: float = 0.0,
    memory_depth: int = 0,
    state: np.ndarray | None = None,
    calibration: MemoryPolynomialCalibration | None = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Apply a calibrated third/fifth-order complex memory polynomial.

    If ``calibration`` is omitted, the supplied samples are treated as one
    packet. Streaming callers should calibrate once and pass the same object
    for every scheduler chunk until the next packet boundary.
    """
    x, full, depth = _history_and_full(samples, memory_depth, state)
    next_state = full[-depth:].copy() if depth else np.empty(0, dtype=np.complex64)
    if x.size == 0:
        return x.copy(), next_state, 0.0

    if calibration is None:
        calibration = calibrate_memory_polynomial(
            x,
            evm_pct=evm_pct,
            ampm_deg=ampm_deg,
            memory_depth=depth,
            state=state,
        )
    if calibration.error_scale == 0.0 or calibration.reference_rms <= 1e-12:
        return x.copy(), next_state, 0.0

    basis = _error_basis(
        full, x.size, depth, calibration.reference_rms, ampm_deg
    )
    distorted = calibration.output_gain * (
        x.astype(np.complex128) + calibration.error_scale * basis
    )
    input_rms = float(np.sqrt(np.mean(np.abs(x) ** 2)))
    measured_evm = 100.0 * float(
        np.sqrt(np.mean(np.abs(distorted - x) ** 2)) / max(input_rms, 1e-12)
    )
    return distorted.astype(np.complex64), next_state, measured_evm


