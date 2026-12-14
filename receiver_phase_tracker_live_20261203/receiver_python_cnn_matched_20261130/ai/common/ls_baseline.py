# SPDX-License-Identifier: MIT
"""Independent standard LS/slicing adapters and project-specific normalization.

Core operations are provided by python_rx.phy.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from ai.common.data_io import seq_mask as ACTIVE_MASK_52, data_idx_52, LONG_FRAME_SYMBOLS, subcarrier_to_64, PN_SEQUENCE, pilot_idx_64, pilot_base_signs


# IEEE 802.11a 16-QAM decision threshold: 2/sqrt(10) â‰ˆ 0.6325
QAM16_THRESHOLD = 2.0 / np.sqrt(10.0)

# Pre-build the 64-element LTF reference (BPSK symbols on data subcarriers,
# zeros elsewhere). This is the same construction as ``backend/ai_bridge.py``.
LTF_REF_64 = np.zeros(64, dtype=np.complex128)
for _sc_idx, _symbol in LONG_FRAME_SYMBOLS.items():
    LTF_REF_64[subcarrier_to_64[_sc_idx]] = complex(_symbol)

# FFT-bin layout used by the standard LS equalizer. Channel estimation uses
# all 52 occupied carriers; DATA decisions additionally skip the four pilots.
ACTIVE_INDICES_64 = np.concatenate((np.arange(6, 32), np.arange(33, 59)))
DATA_INDICES_64 = np.array([
    index for index in ACTIVE_INDICES_64
    if index not in (11, 25, 39, 53)
], dtype=np.int64)


# ---------------------------------------------------------------------------
# IEEE 802.11a hard-decision slicing
# ---------------------------------------------------------------------------

def ieee_hard_slice(z_hat,n_bpsc):
    from python_rx.phy import hard_slice
    a=np.asarray(z_hat)
    return hard_slice(a[0,data_idx_52]+1j*a[1,data_idx_52],n_bpsc).tolist()


# ---------------------------------------------------------------------------
# LS equalization
# ---------------------------------------------------------------------------

def ls_estimate_H(ltf_symbol_a,ltf_symbol_b):
    from python_rx.phy import channel_estimate
    from ai.common.pilot_phase import phase_aware_ltf
    return phase_aware_ltf(channel_estimate(np.asarray([ltf_symbol_a,ltf_symbol_b])))


def ls_equalize_symbol_64(sym_64,H):
    out=np.zeros(64,dtype=complex)
    valid=ACTIVE_INDICES_64[np.abs(np.asarray(H)[ACTIVE_INDICES_64])>.01]
    out[valid]=np.asarray(sym_64)[valid]/np.asarray(H)[valid]
    return out


def ls_mmse_inverse(packet_symbols, channel=None):
    """LS-estimated scalar LMMSE, unit mean transmitted constellation energy.

    The two LTFs estimate raw FFT noise independently of the smoothed H.
    Output gain H*W must be retained by the soft demapper.
    """
    raw=np.asarray(packet_symbols,complex)
    h=ls_estimate_H(raw[0],raw[1]) if channel is None else np.asarray(channel,complex)
    noise=float(.5*np.mean(abs(raw[0,ACTIVE_INDICES_64]-raw[1,ACTIVE_INDICES_64])**2))
    if not np.isfinite(noise) or noise<0:raise ValueError('Invalid LTF noise estimate')
    inv=np.zeros(64,complex);a=ACTIVE_INDICES_64
    denominator=abs(h[a])**2+noise
    inv[a]=np.divide(h[a].conj(),denominator,out=np.zeros(52,complex),where=denominator>1e-24)
    return inv,noise


def ls_equalize_symbols_64(packet_symbols: List[np.ndarray], *, timing=None, return_channel=False) -> List[np.ndarray]:
    """Apply packet-local three-bin-smoothed two-LTF LS-MMSE to a packet."""
    if len(packet_symbols) < 2:
        raise ValueError("Both FFT repetitions from the packet LTF are required")

    if timing is not None:
        from time import perf_counter
        started=perf_counter()
    H = ls_estimate_H(packet_symbols[0], packet_symbols[1])
    if timing is not None:
        timing['channel_estimation_ms']=(perf_counter()-started)*1000.
    inverse, _ = ls_mmse_inverse(packet_symbols,H)
    result = [np.asarray(symbol)*inverse for symbol in packet_symbols]
    return (result, H, inverse) if return_channel else result


def ls_equalize_ltf_holdout_for_training(
    packet_symbols: List[np.ndarray],
) -> List[np.ndarray]:
    """Equalize the second LTF from the first for non-circular supervision.

    DATA receivers retain the standard estimate averaged from both LTF
    repetitions. Only BONG's known-label training observation uses this
    held-out repetition, so its own samples are not included in ``H``.
    """
    if len(packet_symbols) < 2:
        raise ValueError("Both FFT repetitions from the packet LTF are required")

    H_first = np.ones(64, dtype=np.complex128)
    H_first[ACTIVE_INDICES_64] = (
        np.asarray(packet_symbols[0])[ACTIVE_INDICES_64]
        / LTF_REF_64[ACTIVE_INDICES_64]
    )
    heldout_ltf = ls_equalize_symbol_64(packet_symbols[1], H_first)
    equalized = ls_equalize_symbols_64(packet_symbols)
    equalized[0] = heldout_ltf.copy()
    equalized[1] = heldout_ltf.copy()
    return equalized


def normalize_ltf_amplitude(
    packet_symbols: List[np.ndarray],
    target_rms: float = 1.0,
    min_rms: float = 1e-8,
) -> tuple[List[np.ndarray], float]:
    """Normalize using both repetitions inside the packet's LTF field."""
    if len(packet_symbols) < 2:
        raise ValueError("Both FFT repetitions from the packet LTF are required")

    active_ltf = np.concatenate((
        np.asarray(packet_symbols[0])[ACTIVE_MASK_52],
        np.asarray(packet_symbols[1])[ACTIVE_MASK_52],
    ))
    ltf_rms = float(np.sqrt(np.mean(np.abs(active_ltf) ** 2)))
    if not np.isfinite(ltf_rms) or ltf_rms < min_rms:
        raise ValueError(f"Invalid LTF RMS for AI normalization: {ltf_rms}")

    scale = float(target_rms) / ltf_rms
    return [np.asarray(symbol) * scale for symbol in packet_symbols], scale




def correct_pilot_common_phase(
    equalized_symbol: np.ndarray,
    polarity_index: int,
    expected_pilots: Optional[np.ndarray] = None,
    *, channel: Optional[np.ndarray] = None, inverse: Optional[np.ndarray] = None, gain: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Rotate a Y/H symbol using only its four known BPSK pilots.

    Runtime polarity starts at zero for L-SIG, one for the first DATA,
    wraps every 127 symbols, and resets for each packet. Dataset callers
    may supply their stored pilot signs because their layout omits L-SIG.
    Missing/erased pilots contribute nothing. If their phasors cancel or
    are all unavailable, retain Y/H rather than invent a phase estimate.
    """
    expected = (
        pilot_base_signs * PN_SEQUENCE[polarity_index % len(PN_SEQUENCE)]
        if expected_pilots is None else np.asarray(expected_pilots)
    )
    if expected.shape != (4,) or not np.all(np.isin(expected, [-1, 1])):
        raise ValueError("Expected four BPSK pilot signs")
    corrected = np.asarray(equalized_symbol, dtype=np.complex128).copy()
    from ai.common.pilot_phase import correction
    kwargs=({'channel':np.asarray(channel)[pilot_idx_64]} if channel is not None
            else {'inverse':np.asarray(inverse)[pilot_idx_64]})
    phase=correction(corrected[pilot_idx_64],expected,gain=None if gain is None else np.asarray(gain)[pilot_idx_64],**kwargs)
    corrected[ACTIVE_INDICES_64] *= phase
    return corrected


def preprocess_packet_for_receivers(
    packet_symbols: List[np.ndarray],
    target_rms: float = 1.0,
    min_rms: float = 1e-8,
    *,
    expected_pilots: Optional[np.ndarray] = None,
    timing=None,
) -> tuple[List[np.ndarray], float]:
    """Prepare identical LS/BONG/CNN inputs for every post-LTF symbol.

    Estimate H once from the two LTF repetitions, then apply fixed Y/H,
    per-symbol pilot common-phase correction and one LTF-derived amplitude
    scale to L-SIG and every DATA symbol. No DATA labels are used. Private,
    read-only arrays prevent a receiver from altering another's input.
    """
    equalized, channel, inverse = ls_equalize_symbols_64(packet_symbols,timing=timing,return_channel=True)
    if expected_pilots is not None:
        expected_pilots = np.asarray(expected_pilots)
        if expected_pilots.shape != (len(equalized) - 2, 4):
            raise ValueError("Expected pilot signs for every post-LTF symbol")
    from ai.common.causal_phase import enabled,PhaseTracker
    tracker=None
    if enabled():
        noise=max(float(.5*np.mean(abs(np.asarray(packet_symbols)[0,ACTIVE_MASK_52]-np.asarray(packet_symbols)[1,ACTIVE_MASK_52])**2)),float(np.mean(abs(channel[ACTIVE_MASK_52])**2))*1e-6,1e-12)
        tracker=PhaseTracker(inverse,channel,noise,(channel*inverse)[pilot_idx_64])
        if timing is not None:timing['_causal_phase_tracker']=tracker
    for index in range(2, len(equalized)):
        if tracker is not None and index>=3:
            equalized[index]=np.asarray(equalized[index]).copy()
            equalized[index][ACTIVE_INDICES_64]*=tracker.correction(packet_symbols[index],index-2)
            continue
        equalized[index] = correct_pilot_common_phase(
            equalized[index], index - 2,
            None if expected_pilots is None else expected_pilots[index - 2],
            inverse=inverse,gain=channel*inverse,
        )
    normalized, scale = normalize_ltf_amplitude(equalized, target_rms, min_rms)
    for symbol in normalized:
        symbol.setflags(write=False)
    return normalized, scale


def slice_preprocessed_packet(
    packet_symbols: List[np.ndarray],
    n_bpsc: int,
    n_data_symbols: int,
    input_scale: float,
) -> List[int]:
    """LS decisions from shared inputs, in the original constellation units.

    CNN adapters use the same input_scale to recover their LS reference.
    Undoing this coordinate scale here preserves IEEE QAM thresholds; it
    is not another channel estimate or per-symbol equalization.
    """
    if not np.isfinite(input_scale) or input_scale <= 0.0:
        raise ValueError("input_scale must be finite and positive")
    decisions: List[int] = []
    for symbol in packet_symbols[3:3 + n_data_symbols]:
        # Match BayesianOnlineModel._extract_frame_to_52, including precision.
        active = np.asarray(symbol, dtype=np.complex64)[ACTIVE_MASK_52]
        frame = np.stack((active.real, active.imag)) / input_scale
        decisions.extend(ieee_hard_slice(
            frame, n_bpsc,
        ))
    return decisions




