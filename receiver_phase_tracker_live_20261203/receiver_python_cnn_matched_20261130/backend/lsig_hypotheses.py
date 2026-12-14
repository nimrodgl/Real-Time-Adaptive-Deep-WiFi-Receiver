"""Independent BPSK L-SIG hypotheses and current-header codeword scoring.

Only the two LTF repetitions and current L-SIG IQ are accepted. No trusted
RATE/LENGTH, DATA symbols, expected payload, or receiver validity flag enters
selection. LS and both pilot optimizer lanes share the weighted-soft decoder
when the pilot lanes select weighted_soft; each supplies its own LTF estimate.
"""
from functools import lru_cache
import numpy as np

from ai.common import ls_baseline
from ai.common.data_io import seq_mask, data_idx_52, pilot_idx_64, pilot_base_signs
from backend.modulation_interpreter import INTERLEAVER, _viterbi_decode, _parse_signal, _encode_bit, _RATE_TO_ENCODING


# Two incoming trellis edges per destination. Construct once, not per packet.
_PREVIOUS = np.empty((64, 2), dtype=np.intp)
_SIGNS = np.empty((64, 2, 2), dtype=float)
for _state in range(64):
    for _bit in (0, 1):
        _ns, _a, _b = _encode_bit(_state, _bit)
        _edge = _state & 1
        _PREVIOUS[_ns, _edge] = _state
        _SIGNS[_ns, _edge] = (2 * _a - 1, 2 * _b - 1)


def _soft_viterbi(observations):
    from python_rx.phy import viterbi
    return viterbi(observations,soft=True,terminated=True)[0].astype(np.int8)


def decode_weighted_header(raw_header, channel_52):
    """Header-only matched-filter soft decoding with a caller-owned channel.

    No expected RATE/LENGTH or DATA enters decoding. Channel values are the
    branch's forward estimate, not its clipped/regularized inverse.
    """
    raw = np.asarray(raw_header, dtype=complex)
    channel = np.asarray(channel_52, dtype=complex)
    diagnostic = dict(mode='weighted_soft', channel_source='caller_branch_ltf',
                      selected_identity=None)
    if (raw.shape != (3, 64) or channel.shape != (52,) or
            not np.all(np.isfinite(raw)) or not np.all(np.isfinite(channel))):
        return None, {**diagnostic, 'decision': 'invalid_iq'}
    h = np.zeros(64, dtype=complex)
    h[seq_mask] = channel
    correlation = np.sum(raw[2, pilot_idx_64] * np.conj(h[pilot_idx_64]) * pilot_base_signs)
    pilot_energy = np.sum(abs(raw[2, pilot_idx_64] * h[pilot_idx_64]))
    if abs(correlation) <= 1e-12 * max(float(pilot_energy), 1e-20):
        return None, {**diagnostic, 'decision': 'unreliable_pilot_phase'}
    weighted = (raw[2] * np.conj(h) * np.exp(-1j*np.angle(correlation))).real
    observations = weighted[ls_baseline.DATA_INDICES_64][INTERLEAVER]
    scale = float(np.max(abs(observations)))
    if scale <= 1e-20:
        return None, {**diagnostic, 'decision': 'no_header_energy'}
    decoded = _soft_viterbi(observations / scale)
    identity = _parse_signal(decoded)
    reason = ('reserved_bit' if decoded[4] else 'tail_bits' if np.any(decoded[18:])
              else 'parity_or_rate' if identity is None else
              'zero_length' if identity[1] <= 0 else 'valid')
    selected = identity if reason == 'valid' else None
    return selected, {**diagnostic, 'decision': reason, 'selected_identity': selected,
                      'pilot_phase_rad': float(np.angle(correlation))}


def decode_ls_header(raw_header):
    """Use the shared soft decoder with LS's own degraded-packet LTF estimate.

    Only the two received LTFs and current header enter this measurement.
    The decoder and validation rules match the weighted-soft pilot lanes;
    the forward channel estimate remains specific to the LS branch.
    """
    raw = np.asarray(raw_header, dtype=complex)
    if raw.shape != (3, 64) or not np.all(np.isfinite(raw)):
        return None, dict(mode='weighted_soft', channel_source='ls_branch_ltf',
                          measurement_scope='post_overlay', decision='invalid_iq',
                          selected_identity=None)
    channel = ls_baseline.ls_estimate_H(raw[0], raw[1])
    identity, diagnostic = decode_weighted_header(raw, channel[seq_mask])
    return identity, {**diagnostic, 'channel_source': 'ls_branch_ltf',
                      'measurement_scope': 'post_overlay'}


def _decode(active):
    values = np.asarray(active)
    if values.shape == (2, 52):
        values = values[0] + 1j * values[1]
    if values.shape != (52,) or not np.all(np.isfinite(values)):
        return None, 'invalid_iq', []
    hard = (values[data_idx_52].real > 0).astype(np.int8)
    decoded = _viterbi_decode(values[data_idx_52].real[INTERLEAVER], 24)
    if decoded[4] != 0:
        return None, 'reserved_bit', hard.tolist()
    if np.any(decoded[18:24]):
        return None, 'tail_bits', hard.tolist()
    identity = _parse_signal(decoded)
    if identity is None:
        return None, 'parity_or_rate', hard.tolist()
    if identity[1] <= 0:
        return None, 'zero_length', hard.tolist()
    return identity, 'valid', hard.tolist()


@lru_cache(maxsize=1024)
def _codeword(encoding, length):
    rate = next(rate for rate, (enc, _) in _RATE_TO_ENCODING.items() if enc == encoding)
    bits = np.zeros(24, dtype=np.uint8)
    bits[:4] = [(rate >> i) & 1 for i in range(4)]
    bits[5:17] = [(length >> i) & 1 for i in range(12)]
    bits[17] = bits[:17].sum() % 2
    state, encoded = 0, []
    for bit in bits:
        state, a, b = _encode_bit(state, int(bit))
        encoded.extend((a, b))
    interleaved = np.zeros(48)
    interleaved[INTERLEAVER] = encoded
    reference = np.zeros(64)
    reference[ls_baseline.DATA_INDICES_64] = 2 * interleaved - 1
    reference[pilot_idx_64] = pilot_base_signs
    reference.flags.writeable = False
    return reference


def _score(header, channel, identity):
    predicted = channel[seq_mask] * _codeword(*identity[:2])[seq_mask]
    observed = header[seq_mask]
    energy = float(np.vdot(predicted, predicted).real)
    observed_energy = float(np.vdot(observed, observed).real)
    if min(energy, observed_energy) <= 1e-20:
        return None
    gain = np.vdot(predicted, observed) / energy
    score = float(np.sum(abs(observed - gain * predicted) ** 2) / observed_energy)
    return score if np.isfinite(score) else None


def select_header(raw_header, primary_equalized_52, min_relative_margin=.02):
    """Return (identity, JSON diagnostics), leaving IQ and all model state intact."""
    if not np.isfinite(min_relative_margin) or not 0 <= min_relative_margin <= 1:
        raise ValueError('L-SIG relative margin must be finite and in [0,1]')
    raw = np.asarray(raw_header, dtype=complex)
    if raw.shape != (3, 64) or not np.all(np.isfinite(raw)):
        return None, dict(mode='dual_likelihood', decision='invalid_raw_iq')
    primary, primary_reason, primary_bits = _decode(primary_equalized_52)
    channel = ls_baseline.ls_estimate_H(raw[0], raw[1])
    secondary_iq = ls_baseline.correct_pilot_common_phase(ls_baseline.ls_equalize_symbol_64(raw[2], channel), 0,channel=channel)
    secondary, secondary_reason, secondary_bits = _decode(secondary_iq[seq_mask])
    diagnostic = dict(mode='dual_likelihood', primary_identity=primary, secondary_identity=secondary,
        primary_reason=primary_reason, secondary_reason=secondary_reason,
        primary_score=None, secondary_score=None, relative_margin=None,
        minimum_relative_margin=float(min_relative_margin))
    if primary == secondary:
        selected, decision = primary, 'agree' if primary is not None else 'both_invalid'
    elif primary is None:
        selected, decision = secondary, 'secondary_only'
    elif secondary is None:
        selected, decision = primary, 'primary_only'
    else:
        a, b = _score(raw[2], channel, primary), _score(raw[2], channel, secondary)
        diagnostic.update(primary_score=a, secondary_score=b)
        margin = abs(a - b) / max(a, b, 1e-15) if a is not None and b is not None else None
        diagnostic['relative_margin'] = margin
        if margin is None or margin <= min_relative_margin:
            selected, decision = None, 'ambiguous'
        else:
            selected, decision = (primary, 'primary_likelihood') if a < b else (secondary, 'secondary_likelihood')
    diagnostic.update(selected_identity=selected, decision=decision)
    if decision != 'agree':
        diagnostic.update(primary_header_bits=primary_bits, secondary_header_bits=secondary_bits)
    return selected, diagnostic
