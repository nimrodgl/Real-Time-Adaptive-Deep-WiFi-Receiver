"""
BER and SNR computation — pure functions.

BER: pre-decode bit error rate from hard-decision bits vs coded_bit_truth.
SNR: data-aided EVM-based SNR from received symbols vs truth symbols.

Both BER inputs must be in the same domain (split_symbols format: one byte per
subcarrier, n_bpsc bits packed LSB-first).

BER is computed over the extracted individual bits, NOT over the packed bytes.
"""

import math
from typing import List, Optional, Tuple

from metrics.demapper import extract_bits


def compute_ber(
    rx_hard_bytes: List[int],
    truth_hard_bytes: List[int],
    n_bpsc: int,
) -> Tuple[float, int, int]:
    """
    Compute pre-decode BER.

    Args:
        rx_hard_bytes: Hard-decision bytes from frame_equalizer stream
            (one byte per subcarrier, 48 per OFDM symbol).
        truth_hard_bytes: coded_bit_truth in split_symbols format
            (same packing as rx_hard_bytes).
        n_bpsc: Bits per subcarrier for the encoding.

    Returns:
        (ber, n_errors, n_total_bits) where:
        - ber: float in [0.0, 0.5] for meaningful measurements
        - n_errors: number of bit errors
        - n_total_bits: total bits compared

    Raises:
        ValueError: If lengths don't match.
    """
    if len(rx_hard_bytes) != len(truth_hard_bytes):
        raise ValueError(
            f"Length mismatch: rx={len(rx_hard_bytes)}, "
            f"truth={len(truth_hard_bytes)}"
        )

    rx_bits = extract_bits(rx_hard_bytes, n_bpsc)
    truth_bits = extract_bits(truth_hard_bytes, n_bpsc)

    n_total = len(rx_bits)
    if n_total == 0:
        raise ValueError("Empty bit vectors")

    n_errors = sum(r ^ t for r, t in zip(rx_bits, truth_bits))
    ber = n_errors / n_total

    return ber, n_errors, n_total


def compute_ber_from_bits(
    rx_bits: List[int],
    truth_bits: List[int],
) -> Tuple[float, int, int]:
    """
    Compute BER from pre-extracted bit lists.

    Args:
        rx_bits: Flat list of received hard-decision bits (0 or 1).
        truth_bits: Flat list of truth bits (0 or 1).

    Returns:
        (ber, n_errors, n_total_bits)

    Raises:
        ValueError: If lengths don't match or inputs are empty.
    """
    if len(rx_bits) != len(truth_bits):
        raise ValueError(
            f"Length mismatch: rx={len(rx_bits)}, truth={len(truth_bits)}"
        )
    n_total = len(rx_bits)
    if n_total == 0:
        raise ValueError("Empty bit vectors")

    n_errors = sum(r ^ t for r, t in zip(rx_bits, truth_bits))
    return n_errors / n_total, n_errors, n_total


