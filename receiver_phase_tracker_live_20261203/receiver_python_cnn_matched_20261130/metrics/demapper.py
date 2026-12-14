"""
Extract individual bits from hard-decision bytes.

frame_equalizer's stream output produces one byte per subcarrier, with
n_bpsc bits packed LSB-first (matching split_symbols in utils.cc).

This module extracts those bits for BER comparison against coded_bit_truth.
"""

from typing import List


def extract_bits(hard_decision_bytes: List[int], n_bpsc: int) -> List[int]:
    """
    Extract individual bits from hard-decision bytes.

    Each byte contains n_bpsc bits packed LSB-first (bit k at position k).
    This matches the decode_mac bit extraction at decode_mac.cc lines 130-133.

    Args:
        hard_decision_bytes: One byte per subcarrier (48 per OFDM symbol).
        n_bpsc: Number of coded bits per subcarrier (1=BPSK, 2=QPSK, etc.).

    Returns:
        Flat list of individual bits (0 or 1).
    """
    bits: List[int] = []
    for byte_val in hard_decision_bytes:
        for k in range(n_bpsc):
            bits.append(1 if (byte_val & (1 << k)) else 0)
    return bits


def encoding_to_n_bpsc(encoding: int) -> int:
    """Map encoding index to bits per subcarrier."""
    table = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 6, 7: 6}
    if encoding not in table:
        raise ValueError(f"Unknown encoding: {encoding}")
    return table[encoding]
