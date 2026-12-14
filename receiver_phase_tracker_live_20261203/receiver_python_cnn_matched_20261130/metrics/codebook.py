"""
Sparse size codebook for SIGNAL-field-based packet identity.

Each packet in the TX loop gets a unique PSDU size chosen so that the
12-bit SIGNAL LENGTH values have:
  - minimum pairwise Hamming distance >= 4
  - minimum absolute byte separation >= 50
  - all sizes valid 802.11 frames (>= MIN_PSDU, <= MAX_PSDU)

The composite identity key is (encoding, frame_bytes) -> loop_index.
"""

from typing import Dict, List, Tuple

# 802.11 constants
MAC_OVERHEAD = 28  # 24-byte MAC header + 4-byte FCS
MIN_PSDU = 32      # practical minimum (MAC header + FCS + a few payload bytes)
MAX_PSDU = 1528    # MAX_PAYLOAD_SIZE (1500) + MAC_OVERHEAD (28)


def _hamming_distance_12bit(a: int, b: int) -> int:
    """Hamming distance between two values in their 12-bit representations."""
    return bin((a ^ b) & 0xFFF).count("1")




def generate_size_codebook(
    n: int,
    encoding: int = 0,
    min_hamming: int = 4,
    min_separation: int = 50,
    minimum_psdu: int = 100,
) -> List[int]:
    """
    Generate a sparse codebook of N PSDU sizes.

    Args:
        n: Number of loop entries (typically 4-20).
        encoding: Encoding index (0-7). Currently unused in size selection
                  but reserved for future multi-encoding sessions.
        min_hamming: Minimum pairwise Hamming distance in 12-bit LENGTH field.
        min_separation: Minimum absolute byte separation between any two sizes.
        minimum_psdu: Smallest PSDU size eligible for selection.

    Returns:
        List of N PSDU sizes, one per loop_index.

    Raises:
        ValueError: If N is too large to satisfy constraints.
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if n > 40:
        raise ValueError(f"n={n} too large for codebook generation")

    # Candidate PSDU sizes: start from a comfortable base, spaced widely
    # We search greedily for sizes with sufficient Hamming distance.
    candidates: List[int] = []
    for psdu in range(MIN_PSDU, MAX_PSDU + 1):
        candidates.append(psdu)

    # Greedy selection: pick sizes that satisfy both constraints against
    # all previously selected sizes.
    selected: List[int] = []

    # Start from a well-separated base (around 100) and search outward.
    start = max(MIN_PSDU, int(minimum_psdu))
    for psdu in candidates:
        if psdu < start:
            continue
        ok = True
        for s in selected:
            if abs(psdu - s) < min_separation:
                ok = False
                break
            if _hamming_distance_12bit(psdu, s) < min_hamming:
                ok = False
                break
        if ok:
            selected.append(psdu)
            if len(selected) == n:
                break

    if len(selected) < n:
        raise ValueError(
            f"Cannot generate codebook of size {n} with min_hamming={min_hamming}, "
            f"min_separation={min_separation}. Found only {len(selected)} valid sizes."
        )

    return selected


def psdu_to_payload_size(psdu_size: int) -> int:
    """PSDU size -> application payload size (excluding MAC overhead)."""
    return psdu_size - MAC_OVERHEAD




