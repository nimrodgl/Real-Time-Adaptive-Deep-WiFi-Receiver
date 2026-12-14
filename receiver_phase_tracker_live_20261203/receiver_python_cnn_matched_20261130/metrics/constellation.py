"""Standard Gray-coded constellation mapping and hard decisions."""

import math
from typing import List


# BPSK: 1 bit per subcarrier
# 0 -> -1+0j, 1 -> +1+0j
_BPSK_MAP = {0: complex(-1, 0), 1: complex(1, 0)}

# QPSK: 2 bits per subcarrier
# Gray coded: bits [b0, b1] -> constellation point
_QPSK_SCALE = 1.0 / math.sqrt(2)
_QPSK_MAP = {
    0: complex(-_QPSK_SCALE, -_QPSK_SCALE),
    1: complex(_QPSK_SCALE, -_QPSK_SCALE),
    2: complex(-_QPSK_SCALE, _QPSK_SCALE),
    3: complex(_QPSK_SCALE, _QPSK_SCALE),
}

# 16-QAM: 4 bits per subcarrier
# Bits [b0, b1, b2, b3]: b0=re_sign, b1=re_inner, b2=im_sign, b3=im_inner
_QAM16_LEVEL = math.sqrt(0.1)
_QAM16_MAP = {
    0:  complex(-3 * _QAM16_LEVEL, -3 * _QAM16_LEVEL),
    1:  complex( 3 * _QAM16_LEVEL, -3 * _QAM16_LEVEL),
    2:  complex(-1 * _QAM16_LEVEL, -3 * _QAM16_LEVEL),
    3:  complex( 1 * _QAM16_LEVEL, -3 * _QAM16_LEVEL),
    4:  complex(-3 * _QAM16_LEVEL,  3 * _QAM16_LEVEL),
    5:  complex( 3 * _QAM16_LEVEL,  3 * _QAM16_LEVEL),
    6:  complex(-1 * _QAM16_LEVEL,  3 * _QAM16_LEVEL),
    7:  complex( 1 * _QAM16_LEVEL,  3 * _QAM16_LEVEL),
    8:  complex(-3 * _QAM16_LEVEL, -1 * _QAM16_LEVEL),
    9:  complex( 3 * _QAM16_LEVEL, -1 * _QAM16_LEVEL),
    10: complex(-1 * _QAM16_LEVEL, -1 * _QAM16_LEVEL),
    11: complex( 1 * _QAM16_LEVEL, -1 * _QAM16_LEVEL),
    12: complex(-3 * _QAM16_LEVEL,  1 * _QAM16_LEVEL),
    13: complex( 3 * _QAM16_LEVEL,  1 * _QAM16_LEVEL),
    14: complex(-1 * _QAM16_LEVEL,  1 * _QAM16_LEVEL),
    15: complex( 1 * _QAM16_LEVEL,  1 * _QAM16_LEVEL),
}


def hard_bytes_to_symbols(
    hard_bytes: List[int],
    n_bpsc: int,
) -> List[complex]:
    """
    Map hard-decision bytes to ideal constellation points.

    Args:
        hard_bytes: One byte per subcarrier (n_bpsc bits packed LSB).
        n_bpsc: Bits per subcarrier.

    Returns:
        List of complex constellation points, one per subcarrier.
    """
    if n_bpsc == 1:
        return [_BPSK_MAP[b & 0x1] for b in hard_bytes]
    elif n_bpsc == 2:
        return [_QPSK_MAP[b & 0x3] for b in hard_bytes]
    elif n_bpsc == 4:
        return [_QAM16_MAP[b & 0xF] for b in hard_bytes]
    elif n_bpsc == 6:
        from python_rx.transmit import constellation
        return constellation(hard_bytes, 6).tolist()
    else:
        raise NotImplementedError(
            f"Constellation mapping for n_bpsc={n_bpsc} not yet implemented"
        )


def hard_decide_symbol(symbol: complex, n_bpsc: int) -> int:
    """
    Hard-decide a received complex symbol to a constellation byte.

    Args:
        symbol: Received equalized complex symbol.
        n_bpsc: Bits per subcarrier.

    Returns:
        Hard-decision byte (n_bpsc bits packed LSB).
    """
    if n_bpsc == 1:
        # BPSK: threshold on real part
        return 1 if symbol.real >= 0 else 0
    elif n_bpsc == 2:
        # QPSK: threshold on real and imaginary
        b0 = 1 if symbol.real >= 0 else 0
        b1 = 1 if symbol.imag >= 0 else 0
        return b0 | (b1 << 1)
    elif n_bpsc == 4:
        level = _QAM16_LEVEL
        re, im = symbol.real, symbol.imag
        ret = 0
        ret |= int(re > 0)
        ret |= int(abs(re) < 2 * level) << 1
        ret |= int(im > 0) << 2
        ret |= int(abs(im) < 2 * level) << 3
        return ret
    elif n_bpsc == 6:
        from python_rx.phy import hard_slice
        return int(hard_slice(symbol, 6))
    else:
        raise NotImplementedError(
            f"Hard decision for n_bpsc={n_bpsc} not yet implemented"
        )
