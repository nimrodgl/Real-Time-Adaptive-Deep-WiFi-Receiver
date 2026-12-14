"""
Data I/O module: handles dataset file format (abc2/abc2_bits) and in-memory representation.
This is the single source of truth for the data contract.
"""

import numpy as np
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, Optional
import json


# IEEE 802.11a PN sequence for pilot labeling (127 elements)
PN_SEQUENCE = np.array([
    1, 1, 1, 1, -1, -1, -1, 1, -1, -1, -1, -1, 1, 1, -1, 1, -1, -1, 1, 1, -1, 1, 1, -1, 1, 1, 1, 1, 1, 1, -1, 1,
    1, 1, -1, 1, 1, -1, -1, 1, 1, 1, -1, 1, -1, -1, -1, 1, -1, 1, -1, -1, 1, -1, -1, 1, 1, 1, 1, 1, -1, -1, 1, 1,
    -1, -1, 1, -1, 1, -1, 1, 1, -1, -1, -1, 1, 1, -1, -1, -1, -1, 1, -1, -1, 1, -1, 1, 1, 1, 1, -1, 1, -1, 1, -1, 1,
    -1, -1, -1, -1, -1, 1, -1, 1, 1, -1, 1, -1, 1, 1, 1, -1, -1, 1, -1, -1, -1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1
], dtype=np.int8)

# 802.11a subcarrier mapping constants
N_SUBCARRIERS = 64
N_DATA_SUBCARRIERS = 48
N_PILOT_SUBCARRIERS = 4

# Modulation mapping: modulation enum -> constellation size M
MOD_TO_M = {0: 2, 1: 2, 2: 4, 3: 4, 4: 16, 5: 16}

# Subcarrier indices: -32 to 31
s = np.arange(N_SUBCARRIERS) - 32
data_mask = ((np.abs(s) >= 1) & (np.abs(s) <= 26) & (~np.isin(s, [-21, -7, 7, 21])))
pilot_mask = np.isin(s, [-21, -7, 7, 21])
seq_mask = (data_mask | pilot_mask)  # Combined mask: data + pilots = 52 subcarriers
data_idx_64 = np.where(data_mask)[0]  # Indices in 64-length array
pilot_idx_64 = np.where(pilot_mask)[0]
data_idx_52 = np.where(data_mask[seq_mask])[0]  # Indices in 52-length sequence
pilot_idx_52 = np.where(pilot_mask[seq_mask])[0]  # Indices in 52-length sequence

# IEEE 802.11a base pilot pattern Psi = [1, 1, 1, -1] for subcarriers [-21, -7, 7, 21]
pilot_subcarrier_order = [-21, -7, 7, 21]
pilot_base_pattern = np.array([1, 1, 1, -1], dtype=np.int8)
subcarrier_to_64 = {int(sv): idx for idx, sv in enumerate(s)}

# Build base signs aligned with pilot_idx_64 order
pilot_base_signs = np.zeros(len(pilot_idx_64), dtype=np.int8)
for k, sc in enumerate(pilot_subcarrier_order):
    idx_64 = subcarrier_to_64[sc]
    pos = np.where(pilot_idx_64 == idx_64)[0][0]
    pilot_base_signs[pos] = pilot_base_pattern[k]

# IEEE 802.11a long frame true labels (subcarriers -26 to +26, excluding DC)
# Symbol values: +1 or -1 (BPSK), will be converted to bit labels: +1 → 1, -1 → 0
LONG_FRAME_SYMBOLS = {
    -26: 1, -25: 1, -24: -1, -23: -1, -22: 1, -21: 1, -20: -1, -19: 1, -18: -1, -17: 1,
    -16: 1, -15: 1, -14: 1, -13: 1, -12: 1, -11: -1, -10: -1, -9: 1, -8: 1, -7: -1,
    -6: 1, -5: -1, -4: 1, -3: 1, -2: 1, -1: 1,
    # DC (0) is excluded
    +1: 1, +2: -1, +3: -1, +4: 1, +5: 1, +6: -1, +7: 1, +8: -1, +9: 1, +10: -1,
    +11: -1, +12: -1, +13: -1, +14: -1, +15: 1, +16: 1, +17: -1, +18: -1, +19: 1, +20: -1,
    +21: 1, +22: -1, +23: 1, +24: 1, +25: 1, +26: 1
}


def get_long_frame_labels_52(bits_per_symbol: int = 1) -> np.ndarray:
    """
    Get WiFi standard long frame true labels in 52-length format (data + pilots).

    Args:
        bits_per_symbol: Number of bits per symbol (default: 1 for BPSK)

    Returns:
        Bit labels array of shape (bits_per_symbol * 52,) with values in {0, 1}
        Labels are in seq_mask order (data + pilots combined)
    """
    # Build labels array in 64-length format first
    labels_64 = np.zeros(N_SUBCARRIERS, dtype=np.int8)
    for sc_idx, symbol in LONG_FRAME_SYMBOLS.items():
        idx_64 = subcarrier_to_64[sc_idx]
        # Convert ±1 symbol to bit label: +1 → 1, -1 → 0
        bit_label = 1 if symbol == 1 else 0
        labels_64[idx_64] = bit_label

    # Extract 52-length sequence (data + pilots)
    labels_52 = labels_64[seq_mask]  # (52,) int8 with values in {0, 1}

    # Convert to bits_per_symbol format
    if bits_per_symbol == 1:
        # Simple case: already in bit format
        return labels_52.astype(np.float64)
    else:
        # Multi-bit: expand each symbol label to bits
        # For now, we only have BPSK labels (0 or 1), so we'll replicate them
        # This may need adjustment if long frames use higher-order modulation
        bits_flat = np.zeros(bits_per_symbol * 52, dtype=np.float64)
        for i, sym_label in enumerate(labels_52):
            for bit_idx in range(bits_per_symbol):
                bits_flat[i * bits_per_symbol + bit_idx] = float(sym_label)
        return bits_flat


@dataclass
class DatasetFrames:
    """In-memory representation of dataset frames."""
    rx_frames: np.ndarray  # (num_frames, 64) complex64 - Received I/Q per subcarrier
    labels: np.ndarray      # (num_frames, 52) int64 - Combined labels (48 data + 4 pilots)
    meta: Dict[str, Any]    # Metadata dictionary

    def __post_init__(self):
        """Validate shapes and dtypes."""
        if self.rx_frames.shape[1] != N_SUBCARRIERS:
            raise ValueError(f"rx_frames must have 64 subcarriers, got {self.rx_frames.shape[1]}")
        if self.labels.shape[1] != (N_DATA_SUBCARRIERS + N_PILOT_SUBCARRIERS):
            raise ValueError(f"labels must have 52 subcarriers (48 data + 4 pilots), got {self.labels.shape[1]}")
        if self.rx_frames.shape[0] != self.labels.shape[0]:
            raise ValueError(f"Number of frames mismatch: {self.rx_frames.shape[0]} != {self.labels.shape[0]}")
        if self.rx_frames.dtype != np.complex64:
            raise ValueError(f"rx_frames must be complex64, got {self.rx_frames.dtype}")
        if self.labels.dtype != np.int64:
            raise ValueError(f"labels must be int64, got {self.labels.dtype}")




