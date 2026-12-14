"""Keep packet evidence out of the repeatedly published live display payload."""
from typing import Any


_PACKET_ARRAY_KEYS = frozenset({"matched_block_samples", "channel_block_ids"})


def live_scan_payload(scan: Any) -> Any:
    """Preserve scalar/curve diagnostics without traversing packet arrays.

    Full packet arrays remain in the scan state and evidence artifacts. Skip
    them before recursive snapshot detachment/serialization, not afterwards.
    """
    if isinstance(scan, dict):
        return {key: live_scan_payload(value) for key, value in tuple(scan.items())
                if key not in _PACKET_ARRAY_KEYS}
    if isinstance(scan, (list, tuple)):
        return [live_scan_payload(value) for value in tuple(scan)]
    return scan


