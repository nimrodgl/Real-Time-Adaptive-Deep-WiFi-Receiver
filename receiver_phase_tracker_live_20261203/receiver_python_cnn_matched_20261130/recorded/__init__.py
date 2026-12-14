"""
recorded — recorded mode read/write/validate path.

Stage 3: PacketBundle serialization, run folder loading, replay through
the same backend pipeline as live mode, and schema validation.
"""

from recorded.reader import load_run, read_ai_raw_packets, read_packet_bundles, read_run_config, read_truth_ledger
from recorded.validator import validate_run_folder, ValidationResult
from recorded.writer import append_ai_raw_packet, append_bundle, write_bundles

__all__ = [
    "append_ai_raw_packet",
    "append_bundle",
    "load_run",
    "read_ai_raw_packets",
    "read_packet_bundles",
    "read_run_config",
    "read_truth_ledger",
    "validate_run_folder",
    "ValidationResult",
    "write_bundles",
]
