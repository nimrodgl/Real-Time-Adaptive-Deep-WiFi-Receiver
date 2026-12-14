"""
Decode-result ledger — append-mode JSONL persistence.

Stores decode-result records from the decode_mac → DecodeExport path.
Each line is one JSON object representing a single successful decode event.

This ledger is independent of packet_bundles.jsonl.  The two streams
are NOT joined in Stage 4 — see docs on provisional join status.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

log = logging.getLogger(__name__)

DECODE_RESULTS_FILENAME = "decode_results.jsonl"


def append_decode_result(run_folder: Path, result: Dict[str, Any]) -> None:
    """Append one decode-result record to decode_results.jsonl."""
    path = run_folder / DECODE_RESULTS_FILENAME
    line = json.dumps(result, separators=(",", ":"))
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


