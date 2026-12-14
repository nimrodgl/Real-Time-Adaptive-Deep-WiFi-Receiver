"""
Run folder schema compliance validator.

Checks that a run folder contains all required artifacts and that they
deserialize correctly with consistent session IDs and proof-of-source hashes.
"""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from backend.tx_plan import compute_payload_hash
from recorded.writer import BUNDLES_FILENAME

log = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    """Structured pass/fail result for run folder validation."""
    valid: bool = True
    checks: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    def _pass(self, name: str) -> None:
        self.checks.append(f"PASS: {name}")

    def _fail(self, name: str, msg: str) -> None:
        self.valid = False
        self.checks.append(f"FAIL: {name}")
        self.errors.append(f"{name}: {msg}")


def validate_run_folder(run_folder: Path) -> ValidationResult:
    """
    Validate a run folder for schema compliance.

    Checks:
    1. Folder exists
    2. run_config.json exists and deserializes
    3. truth_ledger.json exists, deserializes, session_id matches
    4. packet_bundles.jsonl exists and all lines deserialize
    5. Bundle session_ids match run_config
    6. tx_payload.json exists and SHA-256 matches run_config
    """
    result = ValidationResult()

    # 1. Folder exists
    if not run_folder.is_dir():
        result._fail("folder_exists", f"Not a directory: {run_folder}")
        return result
    result._pass("folder_exists")

    # 2. run_config.json
    rc_path = run_folder / "run_config.json"
    if not rc_path.exists():
        result._fail("run_config_exists", "run_config.json not found")
        return result
    result._pass("run_config_exists")

    try:
        rc = json.loads(rc_path.read_text(encoding="utf-8"))
        _ = rc["session_id"]
        _ = rc["schema_version"]
    except Exception as e:
        result._fail("run_config_valid", str(e))
        return result
    result._pass("run_config_valid")

    session_id = rc["session_id"]

    # 3. truth_ledger.json
    tl_path = run_folder / "truth_ledger.json"
    if not tl_path.exists():
        result._fail("truth_ledger_exists", "truth_ledger.json not found")
    else:
        result._pass("truth_ledger_exists")
        try:
            tl = json.loads(tl_path.read_text(encoding="utf-8"))
            if tl["session_id"] != session_id:
                result._fail("truth_ledger_session_id",
                             f"Expected {session_id}, got {tl['session_id']}")
            else:
                result._pass("truth_ledger_session_id")
        except Exception as e:
            result._fail("truth_ledger_valid", str(e))

    # 4 & 5. packet_bundles.jsonl
    pb_path = run_folder / BUNDLES_FILENAME
    if not pb_path.exists():
        result._fail("bundles_exist", f"{BUNDLES_FILENAME} not found")
    else:
        result._pass("bundles_exist")
        try:
            lines = [l for l in pb_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            mismatched = 0
            for i, line in enumerate(lines):
                obj = json.loads(line)
                if obj.get("session_id") != session_id:
                    mismatched += 1
            if mismatched:
                result._fail("bundles_session_id",
                             f"{mismatched}/{len(lines)} bundles have wrong session_id")
            else:
                result._pass("bundles_session_id")
            result._pass("bundles_deserialize")
        except Exception as e:
            result._fail("bundles_deserialize", str(e))

    # 6. Proof-of-source
    tp_path = run_folder / "tx_payload.json"
    if not tp_path.exists():
        result._fail("tx_payload_exists", "tx_payload.json not found")
    else:
        result._pass("tx_payload_exists")
        expected_hash = rc.get("tx_payload_sha256")
        if expected_hash:
            actual_hash = compute_payload_hash(tp_path)
            if actual_hash != expected_hash:
                result._fail("proof_of_source",
                             f"SHA-256 mismatch: expected {expected_hash[:16]}…, "
                             f"got {actual_hash[:16]}…")
            else:
                result._pass("proof_of_source")
        else:
            result._pass("proof_of_source")  # no hash to check (e.g. recorded replay)

    return result
