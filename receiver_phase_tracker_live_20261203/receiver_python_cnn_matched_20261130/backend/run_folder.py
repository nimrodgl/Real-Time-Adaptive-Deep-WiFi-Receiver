"""
Run folder management.

One folder is created per session under the DEMO_RUNS_DIR root.
Session IDs are formatted as YYYYMMDD_HHMMSS_<6-char hex>.

Artifacts written during a session:
  run_config.json        — RunConfig (partial at start, completed at stop)
  tx_payload.json        — written by tx_plan.py (single source of payload truth)
  truth_ledger.json      — written by truth.py (derived from tx_payload.json)
  packet_bundles.jsonl   — PacketBundle objects (one JSON line each)
  session.log            — structured log for this session
"""

import json
import logging
import os
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Optional


from contracts.models import SessionConfig

log = logging.getLogger(__name__)

# Resolve runs directory: env override or repo-relative default
_RUNS_DIR = Path(os.environ.get("DEMO_RUNS_DIR", "runs"))


def runs_dir() -> Path:
    return _RUNS_DIR


def generate_session_id() -> str:
    """Return a unique session ID: YYYYMMDD_HHMMSS_<6hex>."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = "".join(random.choices("0123456789abcdef", k=6))
    return f"{timestamp}_{suffix}"


def create_run_folder(session_id: str) -> Path:
    """Create and return the run folder for this session."""
    folder = _RUNS_DIR / session_id
    folder.mkdir(parents=True, exist_ok=True)
    log.info("Run folder created: %s", folder)
    return folder


def _session_config_to_dict(cfg: SessionConfig) -> dict:
    """Serialize a SessionConfig to a JSON-friendly dict."""
    return {
        "session_id": cfg.session_id,
        "mode": cfg.mode.value,
        "modulation": cfg.modulation.value,
        "carrier_freq_hz": cfg.carrier_freq_hz,
        "sample_rate_hz": cfg.sample_rate_hz,
        "tx_gain_db": cfg.tx_gain_db,
        "rx_gain_db": cfg.rx_gain_db,
        "tx_rate_pps": cfg.tx_rate_pps,
        "packet_loop_length": cfg.packet_loop_length,
        "tx_packet_selection": cfg.tx_packet_selection,
        "tx_packet_repeat_count": cfg.tx_packet_repeat_count,
        "tx_psdu_bytes": cfg.tx_psdu_bytes,
        "tx_same_length_payloads": cfg.tx_same_length_payloads,
        "recorded_run_path": cfg.recorded_run_path,
        "sync_short_threshold": cfg.sync_short_threshold,
        "sync_short_min_plateau": cfg.sync_short_min_plateau,
        "viterbi_enabled": cfg.viterbi_enabled,
        "rx_transport": getattr(cfg, "rx_transport", "iio"),
    }


def write_run_config_start(
    run_folder: Path,
    session_id: str,
    cfg: SessionConfig,
    tx_payload_sha256: str,
    *,
    source_recorded_run_path: Optional[str] = None,
    source_recorded_run_id: Optional[str] = None,
    packet_bundle_count: Optional[int] = None,
) -> None:
    """
    Write run_config.json at session start.

    Includes the tx_payload_sha256 proof-of-source hash so that the
    backend's truth and the TX's payload source can be verified as
    the same artifact.

    For recorded-mode replays the optional source_recorded_* fields
    trace which original run the replay came from.
    """
    data = {
        "session_id": session_id,
        "schema_version": "1.0",
        "mode": cfg.mode.value,
        "run_complete": False,
        "start_timestamp_s": time.time(),
        "stop_timestamp_s": None,
        "tx_payload_sha256": tx_payload_sha256,
        "source_recorded_run_path": source_recorded_run_path,
        "source_recorded_run_id": source_recorded_run_id,
        "packet_bundle_count": packet_bundle_count,
        "session_config": _session_config_to_dict(cfg),
    }
    path = run_folder / "run_config.json"
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    log.info("run_config.json written (start): %s", path)


def write_run_config_stop(run_folder: Path) -> None:
    """Update run_config.json at session stop: set end timestamp and run_complete."""
    path = run_folder / "run_config.json"
    if not path.exists():
        # Startup can fail before configuration/artifacts are initialized.
        # Preserve that exception and allow the remaining shutdown to finish.
        log.info("No run_config.json to finalize after incomplete startup: %s", path)
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    data["run_complete"] = True
    data["stop_timestamp_s"] = time.time()
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    log.info("run_config.json updated (stop): %s", path)


def setup_session_log(run_folder: Path) -> logging.FileHandler:
    """
    Add a file handler that writes to <run_folder>/session.log.
    Returns the handler so the caller can remove it at session end.
    """
    log_path = run_folder / "session.log"
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    ))
    logging.getLogger().addHandler(handler)
    log.info("Session log started: %s", log_path)
    return handler


def teardown_session_log(handler: logging.FileHandler) -> None:
    """Remove and close the session log file handler."""
    log.info("Session log closing")
    logging.getLogger().removeHandler(handler)
    handler.close()


