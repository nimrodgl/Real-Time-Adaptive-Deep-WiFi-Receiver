"""
Recorded run folder reader.

Deserializes RunConfig, TruthLedger, and PacketBundle objects from a
previously written run folder.
"""

import json
import logging
from pathlib import Path
from typing import List, Optional, Tuple

from contracts.enums import ModulationMode
from contracts.models import LedgerEntry, PacketBundle, TruthLedger
from recorded.writer import BUNDLES_FILENAME

log = logging.getLogger(__name__)


def _flat_to_complex(flat: List[float]) -> List[complex]:
    """Deserialize interleaved [re, im, …] floats back to complex list."""
    return [complex(flat[i], flat[i + 1]) for i in range(0, len(flat), 2)]


def _dict_to_bundle(d: dict) -> PacketBundle:
    """Reconstruct a PacketBundle from a deserialized JSON dict."""
    return PacketBundle(
        rx_packet_handle=d["rx_packet_handle"],
        session_id=d["session_id"],
        capture_timestamp_s=d["capture_timestamp_s"],
        rx_gain_db=d["rx_gain_db"],
        freq_offset_est_hz=d["freq_offset_est_hz"],
        snr_estimate_db=d["snr_estimate_db"],
        ltf_symbols=_flat_to_complex(d["ltf_symbols"]),
        data_symbols=_flat_to_complex(d["data_symbols"]),
        signal_header_symbols=(
            _flat_to_complex(d["signal_header_symbols"])
            if d.get("signal_header_symbols") is not None
            else None
        ),
        packet_id_decoded=d.get("packet_id_decoded"),
        decode_success=d.get("decode_success", False),
        # Stage 5 fields — backward-compatible defaults match dataclass
        rx_frame_seq=d.get("rx_frame_seq"),
        hard_decision_bytes=d.get("hard_decision_bytes"),
        loop_index=d.get("loop_index"),
        encoding=d.get("encoding"),
        frame_bytes=d.get("frame_bytes"),
        signal_valid=d.get("signal_valid", False),
        frame_complete=d.get("frame_complete", True),
    )


def read_run_config(run_folder: Path) -> dict:
    """Read and return the raw run_config.json dict."""
    path = run_folder / "run_config.json"
    return json.loads(path.read_text(encoding="utf-8"))


def read_truth_ledger(run_folder: Path) -> TruthLedger:
    """Deserialize truth_ledger.json into a TruthLedger object."""
    path = run_folder / "truth_ledger.json"
    data = json.loads(path.read_text(encoding="utf-8"))

    entries = []
    for e in data["entries"]:
        # symbol_truth: interleaved [re, im, ...] → list of complex
        raw_sym = e.get("symbol_truth", [])
        if raw_sym and isinstance(raw_sym[0], (int, float)):
            symbol_truth = [complex(raw_sym[i], raw_sym[i+1])
                            for i in range(0, len(raw_sym), 2)]
        else:
            symbol_truth = []

        entries.append(LedgerEntry(
            packet_id=e["packet_id"],
            loop_index=e["loop_index"],
            modulation=ModulationMode(e["modulation"]),
            symbol_truth=symbol_truth,
            bit_truth=e["bit_truth"],
            payload_bytes=bytes.fromhex(e["payload_hex"]),
            coded_bit_truth=e.get("coded_bit_truth", []),
            psdu_size=e.get("psdu_size", 0),
        ))

    return TruthLedger(
        session_id=data["session_id"],
        schema_version=data["schema_version"],
        entries=entries,
    )


def read_packet_bundles(run_folder: Path) -> List[PacketBundle]:
    """Read all PacketBundle objects from packet_bundles.jsonl."""
    path = run_folder / BUNDLES_FILENAME
    if not path.exists():
        return []

    bundles: List[PacketBundle] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            bundles.append(_dict_to_bundle(json.loads(line)))
    return bundles




def read_ai_raw_packets(run_folder: Path) -> List[dict]:
    """Read all AI raw packet dicts from ai_raw_packets.jsonl."""
    from recorded.writer import AI_RAW_FILENAME
    path = run_folder / AI_RAW_FILENAME
    if not path.exists():
        return []

    packets: List[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            packet=json.loads(line)
            if 'iq_windows_offset' in packet:
                import numpy as np
                with (run_folder/packet['iq_windows_file']).open('rb') as stream:
                    stream.seek(packet['iq_windows_offset']);packet['_iq_windows']=np.load(stream,allow_pickle=False)
            packets.append(packet)
    return packets


def load_run(run_folder: Path) -> Tuple[dict, TruthLedger, List[PacketBundle]]:
    """
    Load a complete recorded run: RunConfig dict, TruthLedger, and PacketBundles.

    Returns (run_config_dict, truth_ledger, packet_bundles).
    """
    run_config = read_run_config(run_folder)
    truth = read_truth_ledger(run_folder)
    bundles = read_packet_bundles(run_folder)
    log.info("Loaded run %s: %d truth entries, %d bundles",
             run_config["session_id"], len(truth.entries), len(bundles))
    return run_config, truth, bundles
