"""
PacketBundle serialization to run folder.

Writes PacketBundle objects as JSON Lines (one JSON object per line) to
packet_bundles.jsonl in the run folder.  The writer is append-friendly so
live sessions can stream bundles as they arrive.

Complex arrays are stored as flat interleaved floats: [re, im, re, im, ...].
"""

import json
import logging
from pathlib import Path
from typing import List, Optional

from contracts.models import PacketBundle

log = logging.getLogger(__name__)

BUNDLES_FILENAME = "packet_bundles.jsonl"


def _complex_to_flat(symbols: List[complex]) -> List[float]:
    """Serialize a list of complex numbers as interleaved [re, im, …] floats."""
    flat: List[float] = []
    for s in symbols:
        flat.append(s.real)
        flat.append(s.imag)
    return flat


def _bundle_to_dict(bundle: PacketBundle, extra: Optional[dict] = None) -> dict:
    """Convert a PacketBundle to a JSON-serializable dict.

    If *extra* is provided, its keys are merged into the output dict.
    This is used for provisional packetization metadata (symbol_count,
    boundary_method, flush_gap_s, flush_reason) added in Stage 4.
    """
    d = {
        "rx_packet_handle": bundle.rx_packet_handle,
        "session_id": bundle.session_id,
        "capture_timestamp_s": bundle.capture_timestamp_s,
        "rx_gain_db": bundle.rx_gain_db,
        "freq_offset_est_hz": bundle.freq_offset_est_hz,
        "snr_estimate_db": bundle.snr_estimate_db,
        "ltf_symbols": _complex_to_flat(bundle.ltf_symbols),
        "data_symbols": _complex_to_flat(bundle.data_symbols),
        "signal_header_symbols": (
            _complex_to_flat(bundle.signal_header_symbols)
            if bundle.signal_header_symbols is not None
            else None
        ),
        "packet_id_decoded": bundle.packet_id_decoded,
        "decode_success": bundle.decode_success,
        # Stage 5 fields — required for recorded-mode BER replay
        "rx_frame_seq": bundle.rx_frame_seq,
        "hard_decision_bytes": bundle.hard_decision_bytes,
        "loop_index": bundle.loop_index,
        "encoding": bundle.encoding,
        "frame_bytes": bundle.frame_bytes,
        "signal_valid": bundle.signal_valid,
        "frame_complete": bundle.frame_complete,
    }
    if extra:
        d.update(extra)
    return d


def append_bundle(
    run_folder: Path,
    bundle: PacketBundle,
    extra: Optional[dict] = None,
) -> None:
    """Append a single PacketBundle as one JSON line to packet_bundles.jsonl.

    *extra* is merged into the serialized dict (e.g. provisional packetization
    metadata: symbol_count, boundary_method, flush_gap_s, flush_reason).
    """
    path = run_folder / BUNDLES_FILENAME
    line = json.dumps(_bundle_to_dict(bundle, extra), separators=(",", ":"))
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def write_bundles(run_folder: Path, bundles: List[PacketBundle]) -> Path:
    """Write a full list of PacketBundle objects to packet_bundles.jsonl (overwrite)."""
    path = run_folder / BUNDLES_FILENAME
    with open(path, "w", encoding="utf-8") as f:
        for bundle in bundles:
            line = json.dumps(_bundle_to_dict(bundle), separators=(",", ":"))
            f.write(line + "\n")
    log.info("packet_bundles.jsonl written: %d bundles → %s", len(bundles), path)
    return path


# ------------------------------------------------------------------
# AI raw packet persistence
# ------------------------------------------------------------------

AI_RAW_FILENAME = "ai_raw_packets.jsonl"


def append_ai_raw_packet(run_folder: Path, data: dict) -> None:
    """Append a single AI raw packet dict as one JSON line to ai_raw_packets.jsonl."""
    path = run_folder / AI_RAW_FILENAME
    clean={k:v for k,v in data.items() if not k.startswith('_')}
    iq=data.get('_iq_windows')
    if iq is not None:
        import numpy as np
        with (run_folder/'synchronized_iq.npy').open('ab') as stream:
            clean['iq_windows_offset']=stream.tell()
            clean['iq_windows_file']='synchronized_iq.npy'
            np.save(stream,np.asarray(iq),allow_pickle=False)
    line=json.dumps(clean,separators=(',',':'))
    with open(path,'a',encoding='utf-8') as f:f.write(line+'\n')
