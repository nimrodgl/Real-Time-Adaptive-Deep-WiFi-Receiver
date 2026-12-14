"""
TruthLedger derivation from tx_payload.json.

Reads the same artifact file that the TX flowgraph consumes, ensuring
the saved truth corresponds to the exact payload source TX was told to use.

Stage 5: derives coded_bit_truth (pre-decode hard-decision reference) and
symbol_truth (constellation mapping) for each packet using the full 802.11
TX encoding chain replicated in Python.
"""

import json
import logging
from pathlib import Path
from typing import List

from contracts.enums import ModulationMode
from contracts.models import LedgerEntry, TruthLedger, SCHEMA_VERSION
from metrics.codebook import MAC_OVERHEAD
from metrics.constellation import hard_bytes_to_symbols
from metrics.tx_encode import OfdmParam, compute_coded_bit_truth

log = logging.getLogger(__name__)


def _bytes_to_bits(data: bytes) -> List[int]:
    """Convert bytes to a list of bits (MSB first per byte)."""
    bits = []
    for byte in data:
        for i in range(7, -1, -1):
            bits.append((byte >> i) & 1)
    return bits


def _modulation_from_artifact(artifact: dict) -> ModulationMode:
    """Resolve ModulationMode from the artifact's modulation field."""
    return ModulationMode(artifact["modulation"])


def derive_truth_ledger(tx_payload_path: Path, session_id: str) -> TruthLedger:
    """
    Derive a TruthLedger from the tx_payload.json artifact.

    This reads the same file that the TX flowgraph reads, so the truth
    is guaranteed to match the transmitted payloads.

    Stage 5: also computes coded_bit_truth (expected hard-decision bytes at
    frame_equalizer output) and symbol_truth (ideal constellation points)
    for each packet.
    """
    artifact = json.loads(tx_payload_path.read_text(encoding="utf-8"))
    modulation = _modulation_from_artifact(artifact)
    encoding = artifact["encoding"]
    ofdm = OfdmParam(encoding)

    entries: List[LedgerEntry] = []
    for pkt in artifact["packets"]:
        payload_bytes = bytes.fromhex(pkt["payload_hex"])
        bit_truth = _bytes_to_bits(payload_bytes)
        psdu_size = len(payload_bytes) + MAC_OVERHEAD

        # Stage 5: derive coded_bit_truth via full TX encoding chain
        coded_bits, _n_sym = compute_coded_bit_truth(payload_bytes, encoding)

        # Stage 5: derive symbol_truth from coded_bit_truth
        symbol_truth = hard_bytes_to_symbols(coded_bits, ofdm.n_bpsc)

        entries.append(LedgerEntry(
            packet_id=pkt["packet_id"],
            loop_index=pkt["loop_index"],
            modulation=modulation,
            symbol_truth=symbol_truth,
            bit_truth=bit_truth,
            payload_bytes=payload_bytes,
            coded_bit_truth=coded_bits,
            psdu_size=psdu_size,
        ))

    ledger = TruthLedger(
        session_id=session_id,
        schema_version=SCHEMA_VERSION,
        entries=entries,
    )
    log.info("TruthLedger derived: %d entries, coded_bit_truth len=%d, symbol_truth len=%d",
             len(entries),
             len(entries[0].coded_bit_truth) if entries else 0,
             len(entries[0].symbol_truth) if entries else 0)
    return ledger


def write_truth_ledger(ledger: TruthLedger, run_folder: Path) -> Path:
    """Serialize TruthLedger to truth_ledger.json in the run folder."""
    data = {
        "session_id": ledger.session_id,
        "schema_version": ledger.schema_version,
        "entries": [
            {
                "packet_id": e.packet_id,
                "loop_index": e.loop_index,
                "modulation": e.modulation.value,
                "bit_truth": e.bit_truth,
                "payload_hex": e.payload_bytes.hex(),
                "coded_bit_truth": e.coded_bit_truth,
                "symbol_truth": [
                    val
                    for s in e.symbol_truth
                    for val in (s.real, s.imag)
                ],  # interleaved [re, im, ...]
                "psdu_size": e.psdu_size,
            }
            for e in ledger.entries
        ],
    }
    path = run_folder / "truth_ledger.json"
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    log.info("truth_ledger.json written: %s", path)
    return path
