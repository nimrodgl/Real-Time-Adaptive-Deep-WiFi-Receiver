"""
TxPlan construction from SessionConfig.

Builds the packet sequence and writes the tx_payload.json artifact.
Both the TX flowgraph and the TruthLedger derivation consume this same
artifact file, guaranteeing payload-source identity.
"""

import hashlib
import json
import logging
from pathlib import Path
from typing import List

from contracts.enums import ModulationMode
from contracts.models import SessionConfig, TxPacket, TxPlan
from metrics.codebook import (
    generate_size_codebook,
    psdu_to_payload_size,
    MAC_OVERHEAD,
)

log = logging.getLogger(__name__)

DEFAULT_TX_MESSAGE = (
    "This is a wifi AI receiver demo, based on  BONG and demonstrates the "
    "performance of LS, BONG and CNN"
)

_CODEWORD_TEST_MESSAGES = (
    DEFAULT_TX_MESSAGE,
    "CODEWORD B alpha hotel seven kilo echo two november lima four delta",
    "CODEWORD C zulu three romeo eight foxtrot one whiskey golf six",
)

# legacy OFDM encoding index mapping
#   BPSK_1_2=0, BPSK_3_4=1, QPSK_1_2=2, QPSK_3_4=3,
#   QAM16_1_2=4, QAM16_3_4=5, QAM64_2_3=6, QAM64_3_4=7
_ENCODING_MAP = {
    ModulationMode.BPSK_1_2: 0,
    ModulationMode.QPSK_1_2: 2,
    ModulationMode.QPSK_3_4: 3,
    ModulationMode.QAM16_1_2: 4,
    ModulationMode.QAM64_2_3: 6,
}


def _generate_payload(packet_id: str, size: int = 44, custom_text: str = "") -> bytes:
    """
    Deterministic payload for a given packet_id.

    Embeds the packet_id as ASCII at the start, followed by readable
    deterministic application text, then truncates/pads to *size* bytes.
    This keeps packet identity recoverable via decode while also making
    the payload box show meaningful text instead of only zero padding.
    """
    clean_custom = (
        str(custom_text or "")
        .encode("ascii", errors="ignore")
        .decode("ascii")
        .strip()
    )
    if clean_custom:
        base_text = f"{packet_id}|{clean_custom}|"
    else:
        base_text = f"{packet_id}|{DEFAULT_TX_MESSAGE}|"
    payload_text = base_text
    while len(payload_text.encode("ascii")) < size:
        payload_text += base_text
    payload = payload_text.encode("ascii")[:size]
    if len(payload) < size:
        payload += b"\x00" * (size - len(payload))
    return payload


def _codeword_test_payload(packet_id: str, loop_index: int, size: int) -> bytes:
    """Build visibly distinct, deterministic printable payloads of one size."""
    message = _CODEWORD_TEST_MESSAGES[loop_index % len(_CODEWORD_TEST_MESSAGES)]
    marker = chr(ord("A") + (loop_index % 26))
    return _generate_payload(
        packet_id,
        size=size,
        custom_text=f"{message}|{marker * 16}",
    )


def build_tx_plan(cfg: SessionConfig) -> TxPlan:
    """
    Build a TxPlan from a frozen SessionConfig.

    Stage 5: Each packet gets a unique payload size from the sparse
    size codebook, enabling SIGNAL-field-based identity resolution
    without requiring CRC-verified decode.
    """
    encoding_index = _ENCODING_MAP[cfg.modulation]
    minimum_payload = len(f"pkt_0000|{DEFAULT_TX_MESSAGE}|".encode("ascii"))
    fixed_psdu = getattr(cfg, "tx_psdu_bytes", None)
    if fixed_psdu is not None:
        fixed_psdu = int(fixed_psdu)
        if cfg.packet_loop_length != 1:
            raise ValueError("tx_psdu_bytes requires one packet in the TX loop")
        if not minimum_payload + MAC_OVERHEAD <= fixed_psdu <= 1528:
            raise ValueError("tx_psdu_bytes is outside the supported PSDU range")
        payload = _generate_payload(
            "pkt_0000", size=psdu_to_payload_size(fixed_psdu),
            custom_text=cfg.tx_packet_1_text,
        )
        if len(payload) + MAC_OVERHEAD != fixed_psdu:
            raise ValueError("Fixed PSDU payload does not match requested length")
        return TxPlan(
            session_id=cfg.session_id,
            modulation=cfg.modulation,
            packet_loop=[TxPacket(
                packet_id="pkt_0000", loop_index=0, payload_bytes=payload,
            )],
            tx_rate_pps=cfg.tx_rate_pps,
            tx_gain_db=cfg.tx_gain_db,
            carrier_freq_hz=cfg.carrier_freq_hz,
            sample_rate_hz=cfg.sample_rate_hz,
            packet_repeat_count=max(1, int(cfg.tx_packet_repeat_count)),
        )
    packet_selection = getattr(cfg, "tx_packet_selection", None)
    if packet_selection is not None:
        packet_selection = int(packet_selection)
        if packet_selection not in (0, 1, 2):
            raise ValueError("tx_packet_selection must be 0, 1, or 2")
        # These are the first three validated four-packet codebook lengths.
        selected_psdu_size = (138, 164, 191)[packet_selection]
        payload_size = psdu_to_payload_size(selected_psdu_size)
        pkt_id = f"pkt_{packet_selection:04d}"
        custom_text = cfg.tx_packet_1_text
        payload = _generate_payload(
            pkt_id, size=payload_size, custom_text=custom_text
        )
        packets = [TxPacket(
            packet_id=pkt_id,
            loop_index=packet_selection,
            payload_bytes=payload,
        )]
        log.info(
            "TX single-packet mode: %s, PSDU=%d, repeat=%d",
            pkt_id,
            selected_psdu_size,
            int(getattr(cfg, "tx_packet_repeat_count", 6)),
        )
        return TxPlan(
            session_id=cfg.session_id,
            modulation=cfg.modulation,
            packet_loop=packets,
            tx_rate_pps=cfg.tx_rate_pps,
            tx_gain_db=cfg.tx_gain_db,
            carrier_freq_hz=cfg.carrier_freq_hz,
            sample_rate_hz=cfg.sample_rate_hz,
            packet_repeat_count=max(
                1, int(getattr(cfg, "tx_packet_repeat_count", 6))
            ),
        )
    same_length_payloads = bool(
        getattr(cfg, "tx_same_length_payloads", False)
    )
    if same_length_payloads:
        codebook = [minimum_payload + MAC_OVERHEAD] * cfg.packet_loop_length
        log.info(
            "TX codeword test: %d distinct payloads share PSDU size %d",
            cfg.packet_loop_length,
            codebook[0],
        )
    else:
        # Four packets must fit inside the short-candidate capture window.
        # A 25-byte separation produces [138, 164, 191, 217], while preserving
        # the four-bit L-SIG LENGTH Hamming-distance identity guard.  The
        # default 50-byte spacing would make packet 4 a 289-byte PSDU whose
        # tail falls outside that window on the live receiver.
        min_separation = 25 if cfg.packet_loop_length == 4 else 50
        codebook = generate_size_codebook(
            cfg.packet_loop_length,
            encoding=encoding_index,
            min_separation=min_separation,
            minimum_psdu=minimum_payload + MAC_OVERHEAD,
        )
    # Packet-content crossover: keep the same two frame sizes but exchange
    # which deterministic packet identity occupies each size.
    if cfg.packet_loop_length == 2 and not same_length_payloads:
        codebook = list(reversed(codebook))
        log.info(
            "TX crossover: reversed two-packet size assignment to %s",
            codebook,
        )

    packets: List[TxPacket] = []
    for i in range(cfg.packet_loop_length):
        pkt_id = f"pkt_{i:04d}"
        payload_size = psdu_to_payload_size(codebook[i])
        custom_text = cfg.tx_packet_1_text if i == 0 else ""
        if same_length_payloads and not custom_text:
            payload = _codeword_test_payload(pkt_id, i, payload_size)
        else:
            payload = _generate_payload(
                pkt_id, size=payload_size, custom_text=custom_text
            )
        packets.append(TxPacket(
            packet_id=pkt_id,
            loop_index=i,
            payload_bytes=payload,
        ))

    plan = TxPlan(
        session_id=cfg.session_id,
        modulation=cfg.modulation,
        packet_loop=packets,
        tx_rate_pps=cfg.tx_rate_pps,
        tx_gain_db=cfg.tx_gain_db,
        carrier_freq_hz=cfg.carrier_freq_hz,
        sample_rate_hz=cfg.sample_rate_hz,
        packet_repeat_count=1,
    )
    log.info("TxPlan built: %d packets, modulation=%s", len(packets), cfg.modulation.value)
    return plan


def write_tx_payload_artifact(plan: TxPlan, run_folder: Path) -> tuple:
    """
    Write tx_payload.json to the run folder.

    Returns (artifact_path, sha256_hex) for proof-of-source tracking.
    """
    encoding_index = _ENCODING_MAP[plan.modulation]

    # Build codebook for SIGNAL-field identity (Stage 5)
    codebook = [len(pkt.payload_bytes) + MAC_OVERHEAD for pkt in plan.packet_loop]

    artifact = {
        "session_id": plan.session_id,
        "encoding": encoding_index,
        "modulation": plan.modulation.value,
        "size_codebook": codebook,  # Stage 5: PSDU sizes per loop_index
        "identity_mode": (
            "nearest_coded_truth" if len(set(codebook)) < len(codebook)
            else "signal_length"
        ),
        "tx_packet_repeat_count": max(1, int(plan.packet_repeat_count)),
        "packets": [
            {
                "packet_id": pkt.packet_id,
                "loop_index": pkt.loop_index,
                "payload_hex": pkt.payload_bytes.hex(),
            }
            for pkt in plan.packet_loop
        ],
    }

    path = run_folder / "tx_payload.json"
    content = json.dumps(artifact, indent=2)
    path.write_text(content, encoding="utf-8")

    sha256 = hashlib.sha256(content.encode("utf-8")).hexdigest()
    log.info("tx_payload.json written: %s (%d packets, sha256=%s)",
             path, len(plan.packet_loop), sha256[:16])
    return path, sha256


def compute_payload_hash(path: Path) -> str:
    """Compute SHA-256 of a tx_payload.json file."""
    content = path.read_text(encoding="utf-8")
    return hashlib.sha256(content.encode("utf-8")).hexdigest()
