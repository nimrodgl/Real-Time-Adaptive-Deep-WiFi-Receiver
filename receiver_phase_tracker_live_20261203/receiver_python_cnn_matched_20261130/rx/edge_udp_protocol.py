"""Wire protocol shared by the Pluto edge receiver and the PC UDP source."""

from __future__ import annotations

import binascii
import struct
from dataclasses import dataclass
from typing import Iterable


MAGIC = b"WFE1"
VERSION = 1
FLAG_START = 1 << 0
FLAG_END = 1 << 1
FLAG_STF_OK = 1 << 2
FLAG_LTF_OK = 1 << 3
FLAG_TELEMETRY = 1 << 4
FLAG_LSIG_OK = 1 << 5
FLAG_ARM_DSP = 1 << 6

# Network-byte-order metadata followed by little-endian interleaved int16 IQ.
HEADER_STRUCT = struct.Struct("!4sBBHIIHHIIQii ff I")
HEADER_SIZE = HEADER_STRUCT.size
DEFAULT_PAYLOAD_BYTES = 1344
TELEMETRY_STRUCT_V1 = struct.Struct("!fQQQQQQQQ")
TELEMETRY_STRUCT_V2 = struct.Struct("!fQQQQQQQQQQfff")
TELEMETRY_STRUCT = struct.Struct("!fQQQQQQQQQQfffQQQII")


@dataclass(frozen=True)
class EdgeDatagram:
    flags: int
    stream_id: int
    packet_seq: int
    fragment_index: int
    fragment_count: int
    sample_offset: int
    total_samples: int
    adc_sample_index: int
    stf_offset: int
    ltf_offset: int
    stf_metric: float
    ltf_metric: float
    payload: bytes
    wire_version: int = 1

    @property
    def is_candidate(self) -> bool:
        required = FLAG_STF_OK | FLAG_LTF_OK
        return not (self.flags & FLAG_TELEMETRY) and (self.flags & required) == required


def decode_datagram(data: bytes) -> EdgeDatagram:
    if len(data) < HEADER_SIZE:
        raise ValueError(f"short edge datagram: {len(data)} < {HEADER_SIZE}")
    values = HEADER_STRUCT.unpack_from(data)
    (magic, version, flags, header_bytes, stream_id, packet_seq,
     fragment_index, fragment_count, sample_offset, total_samples,
     adc_sample_index, stf_offset, ltf_offset, stf_metric, ltf_metric,
     payload_crc) = values
    if magic != MAGIC:
        raise ValueError("bad edge datagram magic")
    if version not in (1,2) or (version==2 and not flags & FLAG_ARM_DSP) or (version==1 and flags & FLAG_ARM_DSP):
        raise ValueError(f"unsupported edge protocol version/format {version}/{flags}")
    if header_bytes != HEADER_SIZE or header_bytes > len(data):
        raise ValueError(f"invalid edge header size {header_bytes}")
    payload = data[header_bytes:]
    if binascii.crc32(payload) & 0xFFFFFFFF != payload_crc:
        raise ValueError("edge datagram payload CRC mismatch")
    if not fragment_count or fragment_index >= fragment_count:
        raise ValueError("invalid edge fragment numbering")
    if not (flags & FLAG_TELEMETRY):
        if len(payload) % 4:
            raise ValueError("edge IQ payload is not sample aligned")
        if sample_offset + len(payload) // 4 > total_samples:
            raise ValueError("edge fragment exceeds candidate sample count")
    return EdgeDatagram(
        flags, stream_id, packet_seq, fragment_index, fragment_count,
        sample_offset, total_samples, adc_sample_index, stf_offset,
        ltf_offset, stf_metric, ltf_metric, payload, version,
    )


def decode_telemetry(datagram: EdgeDatagram) -> dict:
    if not (datagram.flags & FLAG_TELEMETRY):
        raise ValueError("datagram is not telemetry")
    if len(datagram.payload) not in {
        TELEMETRY_STRUCT_V1.size, TELEMETRY_STRUCT_V2.size,
        TELEMETRY_STRUCT.size,
    }:
        raise ValueError("invalid edge telemetry payload size")
    base_names = (
        "capture_rate_msps", "adc_samples", "refills", "refill_errors",
        "overruns", "stf_hits", "ltf_passed", "ltf_rejected",
        "udp_errors",
    )
    if len(datagram.payload) == TELEMETRY_STRUCT_V1.size:
        return dict(zip(base_names, TELEMETRY_STRUCT_V1.unpack(datagram.payload)))
    v2_names = base_names + (
        "stf_power_rejected", "stf_corr_rejected", "stf_noise_power",
        "stf_window_power", "stf_threshold",
    )
    if len(datagram.payload) == TELEMETRY_STRUCT_V2.size:
        return dict(zip(v2_names, TELEMETRY_STRUCT_V2.unpack(datagram.payload)))
    names = v2_names + (
        "l_sig_passed", "l_sig_rejected", "cooldown_samples_skipped",
        "expected_encoding", "expected_length_count",
    )
    return dict(zip(names, TELEMETRY_STRUCT.unpack(datagram.payload)))




