"""
Canonical data models for all cross-boundary objects.

All 8 objects are defined here as stdlib dataclasses.
Field names and types are authoritative — match docs/CONTRACTS.md exactly.
Do not add fields without updating CONTRACTS.md first.

Array fields (symbols, bits) use List[complex] / List[int] at the schema level.
At runtime, numpy arrays are acceptable values; the dataclass does not enforce array type.
Optional fields are null when the feature is not yet active (e.g., AI fields before Stage 8).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from contracts.enums import (
    MatchType,
    ModulationMode,
    ProcessState,
    SessionMode,
    SessionState,
    SystemLoadStatus,
)

SCHEMA_VERSION = "1.0"


# ---------------------------------------------------------------------------
# SessionConfig
# GUI → backend, submitted at session start
# ---------------------------------------------------------------------------

@dataclass
class SessionConfig:
    session_id: str
    mode: SessionMode
    modulation: ModulationMode
    carrier_freq_hz: float
    sample_rate_hz: float
    tx_gain_db: float
    rx_gain_db: float
    tx_rate_pps: float
    packet_loop_length: int
    recorded_run_path: Optional[str] = None   # recorded mode only
    # Demo receiver policy: when True, FrameSequencer holds frame accumulation
    # through same-encoding retriggers instead of flushing incomplete frames.
    # This is a demo-specific choice for controlled single-session loopback setups,
    # not a general receiver claim.  See docs/ISSUES_LOG.md ISS-012.
    frame_lock_mode: bool = True
    rx_gain_mode: str = "manual"  # manual | slow_attack | fast_attack
    ai_training_enabled: bool = True  # user toggle for BONG online training
    viterbi_enabled: bool = True  # enable/disable decode_mac/Viterbi path
    tx_packet_1_text: str = ""  # optional custom text for the first TX loop packet
    # Select one of the three fixed PSDU templates (138/164/191 bytes).  The
    # selected logical packet is repeated tx_packet_repeat_count times by TX.
    tx_packet_selection: int = 0
    tx_packet_repeat_count: int = 6
    # SDR sweep override: one explicit PSDU size for the entire TX waveform.
    tx_psdu_bytes: Optional[int] = None
    # Controlled codeword experiment: distinct payloads share one PSDU length.
    tx_same_length_payloads: bool = False
    sync_short_threshold: float = 0.74  # sync detection threshold (experiment)
    sync_short_min_plateau: int = 1  # sync_short minimum plateau samples
    # Synthetic post-FFT channel overlay (Stage 8b)
    channel_overlay_enabled: bool = False
    channel_overlay_alpha_pct: int = 0     # reflection amplitude 0-100 → 0.0-0.9
    channel_overlay_tau: int = 4           # reflection delay in samples (2, 4, 6, 8)
    channel_overlay_noise_snr_db: Optional[float] = None  # AWGN SNR in dB, None = off
    waveform_emulator_enabled: bool = False
    nonlinear_evm_pct: float = 0.0
    nonlinear_ampm_deg: float = 0.0
    nonlinear_memory_depth: int = 0
    # AI model selection (folder name under ai/models/; resolved by ai/common/model_store.py)
    ai_model_key: str = "bong_baseline"
    # The GUI may select the experimental shared CNN + DATA-pilot BONG path.
    # Legacy sessions retain their original receiver unless explicitly set.
    equalizer_architecture: str = "legacy"
    # Comparison lane shown as "CNN": False uses the immutable full CNN;
    # True uses the matched 242-parameter pilot residual with one SGD update
    # before every 4-us post-LTF symbol.
    cnn_pilot_sgd_enabled: bool = False
    # RF channel selection: 0 = TX1/RX1 (locked default, OTA antennas), 1 = TX2/RX2
    # (cable loopback on a MIMO-wired Pluto+).  Deviates from the 2026-03-25
    # DECISIONS.md amendment "RX1/TX1 path only" when set to 1; see ISSUES_LOG.md.
    rf_channel: int = 0
    # When True, the flowgraph skips the HardwarePreEqualizer block entirely —
    # post-FFT symbols feed directly into the frame gate with no static
    # calibration applied.  Intended for experiments where the calibration
    # file was captured on a different RF path than the one being tested.
    bypass_hardware_pre_eq: bool = False
    # When True, reload the AI checkpoint (reset mu/Sigma to offline posterior)
    # every time channel_overlay.json changes.  Experiment-only: removes BONG's
    # cross-cell memory so each (SNR, CFO) cell measures steady-state BER
    # without contamination from the previous cell's posterior.
    ai_reset_on_overlay_change: bool = False
    # "edge_udp" receives only STF/LTF-confirmed candidates from Pluto ARM.
    rx_transport: str = "edge_udp"


# ---------------------------------------------------------------------------
# TxPlan
# Backend → TX flowgraph launcher at session start
# The launcher passes only radio parameters to radio runtime; TxPlan is backend-internal.
# ---------------------------------------------------------------------------

@dataclass
class TxPacket:
    packet_id: str
    loop_index: int
    payload_bytes: bytes


@dataclass
class TxPlan:
    session_id: str
    modulation: ModulationMode
    packet_loop: List[TxPacket]
    tx_rate_pps: float
    tx_gain_db: float
    carrier_freq_hz: float
    sample_rate_hz: float
    packet_repeat_count: int = 1


# ---------------------------------------------------------------------------
# TruthLedger
# Backend-owned, never transmitted at runtime. Persisted to run folder.
# ---------------------------------------------------------------------------

@dataclass
class LedgerEntry:
    packet_id: str
    loop_index: int
    modulation: ModulationMode
    symbol_truth: List[complex]    # ground-truth post-mapping OFDM data symbols
    bit_truth: List[int]           # ground-truth bits (raw payload, pre-encoding)
    payload_bytes: bytes
    coded_bit_truth: List[int] = field(default_factory=list)  # Stage 5: pre-decode truth in split_symbols format
    psdu_size: int = 0            # Stage 5: PSDU size for SIGNAL-field identity


@dataclass
class TruthLedger:
    session_id: str
    schema_version: str
    entries: List[LedgerEntry]


# ---------------------------------------------------------------------------
# PacketBundle
# RX flowgraph → backend, produced at the compare boundary (post-FFT)
# This is the canonical unit of work for all downstream processing.
# ---------------------------------------------------------------------------

@dataclass
class PacketBundle:
    rx_packet_handle: str
    session_id: str
    capture_timestamp_s: float
    rx_gain_db: float
    freq_offset_est_hz: float
    snr_estimate_db: float
    ltf_symbols: List[complex]
    data_symbols: List[complex]
    signal_header_symbols: Optional[List[complex]] = None  # null if not captured
    packet_id_decoded: Optional[str] = None                # null until Stage 4
    decode_success: bool = False
    # Stage 5 additions
    rx_frame_seq: Optional[int] = None                     # exact shared identity from FrameSequencer
    hard_decision_bytes: Optional[List[int]] = None        # pre-decode hard decisions from stream
    loop_index: Optional[int] = None                       # SIGNAL-field codebook identity
    encoding: Optional[int] = None                         # encoding from SIGNAL field
    frame_bytes: Optional[int] = None                      # PSDU size from SIGNAL field
    signal_valid: bool = False                             # True if SIGNAL field tags were present
    frame_complete: bool = True                             # False if FrameSequencer flushed before n_sym


# ---------------------------------------------------------------------------
# RxPacketRecord
# Backend-internal record after truth resolution. Input to metrics engine.
# ---------------------------------------------------------------------------

@dataclass
class RxPacketRecord:
    rx_packet_handle: str
    session_id: str
    packet_id: str
    loop_index: int
    capture_timestamp_s: float
    snr_estimate_db: float
    data_symbols_rx: List[complex]
    classical_decisions: List[int]
    classical_equalized: List[complex]
    truth_resolved: bool
    match_type: MatchType
    ai_decisions: Optional[List[int]] = None        # null until Stage 8
    ai_equalized: Optional[List[complex]] = None    # null until Stage 8


# ---------------------------------------------------------------------------
# GuiSnapshot
# Backend → GUI, periodic push at ~1 Hz
# The GUI renders this object. It computes nothing.
# ---------------------------------------------------------------------------

@dataclass
class BerPoint:
    frame_index: int
    ber: float


@dataclass
class ProcessHealth:
    process_name: str    # "tx", "rx", or "backend"
    state: ProcessState
    last_heartbeat_s: float
    error_message: Optional[str] = None


@dataclass
class GuiSnapshot:
    schema_version: str
    snapshot_timestamp_s: float
    session_state: SessionState
    sdr_connected: bool
    training_active: bool
    frame_count: int
    train_count: int
    ber_series_classical: List[BerPoint] = field(default_factory=list)
    ber_series_ai: List[BerPoint] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    process_health: List[ProcessHealth] = field(default_factory=list)
    session_id: Optional[str] = None
    current_snr_db: Optional[float] = None
    effective_snr_db: Optional[float] = None
    transmit_rate_pps: Optional[float] = None
    tx_gain_db: Optional[float] = None             # backend-confirmed TX gain
    channel_throughput_pps: Optional[float] = None
    system_load_value: Optional[float] = None
    system_load_status: Optional[SystemLoadStatus] = None
    ber_classical: Optional[float] = None
    ber_ai: Optional[float] = None                  # null until Stage 8
    timing_last_inference_ms: Optional[float] = None  # null until Stage 8
    timing_avg_inference_ms: Optional[float] = None   # null until Stage 8
    timing_last_training_ms: Optional[float] = None   # null until Stage 8
    timing_avg_training_ms: Optional[float] = None    # null until Stage 8
    timing_packet_last_latency_ms: Optional[float] = None
    timing_packet_avg_latency_ms: Optional[float] = None
    timing_packet_p95_latency_ms: Optional[float] = None
    timing_packet_avg_service_ms: Optional[float] = None
    timing_packet_last_airtime_us: Optional[float] = None


# ---------------------------------------------------------------------------
# ProcessHealthStatus
# TX/RX processes → backend, periodic heartbeat
# ---------------------------------------------------------------------------

@dataclass
class ProcessHealthStatus:
    process_name: str    # "tx" or "rx"
    state: ProcessState
    last_heartbeat_s: float
    error_message: Optional[str] = None


# ---------------------------------------------------------------------------
# RunConfig
# Persisted artifact written to run folder at session start
# ---------------------------------------------------------------------------

@dataclass
class RunConfig:
    session_id: str
    schema_version: str
    mode: SessionMode
    start_timestamp_s: float
    run_complete: bool
    session_config: SessionConfig
    stop_timestamp_s: Optional[float] = None
