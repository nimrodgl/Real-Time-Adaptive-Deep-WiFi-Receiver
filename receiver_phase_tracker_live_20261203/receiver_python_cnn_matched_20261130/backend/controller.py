"""
BackendController â€” orchestrates the full session lifecycle.

Stage 2: builds TxPlan, writes tx_payload.json, derives TruthLedger,
launches TX/RX subprocesses, monitors health, stops cleanly, flushes artifacts.

Stage 3: adds recorded-mode replay â€” loads a prior run folder, feeds the
recorded `ai_raw_packets.jsonl` stream through the same ingest path as live
mode, without launching TX/RX subprocesses.

Stage 4: adds ZMQ listener for bundle, decode, and ai_raw events from the
RX subprocess.  Persists bundles and decode results; resolves decode results
against TruthLedger.

Stage 8 (2026-04-10 single-tap redesign): classical *and* AI BER are both
produced from the `ai_raw` topic. LS equalization and hard slicing run in the
ZMQ listener, LS payload FEC runs in a dedicated process, and BONG/SGD run on
the AI worker. The `bundle` topic is still consumed, but only for persistence,
header-stats telemetry, and suppression accounting; it no longer feeds the
paired BER chart.  See docs/SYSTEM_FLOW.md Â§4 for the full flow.
"""

import csv
import hashlib
from concurrent.futures import Future, ProcessPoolExecutor
import json
import logging
import math
import multiprocessing
import os
import queue
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from backend.cpu_placement import cpu_plan
from backend.packet_scoring import scoring_policy, score_paired_packet, JOINT_POLICY

from contracts.enums import SessionMode, SessionState
from contracts.hardware import (
    EDGE_RX_CONTROL_PORT,
    EDGE_RX_DATA_PORT,
    EDGE_RX_PC_HOST,
    PLUTO_HOST,
    PLUTO_NETWORK_INTERFACE_ALIAS,
    PLUTO_NETWORK_LINK_SPEED_MBPS,
    PLUTO_RX_GAIN_MAX_DB,
    PLUTO_TX_ATTENUATION_MAX_DB,
    PLUTO_TX_ATTENUATION_MIN_DB,
)
from contracts.models import PacketBundle, SessionConfig, TxPlan, TruthLedger
from backend.session import SessionStateMachine
from backend import run_folder as rf
from backend.tx_plan import build_tx_plan, write_tx_payload_artifact, compute_payload_hash
from backend.truth import derive_truth_ledger, write_truth_ledger
from backend.health import HealthMonitor
from backend.matching import resolve_decode_result
from backend.decode_ledger import append_decode_result
from metrics.engine import MetricsEngine
from ai.common.model_store import ModelStoreError, get_model
from ai.common.data_io import seq_mask as _ACTIVE_SUBCARRIER_MASK
from ai.common.gui_channel import (
    DEFAULT_CHANNEL_EVOLUTION_ALPHA, DEFAULT_CHANNEL_HOLD_PACKETS,
)
from backend.ai_bridge import AiBridge, AiResult
from backend.modulation_interpreter import decode_l_sig,resolve_signal_identity
from backend.network_monitor import NetworkAdapterMonitor
from backend.tx_slot_measurement import measure_cyclic_tx_slots, clock_check_stop_reason
from backend.fec import decode_legacy_frame, decode_soft_frame, printable_payload
from python_rx.phy import data_decoder_mode
from metrics.tx_encode import build_mac_frame


def _detach_json_value(value: Any, *, dict_copy_attempts: int = 20) -> Any:
    """Detach nested containers from worker-owned telemetry before encoding.

    Several metrics dictionaries are updated by the scan and AI worker threads.
    Keeping a reference to one of those dictionaries in ``metrics_snapshot``
    lets ``json.dumps`` race an update and fail with ``dictionary changed size
    during iteration``.  Snapshot each dictionary's items first and retry when
    an update overlaps that short copy operation.  The returned tree contains
    no live list, tuple, or dictionary references.
    """
    if isinstance(value, dict):
        for attempt in range(dict_copy_attempts):
            try:
                items = tuple(value.items())
                break
            except RuntimeError as exc:
                if (
                    "dictionary changed size during iteration" not in str(exc)
                    or attempt == dict_copy_attempts - 1
                ):
                    raise
                # Yield to the producer so its current update can finish.
                time.sleep(0)
        return {
            key: _detach_json_value(item, dict_copy_attempts=dict_copy_attempts)
            for key, item in items
        }
    if isinstance(value, (list, tuple)):
        return [
            _detach_json_value(item, dict_copy_attempts=dict_copy_attempts)
            for item in tuple(value)
        ]
    return value


def _replace_synthetic_scan_artifact(source: Path, destination: Path) -> None:
    """Publish evidence despite a brief Windows GUI/AV sharing lock."""
    for attempt in range(20):
        try:
            os.replace(source, destination)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.05 * (attempt + 1))


def _interleaved_bit_plane_counts(
    received_bits: List[int], truth_bits: List[int], bits_per_symbol: int,
) -> tuple[List[int], List[int]]:
    """Count errors in hard-byte LSB-first bit planes."""
    if bits_per_symbol <= 0:
        raise ValueError("bits_per_symbol must be positive")
    if len(received_bits) != len(truth_bits):
        raise ValueError("received_bits and truth_bits must have equal length")
    if len(received_bits) % bits_per_symbol:
        raise ValueError("bit count must be divisible by bits_per_symbol")

    errors = []
    totals = []
    for plane in range(bits_per_symbol):
        received_plane = received_bits[plane::bits_per_symbol]
        truth_plane = truth_bits[plane::bits_per_symbol]
        errors.append(sum(a != b for a, b in zip(received_plane, truth_plane)))
        totals.append(len(truth_plane))
    return errors, totals


def _decoded_payload_display(result: Dict[str, Any]) -> str:
    """Build the FEC payload text directly from a DecodeExport ZMQ event."""
    raw_payload = str(result.get("payload_ascii", "") or "").strip()
    marker = raw_payload.find("pkt_")
    payload = raw_payload[marker:] if marker >= 0 else raw_payload
    packet_id = str(result.get("packet_id_decoded", "") or "")
    printable_tail = (
        payload[len(packet_id):]
        if packet_id and payload.startswith(packet_id)
        else payload
    ).strip(". ").strip()
    if packet_id and not printable_tail:
        frame_bytes = result.get("frame_bytes")
        byte_text = (
            f"\nDecoded bytes: {frame_bytes}"
            if frame_bytes is not None
            else ""
        )
        return f"{packet_id}\nZero-padded payload (no extra printable text){byte_text}"
    return payload or raw_payload


def _fec_decode_summary(
    hard_decisions: List[int], encoding: int, frame_bytes: int,
    expected_psdu: bytes, soft_bits=None,
) -> Dict[str, Any]:
    """Decode one hard-decision block and classify exact post-FEC success."""
    try:
        mode = data_decoder_mode()
        if mode == 'soft' and soft_bits is None:
            raise ValueError('Soft DATA decoder requires confidence observations')
        decoded = (decode_soft_frame(soft_bits, encoding, frame_bytes) if mode == 'soft'
                   else decode_legacy_frame(hard_decisions, encoding, frame_bytes))
        shared_bytes = min(len(decoded.psdu), len(expected_psdu))
        post_viterbi_errors = sum(
            (decoded.psdu[index] ^ expected_psdu[index]).bit_count()
            for index in range(shared_bytes)
        )
        post_viterbi_errors += 8 * abs(
            len(decoded.psdu) - len(expected_psdu)
        )
        success = bool(decoded.crc_ok and decoded.psdu == expected_psdu)
        return {
            "block_error": 0 if success else 1,
            "decode_success": success,
            "crc_ok": bool(decoded.crc_ok),
            "viterbi_path_metric": decoded.viterbi_path_metric,
            "data_decoder": mode,
            "post_viterbi_bit_errors": int(post_viterbi_errors),
            "post_viterbi_total_bits": int(len(expected_psdu) * 8),
            "decoded_psdu": decoded.psdu,
            "decoded_payload_text": printable_payload(decoded.payload),
        }
    except (TypeError, ValueError) as exc:
        # No decoded PSDU exists to compare. Score every missing payload bit as
        # wrong so BER remains a post-Viterbi payload metric with an auditable
        # numerator/denominator instead of silently mixing in coded-bit BER.
        payload_bits = int(len(expected_psdu) * 8)
        return {
            "block_error": 1,
            "decode_success": False,
            "crc_ok": False,
            "viterbi_path_metric": None,
            "post_viterbi_bit_errors": payload_bits,
            "post_viterbi_total_bits": payload_bits,
            "post_viterbi_failure_penalty": True,
            "data_decoder": mode,
            "decoded_psdu": b"",
            "decoded_payload_text": "",
            "decode_error": str(exc),
        }


def _ls_fec_process_init() -> None:
    """Keep LS FEC off the inference core on the four-core SDR host."""
    if os.name != "nt" or (os.cpu_count() or 1) <= 2:
        return
    import ctypes
    kernel32 = ctypes.windll.kernel32
    kernel32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    kernel32.SetProcessAffinityMask.restype = ctypes.c_int
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    cpu = cpu_plan()["ls"] if os.environ.get("WIFI_PARALLEL_PILOT_PROCESSES") == "1" else 2
    if not kernel32.SetProcessAffinityMask(kernel32.GetCurrentProcess(), 1 << cpu):
        logging.getLogger(__name__).warning("LS FEC CPU affinity could not be set")


def _ls_fec_job(packet_id: int, hard_decisions: bytes, encoding: int, frame_bytes: int,
                expected_psdu: bytes, l_sig_valid: bool,
                l_sig_identity: Any, soft_bits=None, gain_soft=None, control_log_file=None) -> tuple[int, Dict[str, Any], float, float, float]:
    """Decode only LS hard decisions; no IQ or mutable receiver state crosses processes."""
    started_perf = time.perf_counter()
    fec = _fec_decode_summary(hard_decisions, encoding, frame_bytes, expected_psdu, soft_bits)
    fec["l_sig_identity"] = l_sig_identity
    fec["l_sig_valid"] = l_sig_valid
    if not l_sig_valid:
        _apply_lsig_fec_erasure(fec)
    if gain_soft is not None:
        control=_fec_decode_summary(hard_decisions,encoding,frame_bytes,expected_psdu,gain_soft)
        if not l_sig_valid:_apply_lsig_fec_erasure(control)
        if control_log_file:
            with open(control_log_file,'a',encoding='utf-8') as stream:
                stream.write(json.dumps(dict(packet_id=packet_id,fec={k:v for k,v in control.items() if k!='decoded_psdu'}))+'\n')
    done_perf = time.perf_counter()
    return packet_id, fec, done_perf, time.time(), (done_perf - started_perf) * 1000.0


def _post_viterbi_ber(
    result: Dict[str, Any],
    *,
    error_key: str = "post_viterbi_bit_errors",
    total_key: str = "post_viterbi_total_bits",
    fallback_key: str = "ber",
) -> float:
    """Return decoded-payload BER, falling back only when FEC data is absent."""
    errors = result.get(error_key)
    total = result.get(total_key)
    if errors is not None and total is not None and int(total) > 0:
        return float(errors) / float(total)
    return float(result.get(fallback_key, 0.0) or 0.0)


def _measure_degraded_ls_header(data, channel_symbols, trusted_identity):
    """Replace acquisition header status with the degraded LS measurement."""
    from backend.lsig_hypotheses import decode_ls_header
    data["_pre_overlay_l_sig_validated"] = data.get("_raw_l_sig_validated", False)
    data["_pre_overlay_l_sig_identity"] = data.get("_raw_l_sig_identity")
    identity, diagnostic = decode_ls_header(channel_symbols[:3])
    data["_raw_l_sig_identity"] = tuple(identity[:2]) if identity else None
    data["_raw_l_sig_validated"] = (
        identity is not None and
        (trusted_identity is None or identity[:2] == trusted_identity)
    )
    data["_lsig_diagnostic"] = diagnostic


def _score_lsig_erasure(
    ber: float, errors: int, total: int, frame_bers: list,
    l_sig_valid: bool,
) -> tuple[float, int, int, list]:
    """Score an undecodable packet as an erasure in every DATA symbol.

    The returned BER is an erasure-penalized link metric, not an observed
    slicer error rate. Keep the latter separately for diagnostics.
    """
    if not l_sig_valid:
        return 1.0, int(total), int(total), [1.0] * len(frame_bers)
    return ber, errors, total, frame_bers


def _apply_lsig_fec_erasure(fec: Dict[str, Any]) -> None:
    """Prevent a diagnostic DATA decode from delivering a failed L-SIG packet."""
    fec.update({
        "decode_success": False,
        "block_error": 1,
        "crc_ok": False,
        "post_viterbi_bit_errors": fec["post_viterbi_total_bits"],
        "post_viterbi_failure_penalty": True,
        "decoded_psdu": b"",
        "decoded_payload_text": "",
    })


log = logging.getLogger(__name__)

# Default ZMQ port range for RX bundle/decode export
_DEFAULT_ZMQ_PORT = 5555
_STARTUP_READINESS_TIMEOUT_S = 45.0
_STARTUP_MIN_POST_CALIBRATION_BER_POINTS = 3
_SYNTHETIC_NOISE_MIN_DB = -20.0
from backend.synthetic_scan_settings import SCAN_MAX_SNR_DB, SCAN_NOISE_MAX_DB
_SYNTHETIC_NOISE_MAX_DB = SCAN_NOISE_MAX_DB
_SYNTHETIC_RETAKE_MIN_TARGET_DB = 6.0
_SYNTHETIC_RETAKE_MAX_TARGET_DB = 24.0
_SYNTHETIC_RETAKE_JUMP_BER = 0.01
_SYNTHETIC_SCAN_STEP_DB = 0.5
_SYNTHETIC_SCAN_COARSE_STEP_DB = 1.0
_SYNTHETIC_SCAN_COARSE_BLER_LIMIT = 0.06
_SYNTHETIC_SCAN_ENDPOINT_STEP_DB = 0.25
_SYNTHETIC_SCAN_ENDPOINT_REFINEMENT_BLER = 0.50
_SYNTHETIC_SCAN_END_BLER = float(os.environ.get(
    "WIFI_SYNTHETIC_SCAN_END_BLER", "0.50",
))
_SYNTHETIC_SCAN_END_BLER_TOLERANCE = 0.0
_SYNTHETIC_SCAN_SAMPLE_COUNT = int(os.environ.get(
    "WIFI_SYNTHETIC_SCAN_SAMPLE_COUNT", "100",
))
_SYNTHETIC_SCAN_MAX_POINTS = int(os.environ.get(
    "WIFI_SYNTHETIC_SCAN_MAX_POINTS", "0",
))
_SYNTHETIC_SCAN_REQUIRE_MATCHED_TELEMETRY = os.environ.get(
    "WIFI_SYNTHETIC_SCAN_REQUIRE_MATCHED_TELEMETRY", "0",
).strip().lower() in {"1", "true", "yes", "on"}
_SYNTHETIC_SCAN_REQUIRE_PAYLOAD_CROSSINGS = os.environ.get(
    "WIFI_SYNTHETIC_SCAN_REQUIRE_PAYLOAD_CROSSINGS", "0",
).strip().lower() in {"1", "true", "yes", "on"}
_SYNTHETIC_SCAN_REQUIRE_THRESHOLD_BRACKETS = os.environ.get(
    "WIFI_SYNTHETIC_SCAN_REQUIRE_THRESHOLD_BRACKETS", "0",
).strip().lower() in {"1", "true", "yes", "on"}
_SYNTHETIC_SCAN_MIN_TRIGGER_RATE_FRACTION = float(os.environ.get(
    "WIFI_SYNTHETIC_SCAN_MIN_TRIGGER_RATE_FRACTION", "0",
))
_SYNTHETIC_TELEMETRY_JOIN_GRACE_S = float(os.environ.get(
    "WIFI_SYNTHETIC_TELEMETRY_JOIN_GRACE_S", "2.0",
))
if _SYNTHETIC_SCAN_SAMPLE_COUNT <= 0:
    raise ValueError("WIFI_SYNTHETIC_SCAN_SAMPLE_COUNT must be positive")
if _SYNTHETIC_SCAN_MAX_POINTS < 0:
    raise ValueError("WIFI_SYNTHETIC_SCAN_MAX_POINTS must be nonnegative")
if not 0.20 < _SYNTHETIC_SCAN_END_BLER <= 1.0:
    raise ValueError("WIFI_SYNTHETIC_SCAN_END_BLER must be above 0.20 and at most 1.0")
if _SYNTHETIC_TELEMETRY_JOIN_GRACE_S <= 0.0:
    raise ValueError("WIFI_SYNTHETIC_TELEMETRY_JOIN_GRACE_S must be positive")
if not 0.0 <= _SYNTHETIC_SCAN_MIN_TRIGGER_RATE_FRACTION <= 1.0:
    raise ValueError("WIFI_SYNTHETIC_SCAN_MIN_TRIGGER_RATE_FRACTION must be from 0 to 1")
_SYNTHETIC_ISOLATION_SAMPLE_COUNT = 12
_SYNTHETIC_SCAN_DROP_COUNT = 0
_SYNTHETIC_SCAN_DURATION_S = 180.0
_SYNTHETIC_SCAN_MAX_POINT_ATTEMPTS = 3
# High-SNR QAM16 points can respond weakly to an AWGN adjustment once
# multipath, nonlinear distortion, and the interferer dominate the measured
# error.  Keep the strict 0.5 dB gate, but allow enough completed 100-packet
# windows for the feedback controller to reach it instead of aborting on a
# small, still-converging miss after five attempts.
_SYNTHETIC_SNR_CORRECTION_ATTEMPTS = 8
_SYNTHETIC_SNR_MAX_CORRECTION_STEP_DB = 3.0
_SYNTHETIC_SNR_MIN_RESPONSE_SLOPE = 0.05
_SYNTHETIC_SNR_FALLBACK_GAIN = 2.0
_SYNTHETIC_SCAN_ALPHA_PCT = 0
_SYNTHETIC_SCAN_REFLECTION_DELAY = 4
# Keep the SNR waterfall isolated from residual-CFO stress. The shared
# equalization path does not yet perform per-DATA-symbol pilot CPE tracking.
_SYNTHETIC_SCAN_CFO = 0.0
_SYNTHETIC_SCAN_CHANNEL_PROFILE = os.environ.get(
    "WIFI_SYNTHETIC_SCAN_CHANNEL_PROFILE", "typical_office_nlos"
)
_SYNTHETIC_SCAN_CHANNEL_SEED = int(os.environ.get(
    "WIFI_SYNTHETIC_SCAN_CHANNEL_SEED", "80211",
))
_SYNTHETIC_SCAN_FADING_MODE = os.environ.get("WIFI_SYNTHETIC_SCAN_FADING_MODE", "block_rayleigh")
if _SYNTHETIC_SCAN_FADING_MODE not in {"static", "block_rayleigh"}:
    raise ValueError("WIFI_SYNTHETIC_SCAN_FADING_MODE must be static or block_rayleigh")
_SYNTHETIC_SCAN_COHERENCE_PACKETS = 1
_SYNTHETIC_SCAN_CHANNEL_EVOLUTION_ALPHA = 0.10
# Validated hard nonlinear/interference profile used by the GUI default.
_SYNTHETIC_SCAN_NONLINEAR_EVM_PCT = float(os.environ.get(
    "WIFI_SYNTHETIC_SCAN_NONLINEAR_EVM_PCT", "4.0",
))
_SYNTHETIC_SCAN_NONLINEAR_AMPM_DEG = float(os.environ.get(
    "WIFI_SYNTHETIC_SCAN_NONLINEAR_AMPM_DEG", "8.0",
))
_SYNTHETIC_SCAN_NONLINEAR_MEMORY_DEPTH = int(os.environ.get(
    "WIFI_SYNTHETIC_SCAN_NONLINEAR_MEMORY_DEPTH", "2",
))
_scan_interference_sir = os.environ.get(
    "WIFI_SYNTHETIC_SCAN_INTERFERENCE_SIR_DB", "24.0",
)
_SYNTHETIC_SCAN_INTERFERENCE_SIR_DB = (
    None if _scan_interference_sir in (None, "")
    else float(_scan_interference_sir)
)
_SYNTHETIC_SCAN_INTERFERENCE_TONE_OFFSET = float(os.environ.get(
    "WIFI_SYNTHETIC_SCAN_INTERFERENCE_TONE_OFFSET", "7.25",
))
_SYNTHETIC_SCAN_ADAPTATION_PACKETS = 12
_SYNTHETIC_SNR_TUNE_TOLERANCE_DB = 0.25
# The scan step is 0.5 dB and the 100-packet LTF estimate can fluctuate by
# tenths of a dB. Accept the closest corrected point within one scan step and
# always persist its exact measured SNR for analysis.
_SYNTHETIC_SNR_POINT_TOLERANCE_DB = 0.50
_SYNTHETIC_EVM_RMS_RATIO_MIN = 0.75
_SYNTHETIC_EVM_RMS_RATIO_MAX = 1.25
_SCAN_HIGH_BER_THRESHOLD = 0.01
_SCAN_BLER_LIMIT = 0.10
_SCAN_BOOTSTRAP_SAMPLES = 2000
_RF_SCAN_STEP_DB = 1.0
_RF_SCAN_STEP_SECONDS = 5.0
_CAPTURE_TAIL_SYMBOL_COUNT = 4
_CAPTURE_TAIL_MIN_RMS_RATIO = 0.20


def _capture_tail_power_integrity(symbols_64: List[np.ndarray]) -> Dict[str, Any]:
    """Detect a localized power collapse at the end of a captured frame."""
    data_symbols = np.asarray(symbols_64[3:], dtype=np.complex128)
    if data_symbols.ndim != 2 or data_symbols.shape[0] == 0:
        return {
            "passed": False,
            "reason": "missing_data_symbols",
            "tail_min_rms_ratio": 0.0,
        }

    active_symbols = data_symbols[:, _ACTIVE_SUBCARRIER_MASK]
    symbol_rms = np.sqrt(np.mean(np.abs(active_symbols) ** 2, axis=1))
    reference_rms = float(np.median(symbol_rms))
    tail_count = min(_CAPTURE_TAIL_SYMBOL_COUNT, len(symbol_rms))
    tail_min_rms = float(np.min(symbol_rms[-tail_count:]))
    ratio = (
        tail_min_rms / reference_rms
        if np.isfinite(reference_rms) and reference_rms > np.finfo(float).eps
        else 0.0
    )
    passed = bool(np.isfinite(ratio) and ratio >= _CAPTURE_TAIL_MIN_RMS_RATIO)
    return {
        "passed": passed,
        "reason": None if passed else "tail_power_collapse",
        "tail_min_rms_ratio": float(ratio),
        "tail_min_rms": tail_min_rms,
        "reference_rms": reference_rms,
        "tail_symbol_count": tail_count,
    }


def _wilson_upper_bound(errors: int, samples: int, z: float = 1.959963984540054) -> float:
    """Return the two-sided 95% Wilson interval upper bound for a rate."""
    if samples <= 0:
        return 1.0
    probability = min(max(float(errors) / float(samples), 0.0), 1.0)
    denominator = 1.0 + z * z / samples
    center = probability + z * z / (2.0 * samples)
    radius = z * math.sqrt(
        probability * (1.0 - probability) / samples
        + z * z / (4.0 * samples * samples)
    )
    return min(1.0, (center + radius) / denominator)


def _paired_bootstrap_mean_ci(
    adapted: List[float], baseline: List[float],
) -> tuple[float, float]:
    """Return a deterministic paired-bootstrap CI for adapted-minus-baseline."""
    differences = np.asarray(adapted, dtype=np.float64) - np.asarray(
        baseline, dtype=np.float64
    )
    if differences.size == 0:
        return float("inf"), float("inf")
    if differences.size == 1 or np.all(differences == differences[0]):
        value = float(np.mean(differences))
        return value, value
    rng = np.random.default_rng(20260820)
    indices = rng.integers(
        0, differences.size, size=(_SCAN_BOOTSTRAP_SAMPLES, differences.size)
    )
    bootstrap_means = differences[indices].mean(axis=1)
    low, high = np.percentile(bootstrap_means, [2.5, 97.5])
    return float(low), float(high)


class BackendController:
    def __init__(self) -> None:
        self._session = SessionStateMachine()
        self._session_id: Optional[str] = None
        self._run_folder: Optional[Path] = None
        self._waveform_telemetry_path: Optional[Path] = None
        self._waveform_telemetry_offset: int = 0
        self._waveform_telemetry_by_timestamp_ns: Dict[
            tuple, Dict[str, Any]
        ] = {}
        self._cfg: Optional[SessionConfig] = None
        self._live_tx_atten_db: float = 0.0
        self._live_rx_gain_db: float = 0.0
        self._save_ai_raw_packets: bool = True
        self._artifact_writer = None
        self._artifact_writer_status = {}
        self._ingest_timing_lock = threading.Lock()
        self._ingest_timings = {}
        self._viterbi_enabled: bool = True
        self._latest_decoded_payload_text: str = ""
        self._latest_decoded_packet_id: Optional[str] = None
        self._latest_decoded_pre_viterbi_errors: Optional[int] = None
        self._latest_decoded_pre_viterbi_total_bits: Optional[int] = None
        self._decoded_payload_log_path: Optional[Path] = None
        self._decoded_payload_log_offset: int = 0
        self._ber_scan_stop_event = threading.Event()
        self._ber_scan_thread: Optional[threading.Thread] = None
        self._active_scan_type: Optional[str] = None
        self._tx_plan: Optional[TxPlan] = None
        self._truth_ledger: Optional[TruthLedger] = None
        self._tx_proc: Optional[subprocess.Popen] = None
        self._rx_proc: Optional[subprocess.Popen] = None
        self._txrx_proc: Optional[subprocess.Popen] = None  # combined mode (ISS-023)
        self._network_monitor: Optional[NetworkAdapterMonitor] = None
        self._network_diag_summary: Dict[str, Any] = {}
        self._health = HealthMonitor()
        self._log_handler: Optional[logging.FileHandler] = None
        self._tx_payload_path: Optional[Path] = None
        self._tx_payload_sha256: Optional[str] = None
        # Bundle-path telemetry (post-single-tap redesign, 2026-04-10).
        # Counts bundles seen on the `bundle` ZMQ topic â€” feeds persistence,
        # header stats, suppression accounting, and decode pairing.  Does
        # NOT contribute to the paired BER chart; that is ai_raw-only.
        self._bundles_ingested: int = 0
        self._decodes_received: int = 0
        self._decodes_resolved: int = 0
        self._recent_bundles_by_seq: Dict[int, PacketBundle] = {}
        self._recent_bundle_seq_order: List[int] = []
        self._recent_bundle_seq_limit: int = 256
        self._recent_packet_id_by_seq: Dict[int, int] = {}
        self._zmq_thread: Optional[threading.Thread] = None
        self._zmq_running: bool = False
        self._zmq_port: int = _DEFAULT_ZMQ_PORT
        self._zmq_bundle_count: int = 0
        self._zmq_ai_count: int = 0
        self._zmq_decode_count: int = 0
        self._zmq_bundle_last_ts: Optional[float] = None
        self._zmq_ai_last_ts: Optional[float] = None
        self._zmq_decode_last_ts: Optional[float] = None
        self._zmq_bundle_last_id: Optional[str] = None
        self._zmq_ai_last_id: Optional[int] = None
        self._zmq_decode_last_id: Optional[str] = None
        self._metrics_engine: Optional[MetricsEngine] = None
        self._snapshot_seq: int = 0
        self._session_encoding: int = -1
        # Demo default: lock mode ON.  Prevents same-encoding retriggers from
        # flushing in-progress frames.  Demo-specific policy for controlled
        # single-session loopback â€” not a general receiver claim.  See ISS-012.
        self._frame_lock_mode: bool = True
        self._diag_foreign_ignored: int = 0
        self._diag_same_enc_flushed: int = 0
        self._diag_symbols_skipped: int = 0
        self._diag_lock_entered: int = 0
        self._diag_lock_starts_ignored: int = 0
        self._diag_lock_completed: int = 0
        self._diag_lock_failed: int = 0
        self._txrx_rx_overruns: int = 0
        self._txrx_tx_underruns: int = 0
        self._txrx_buffer_health_last_line: str = ""
        self._txrx_buffer_monitor_started_perf: Optional[float] = None
        self._txrx_rx_first_event_perf: Optional[float] = None
        self._txrx_rx_last_event_perf: Optional[float] = None
        self._txrx_rx_first_event_time: Optional[str] = None
        self._txrx_rx_last_event_time: Optional[str] = None
        self._txrx_rx_last_interval_s: Optional[float] = None
        self._txrx_rx_longest_clean_interval_s: float = 0.0
        self._txrx_tx_first_event_perf: Optional[float] = None
        self._txrx_tx_last_event_perf: Optional[float] = None
        self._txrx_tx_first_event_time: Optional[str] = None
        self._txrx_tx_last_event_time: Optional[str] = None
        self._txrx_tx_last_interval_s: Optional[float] = None
        self._txrx_tx_longest_clean_interval_s: float = 0.0
        # Startup readiness begins when the flowgraph's ready marker appears.
        # The GUI is released by observed receiver progress, not a fixed sleep.
        self._radio_start_time: Optional[float] = None
        self._startup_readiness_timeout_s: float = (
            _STARTUP_READINESS_TIMEOUT_S
        )
        # AI bridge (Stage 8b) â€” runs on a dedicated thread to avoid
        # Inference and BONG adaptation use separate workers so model updates
        # never block packet inference or the ZMQ listener.
        self._ai_bridge: Optional[AiBridge] = None
        self._ai_codebook_lookup: Dict[tuple, int] = {}  # (encoding, frame_bytes) â†’ loop_index
        self._ai_packets_processed: int = 0
        self._backend_rejections: Dict[str, int] = {}
        # Absorb short packet receiver/UDP bursts without allowing model work to run
        # on the ingest thread. The normal GUI live rate is seven packets/s.
        self._ai_queue: queue.Queue = queue.Queue(maxsize=256)
        self._ai_training_queue: queue.Queue = queue.Queue(maxsize=256)
        self._ber_scan_results: Optional[dict] = None
        self._synthetic_scan_sequence: int = 0
        self._auto_stop_requested = threading.Event()
        self._ai_thread: Optional[threading.Thread] = None
        self._ai_running: bool = False
        self._ls_fec_pool: Optional[ProcessPoolExecutor] = None
        self._ls_fec_slots = threading.BoundedSemaphore(256)
        self._ls_fec_parallel_count = 0
        self._ls_fec_local_fallback_count = 0
        self._parallel_pilot_receiver = None
        self._parallel_pilot_packet_count = 0
        self._parallel_pilot_input_copy_ms = 0.0
        self._parallel_pilot_join_ms = 0.0
        self._parallel_pilot_bong_service_ms = 0.0
        self._parallel_pilot_sgd_service_ms = 0.0
        self._parallel_pilot_failure: Optional[str] = None
        self._ai_training_thread: Optional[threading.Thread] = None
        self._ai_training_running: bool = False
        self._ai_training_active_packet_id: Optional[int] = None
        self._ai_training_updates: int = 0
        self._ai_training_dropped: int = 0
        self._ai_packets_dropped: int = 0
        self._ai_scan_jobs_discarded: int = 0
        self._ai_last_inference_model_update_index: int = 0
        self._ai_last_inference_training_packet_id: Optional[int] = None
        self._ai_inference_queue_wait_last_ms: Optional[float] = None
        self._ai_inference_queue_wait_avg_ms: Optional[float] = None
        self._ai_inference_queue_wait_max_ms: float = 0.0
        self._ai_training_queue_wait_last_ms: Optional[float] = None
        self._ai_training_queue_wait_avg_ms: Optional[float] = None
        self._ai_training_queue_wait_max_ms: float = 0.0
        self._ai_worker_active_packet_id: Optional[int] = None
        self._ai_worker_started_perf: Optional[float] = None
        self._ai_lock = threading.Lock()  # protects matching maps and BER series
        # Training toggle: user-controlled via GUI (default on)
        self._ai_training_enabled: bool = True
        self._ai_training_suppressed: bool = False
        self._ai_training_packet_budget: Optional[int] = None
        self._ai_inference_suppressed: bool = False
        # --- Packet-ID matched BER tracking ---
        # Separate result maps keyed by packet_id (absolute trigger seq).
        # Only packets present in BOTH maps produce paired BER chart points.
        _STALE_WINDOW = 200  # drop unmatched entries older than this many IDs
        self._stale_window: int = _STALE_WINDOW
        self._classical_results: Dict[int, dict] = {}  # {packet_id: {ber, n_errors, n_total}}
        self._ai_results: Dict[int, dict] = {}          # {packet_id: {ber, n_errors, n_total}}
        # Per-frame BER keyed by packet_id, bounded to constellation buffer size.
        # List[float] of length n_data; NaN if a frame had no bits.
        from collections import OrderedDict as _OrderedDict
        self._classical_frame_bers: _OrderedDict = _OrderedDict()
        self._ai_frame_bers: _OrderedDict = _OrderedDict()
        self._frame_ber_max: int = 200  # match ai_bridge._CONSTELLATION_BUFFER_SIZE
        # Original-CNN values are appended after packet_id to preserve the
        # legacy packet-id position at tuple index 3.
        self._paired_ber_series: List[tuple] = []
        self._paired_snr_series: List[tuple] = []
        self._paired_bler_series: List[tuple] = []
        self._paired_scan_metadata: Dict[int, Dict[str, Any]] = {}
        self._classical_block_errors: int = 0
        self._ai_block_errors: int = 0
        self._original_cnn_block_errors: int = 0
        self._blocks_compared: int = 0
        self._latest_comparison_packet_id: Optional[int] = None
        self._latest_classical_decoded_payload_text: str = ""
        self._latest_classical_decode_success: Optional[bool] = None
        self._latest_classical_pre_viterbi_errors: Optional[int] = None
        self._latest_classical_pre_viterbi_total_bits: Optional[int] = None
        self._latest_classical_viterbi_path_metric: Optional[int] = None
        self._latest_classical_post_viterbi_errors: Optional[int] = None
        self._latest_classical_post_viterbi_total_bits: Optional[int] = None
        self._latest_ai_decoded_payload_text: str = ""
        self._latest_ai_decode_success: Optional[bool] = None
        self._latest_ai_pre_viterbi_errors: Optional[int] = None
        self._latest_ai_pre_viterbi_total_bits: Optional[int] = None
        self._latest_ai_viterbi_path_metric: Optional[int] = None
        self._latest_ai_post_viterbi_errors: Optional[int] = None
        self._latest_ai_post_viterbi_total_bits: Optional[int] = None
        self._latest_original_cnn_decode_success: Optional[bool] = None
        self._latest_original_cnn_pre_viterbi_errors: Optional[int] = None
        self._latest_original_cnn_pre_viterbi_total_bits: Optional[int] = None
        self._latest_original_cnn_viterbi_path_metric: Optional[int] = None
        self._latest_original_cnn_post_viterbi_errors: Optional[int] = None
        self._latest_original_cnn_post_viterbi_total_bits: Optional[int] = None
        self._paired_index: int = 0
        self._max_classical_pid: int = 0
        self._max_ai_pid: int = 0
        # Weighted BER accumulators (total_errors / total_bits), kept separate
        self._ai_total_errors: int = 0
        self._ai_total_bits: int = 0
        self._original_cnn_total_errors: int = 0
        self._original_cnn_total_bits: int = 0
        self._ai_bit_plane_n_bpsc: Optional[int] = None
        self._ai_bit_plane_errors: List[int] = []
        self._ai_bit_plane_totals: List[int] = []
        self._classical_total_errors: int = 0
        self._classical_total_bits: int = 0
        # --- Single-tap classical/AI path counters ---
        # `_classical_computed_count` is the monotonic number of packets for
        # which the fast classical path (ai_bridge.compute_classical_only)
        # produced a BER against truth.  `_paired_count` is the number of
        # those packets that also produced an AI BER and were emitted as a
        # paired chart point.  Coverage = paired_count / classical_count.
        # When BONG cannot keep up with pps, paired_count falls behind while
        # classical_computed_count keeps rising â€” that gap is what we want
        # the coverage metric to expose.
        self._classical_computed_count: int = 0
        self._paired_count: int = 0
        # Rolling window of recent LTF-based SNR estimates for smoothed
        # display.  Populated in _record_classical_from_raw using the SNR
        # produced by ai_bridge._estimate_snr_db from the raw LTF pair.
        # Exposed as current_snr_db in the snapshot.
        from collections import deque as _deque
        self._ltf_ber_snr_series: _deque = _deque(maxlen=200)
        self._recent_snr_window: _deque = _deque(maxlen=10)
        from python_rx.snr_measurement import DisplaySNR
        self._preamble_snr_display = DisplaySNR()
        self._preamble_snr_records = {}
        self._preamble_snr_session = None
        self._recent_effective_snr_window: _deque = _deque(maxlen=10)
        # Desync detection
        self._desync_logged: bool = False
        self._ai_desync_suppressed_until_pid: Optional[int] = None
        # Previous channel overlay config â€” used to detect changes and reset BER
        self._prev_overlay_cfg: Optional[tuple] = None
        # QA instrumentation: forward progress (HG-11)
        self._last_paired_append_time: Optional[float] = None
        # QA instrumentation: recent decode window (HG-12)
        # Tracks last 50 decode events as (timestamp, resolved_bool) for
        # recent decode rate aligned with the BER window.
        self._recent_decode_events: List[tuple] = []
        self._RECENT_WINDOW: int = 50
        # Warmup calibration: refine hardware pre-eq from live LTF data
        self._cal_ltf_sum: Optional[Any] = None   # np.ndarray, accumulated LTF
        self._cal_ltf_count: int = 0
        self._cal_done: bool = False
        self._calibration_cutoff_packet_id: Optional[int] = None
        self._calibration_paired_ber_baseline: int = 0
        # Synthetic-noise scan timing freeze: tracks scan-wide average
        # per-frame timings and keeps the completed values stable in the
        # snapshot until the next session start/stop or next synthetic scan.
        self._synthetic_scan_timing_sum_infer_pf: float = 0.0
        self._synthetic_scan_timing_sum_train_pf: float = 0.0
        self._synthetic_scan_timing_count: int = 0
        self._synthetic_scan_timing_frozen_avg_infer_pf: Optional[float] = None
        self._synthetic_scan_timing_frozen_avg_train_pf: Optional[float] = None
        # Buffered STATISTICS lines for txrx.log.  Writing them live from the
        # backend races with the txrx subprocess stdout writer and can mangle
        # the file on Windows, so we append them once at session stop.
        self._pending_txrx_statistics_lines: List[str] = []
        self._packet_timing_by_id: Dict[int, Dict[str, Any]] = {}
        self._pending_txrx_packet_timing_lines: List[str] = []
        self._packet_decode_timing_lock = threading.Lock()
        self._packet_service_samples_ms: _deque = _deque(maxlen=10000)
        self._packet_latency_samples_ms: _deque = _deque(maxlen=10000)
        self._packet_branch_samples_ms = {
            name: _deque(maxlen=10000) for name in ("ls", "bong", "sgd")
        }
        self._packet_last_airtime_us: Optional[float] = None

    # ------------------------------------------------------------------
    # Public read-only properties
    # ------------------------------------------------------------------

    @property
    def state(self) -> SessionState:
        return self._session.state

    @property
    def session_id(self) -> Optional[str]:
        return self._session_id

    @property
    def run_folder(self) -> Optional[Path]:
        return self._run_folder

    @property
    def bundles_ingested(self) -> int:
        """Number of PacketBundles ingested in this session."""
        return self._bundles_ingested

    @property
    def decodes_received(self) -> int:
        """Number of decode-result events received."""
        return self._decodes_received

    @property
    def decodes_resolved(self) -> int:
        """Number of decode results successfully resolved against TruthLedger."""
        return self._decodes_resolved

    def _startup_readiness_snapshot(
        self, now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Return live startup gates and their bounded-timeout state.

        A fixed delay cannot prove that packets reached the receiver. Live
        display starts only after the flowgraph is ready, the 20-packet LTF
        calibration is published, and several newer packets have complete
        paired receiver results. The timeout prevents a bad/no-signal setup
        from leaving the GUI in its loading state forever.
        """
        radio_ready = self._radio_start_time is not None
        current_time = time.time() if now is None else float(now)
        elapsed_s = (
            max(0.0, current_time - self._radio_start_time)
            if radio_ready else 0.0
        )
        calibration_complete = bool(self._cal_done)
        cutoff_packet_id = self._calibration_cutoff_packet_id
        with self._ai_lock:
            paired_packet_ids = [
                int(point[3])
                for point in self._paired_ber_series
                if len(point) > 3
            ]
        if calibration_complete and cutoff_packet_id is not None:
            post_calibration_points = sum(
                packet_id > cutoff_packet_id
                for packet_id in paired_packet_ids
            )
        elif calibration_complete:
            post_calibration_points = max(
                0,
                len(paired_packet_ids) - self._calibration_paired_ber_baseline,
            )
        else:
            post_calibration_points = 0
        evidence_ready = (
            post_calibration_points
            >= _STARTUP_MIN_POST_CALIBRATION_BER_POINTS
        )
        ready = radio_ready and calibration_complete and evidence_ready
        timed_out = (
            radio_ready
            and not ready
            and elapsed_s >= self._startup_readiness_timeout_s
        )
        return {
            "radio_ready": radio_ready,
            "calibration_complete": calibration_complete,
            "calibration_packets": int(self._cal_ltf_count),
            "calibration_packets_required": int(self._CAL_MIN_PACKETS),
            "calibration_cutoff_packet_id": cutoff_packet_id,
            "post_calibration_ber_points": post_calibration_points,
            "post_calibration_ber_points_required": (
                _STARTUP_MIN_POST_CALIBRATION_BER_POINTS
            ),
            "ready": ready,
            "timed_out": timed_out,
            "elapsed_s": elapsed_s,
            "timeout_s": self._startup_readiness_timeout_s,
        }

    def metrics_snapshot(self, *, include_packet_evidence: bool = True) -> Dict[str, Any]:
        """
        Return a metrics snapshot dict suitable for writing to metrics_snapshot.json.

        Includes monotonic snapshot_seq, session state, BER series,
        average BER, and suppression accounting.
        """
        self._snapshot_seq += 1
        self._refresh_decoded_payload_from_log()
        import time as _time

        state_str = self._session.state.value
        # Map session states to viewer-friendly terminal states
        if state_str == "idle" and self._snapshot_seq > 1:
            state_str = "stopped"

        snap: Dict[str, Any] = {
            "session_id": self._session_id or "",
            "state": state_str,
            "snapshot_seq": self._snapshot_seq,
            "snapshot_seq_kind": "backend_metrics_refresh",
            "snapshot_seq_is_frame_count": False,
            "ber_series": [],
            "average_ber": None,
            "suppression": {},
            "timestamp_s": _time.time(),
        }
        writer = getattr(self, "_artifact_writer", None)
        snap["artifact_writer"] = writer.status() if writer is not None else getattr(self, "_artifact_writer_status", {})
        snap["ingest_timing_ms"] = self._ingest_timing_snapshot()

        if self._metrics_engine is not None:
            snap["ber_series"] = self._metrics_engine.ber_series
            snap["average_ber"] = self._metrics_engine.average_ber
            snap["suppression"] = self._metrics_engine.accounting.summary()
            snap["header_stats"] = self._metrics_engine.header_stats
            # Smoothed SNR: mean of the last 10 per-bundle SNR values so the
            # display doesn't jitter on a single outlier frame.
            if len(self._recent_snr_window) > 0:
                snap["current_snr_db"] = round(
                    sum(self._recent_snr_window) / len(self._recent_snr_window), 2
                )
            else:
                snap["current_snr_db"] = self._metrics_engine.latest_snr_db
            # Effective SNR: post-overlay estimate.  None when no overlay active.
            if len(self._recent_effective_snr_window) > 0:
                snap["effective_snr_db"] = round(
                    sum(self._recent_effective_snr_window) / len(self._recent_effective_snr_window), 2
                )
        snap["tx_gain_db"] = -float(self._live_tx_atten_db)
        snap["rx_gain_db"] = float(self._live_rx_gain_db)
        if self._cfg is not None:
            snap["tx_bandwidth_hz"] = float(self._cfg.sample_rate_hz)
            snap["rx_bandwidth_hz"] = float(self._cfg.sample_rate_hz)
            snap["tx_rate_pps"] = float(self._cfg.tx_rate_pps)
            snap["viterbi_enabled"] = bool(self._viterbi_enabled)
        if self._tx_plan is not None:
            from metrics.codebook import MAC_OVERHEAD
            snap["tx_psdu_sizes_bytes"] = [
                len(packet.payload_bytes) + MAC_OVERHEAD
                for packet in self._tx_plan.packet_loop
            ]
            snap["tx_packet_repeat_count"] = int(self._tx_plan.packet_repeat_count)
        snap["ai_inference_suppressed"] = bool(self._ai_inference_suppressed)
        snap["save_ai_raw_packets"] = bool(self._save_ai_raw_packets)
        snap["latest_decoded_payload_text"] = self._latest_decoded_payload_text
        snap["latest_decoded_packet_id"] = self._latest_decoded_packet_id
        snap["latest_decoded_pre_viterbi_errors"] = self._latest_decoded_pre_viterbi_errors
        snap["latest_decoded_pre_viterbi_total_bits"] = self._latest_decoded_pre_viterbi_total_bits
        snap["decodes_received"] = int(self._decodes_received)
        snap["decodes_resolved"] = int(self._decodes_resolved)
        snap["zmq_diag"] = {
            "bundle_count": int(self._zmq_bundle_count),
            "ai_raw_count": int(self._zmq_ai_count),
            "decode_count": int(self._zmq_decode_count),
            "bundle_last_ts": self._zmq_bundle_last_ts,
            "ai_raw_last_ts": self._zmq_ai_last_ts,
            "decode_last_ts": self._zmq_decode_last_ts,
            "bundle_last_id": self._zmq_bundle_last_id,
            "ai_raw_last_id": self._zmq_ai_last_id,
            "decode_last_id": self._zmq_decode_last_id,
        }

        # AI metrics (Stage 8b) â€” read under lock for thread safety
        with self._ai_lock:
            # Sort by packet_id (element [3]) so the chart displays in
            # packet order even when AI results arrive out of order.
            snap["paired_ber_series"] = sorted(
                self._paired_ber_series, key=lambda p: p[3],
            )
            snap["paired_snr_series"] = list(self._paired_snr_series)
            snap["ltf_ber_snr_series"] = list(self._ltf_ber_snr_series)
            snap["paired_bler_series"] = sorted(
                self._paired_bler_series, key=lambda p: p[3],
            )
            snap["paired_scan_metadata"] = (
                dict(self._paired_scan_metadata) if include_packet_evidence else {}
            )
            snap["packet_evidence_in_snapshot"] = include_packet_evidence
            snap["average_classical_bler"] = (
                self._classical_block_errors / self._blocks_compared
                if self._blocks_compared else None
            )
            snap["average_ai_bler"] = (
                self._ai_block_errors / self._blocks_compared
                if self._blocks_compared else None
            )
            snap["average_original_cnn_bler"] = (
                self._original_cnn_block_errors / self._blocks_compared
                if self._blocks_compared else None
            )
            snap["blocks_compared"] = self._blocks_compared
            snap["latest_comparison_packet_id"] = self._latest_comparison_packet_id
            latest_optimizer_metadata = self._paired_scan_metadata.get(
                self._latest_comparison_packet_id, {}
            )
            latest_rms_values = latest_optimizer_metadata.get(
                "bong_sgd_pre_slicer_rms_delta_per_symbol", []
            )
            latest_max_values = latest_optimizer_metadata.get(
                "bong_sgd_pre_slicer_max_delta_per_symbol", []
            )
            latest_target_norms = latest_optimizer_metadata.get(
                "pilot_residual_target_norms", []
            )
            latest_disagreements = sum(
                latest_optimizer_metadata.get(
                    "bong_sgd_hard_bit_disagreements_per_symbol", []
                )
            )
            latest_compared = sum(
                latest_optimizer_metadata.get(
                    "bong_sgd_hard_bits_compared_per_symbol", []
                )
            )
            snap["latest_bong_sgd_pre_slicer_rms_delta"] = (
                math.sqrt(sum(value * value for value in latest_rms_values)
                          / len(latest_rms_values))
                if latest_rms_values else None
            )
            snap["latest_bong_sgd_pre_slicer_max_delta"] = (
                max(latest_max_values) if latest_max_values else None
            )
            snap["latest_bong_sgd_hard_bit_disagreements"] = (
                int(latest_disagreements)
            )
            snap["latest_bong_sgd_hard_bits_compared"] = int(latest_compared)
            snap["latest_bong_sgd_hard_bit_disagreement_rate"] = (
                latest_disagreements / latest_compared
                if latest_compared else None
            )
            snap["latest_pilot_residual_target_norm_mean"] = (
                sum(latest_target_norms) / len(latest_target_norms)
                if latest_target_norms else None
            )
            snap["latest_pilot_residual_target_norm_max"] = (
                max(latest_target_norms) if latest_target_norms else None
            )
            latest_learning = latest_optimizer_metadata.get(
                "pilot_optimizer_learning", {}
            )
            latest_learning_summary = {}
            for optimizer in ("bong", "sgd"):
                before = latest_learning.get(
                    f"{optimizer}_loss_before", []
                )
                after = latest_learning.get(f"{optimizer}_loss_after", [])
                before_sum = sum(before)
                latest_learning_summary[optimizer] = {
                    "loss_before_mean": (
                        before_sum / len(before) if before else None
                    ),
                    "loss_after_mean": (
                        sum(after) / len(after) if after else None
                    ),
                    "relative_loss_reduction": (
                        1.0 - sum(after) / before_sum
                        if before_sum > 0.0 and after else None
                    ),
                    "prediction_norm_before_mean": (
                        sum(latest_learning.get(
                            f"{optimizer}_prediction_norm_before", []
                        )) / len(latest_learning.get(
                            f"{optimizer}_prediction_norm_before", []
                        )) if latest_learning.get(
                            f"{optimizer}_prediction_norm_before", []
                        ) else None
                    ),
                    "prediction_norm_after_mean": (
                        sum(latest_learning.get(
                            f"{optimizer}_prediction_norm_after", []
                        )) / len(latest_learning.get(
                            f"{optimizer}_prediction_norm_after", []
                        )) if latest_learning.get(
                            f"{optimizer}_prediction_norm_after", []
                        ) else None
                    ),
                    "step_acceptance_rate": (
                        sum(latest_learning.get(
                            f"{optimizer}_step_accepted", []
                        )) / len(latest_learning.get(
                            f"{optimizer}_step_accepted", []
                        )) if latest_learning.get(
                            f"{optimizer}_step_accepted", []
                        ) else None
                    ),
                    "posterior_reliability_mean": (
                        sum(latest_learning.get(
                            f"{optimizer}_posterior_reliability", []
                        )) / len(latest_learning.get(
                            f"{optimizer}_posterior_reliability", []
                        )) if latest_learning.get(
                            f"{optimizer}_posterior_reliability", []
                        ) else None
                    ),
                }
            snap["latest_pilot_optimizer_learning"] = latest_learning_summary
            snap["latest_classical_decoded_payload_text"] = (
                self._latest_classical_decoded_payload_text
            )
            snap["latest_classical_decode_success"] = (
                self._latest_classical_decode_success
            )
            snap["latest_classical_pre_viterbi_errors"] = (
                self._latest_classical_pre_viterbi_errors
            )
            snap["latest_classical_pre_viterbi_total_bits"] = (
                self._latest_classical_pre_viterbi_total_bits
            )
            snap["latest_classical_viterbi_path_metric"] = (
                self._latest_classical_viterbi_path_metric
            )
            snap["latest_classical_post_viterbi_errors"] = (
                self._latest_classical_post_viterbi_errors
            )
            snap["latest_classical_post_viterbi_total_bits"] = (
                self._latest_classical_post_viterbi_total_bits
            )
            snap["latest_ai_decoded_payload_text"] = (
                self._latest_ai_decoded_payload_text
            )
            snap["latest_ai_decode_success"] = self._latest_ai_decode_success
            snap["latest_ai_pre_viterbi_errors"] = (
                self._latest_ai_pre_viterbi_errors
            )
            snap["latest_ai_pre_viterbi_total_bits"] = (
                self._latest_ai_pre_viterbi_total_bits
            )
            snap["latest_ai_viterbi_path_metric"] = (
                self._latest_ai_viterbi_path_metric
            )
            snap["latest_ai_post_viterbi_errors"] = (
                self._latest_ai_post_viterbi_errors
            )
            snap["latest_ai_post_viterbi_total_bits"] = (
                self._latest_ai_post_viterbi_total_bits
            )
            snap["latest_original_cnn_decode_success"] = (
                self._latest_original_cnn_decode_success
            )
            snap["latest_original_cnn_pre_viterbi_errors"] = (
                self._latest_original_cnn_pre_viterbi_errors
            )
            snap["latest_original_cnn_pre_viterbi_total_bits"] = (
                self._latest_original_cnn_pre_viterbi_total_bits
            )
            snap["latest_original_cnn_viterbi_path_metric"] = (
                self._latest_original_cnn_viterbi_path_metric
            )
            snap["latest_original_cnn_post_viterbi_errors"] = (
                self._latest_original_cnn_post_viterbi_errors
            )
            snap["latest_original_cnn_post_viterbi_total_bits"] = (
                self._latest_original_cnn_post_viterbi_total_bits
            )
            snap["average_ai_ber"] = (
                self._ai_total_errors / self._ai_total_bits
                if self._ai_total_bits > 0 else None
            )
            snap["average_original_cnn_ber"] = (
                self._original_cnn_total_errors / self._original_cnn_total_bits
                if self._original_cnn_total_bits > 0 else None
            )
            snap["ai_training_enabled"] = self._ai_training_enabled
            snap["ai_packets_processed"] = self._ai_packets_processed
            snap["ai_last_inference_model_update_index"] = (
                self._ai_last_inference_model_update_index
            )
            snap["ai_last_inference_training_packet_id"] = (
                self._ai_last_inference_training_packet_id
            )
            snap["backend_rejections"] = dict(self._backend_rejections)
            plane_count = len(self._ai_bit_plane_errors)
            plane_order = [f"bit_{plane}" for plane in range(plane_count)]
            if plane_count == 1:
                plane_order[0] = "bit_0"
            elif plane_count > 1:
                plane_order[0] += "_lsb"
                plane_order[-1] += "_msb"
            snap["ai_bit_plane_order"] = plane_order
            snap["ai_bit_plane_errors"] = list(self._ai_bit_plane_errors)
            snap["ai_bit_plane_totals"] = list(self._ai_bit_plane_totals)
            snap["ai_ber_by_bit_plane"] = [
                errors / total if total else 0.0
                for errors, total in zip(
                    self._ai_bit_plane_errors, self._ai_bit_plane_totals,
                )
            ]
            snap["ai_bit_plane_bits_per_symbol"] = self._ai_bit_plane_n_bpsc
        tail_collapse_count = int(
            snap["backend_rejections"].get("capture_tail_power_collapse", 0)
        )
        if tail_collapse_count:
            suppression = dict(snap.get("suppression") or {})
            reasons = dict(suppression.get("suppression_reasons") or {})
            reasons["capture_tail_power_collapse"] = tail_collapse_count
            suppression["suppression_reasons"] = reasons
            suppression["total_suppressed"] = (
                int(suppression.get("total_suppressed", 0)) + tail_collapse_count
            )
            snap["suppression"] = suppression
        if self._ai_bridge is not None:
            snap["timing_last_inference_ms"] = self._ai_bridge.last_inference_ms
            snap["timing_avg_inference_ms"] = self._ai_bridge.avg_inference_ms
            snap["timing_last_training_ms"] = self._ai_bridge.last_training_ms
            snap["timing_avg_training_ms"] = self._ai_bridge.avg_training_ms
            snap["timing_last_inference_per_frame_ms"] = self._ai_bridge.last_inference_per_frame_ms
            snap["timing_avg_inference_per_frame_ms"] = self._ai_bridge.avg_inference_per_frame_ms
            snap["timing_last_training_per_frame_ms"] = self._ai_bridge.last_training_per_frame_ms
            snap["timing_avg_training_per_frame_ms"] = self._ai_bridge.avg_training_per_frame_ms
            # QA: timing percentiles (HG-06, QM-09, QM-10)
            snap["timing_percentiles"] = self._ai_bridge.timing_percentiles()
            snap["timing_training_stages"] = (
                self._ai_bridge.training_stage_timing
            )
            snap["cnn_comparison_mode"] = self._ai_bridge.cnn_comparison_mode
            snap["cnn_comparison_label"] = self._ai_bridge.cnn_comparison_label
            optimizer_timing = self._ai_bridge.optimizer_timing
            snap["ls_avg_estimation_per_symbol_ms"]=optimizer_timing.get("ls_avg_estimation")
            snap["ls_avg_inference_per_symbol_ms"]=optimizer_timing.get("ls_avg_inference")
            snap["ls_timing_scope"]=("Packet LTF channel estimate amortized per DATA symbol; "
                "equalization includes Y/H, CPE, normalization and slicing; excludes FEC, SNR and header decoding")
            snap["pilot_bong_last_learning_per_symbol_ms"] = (
                optimizer_timing["bong_last_learning"]
            )
            snap["pilot_bong_avg_learning_per_symbol_ms"] = (
                optimizer_timing["bong_avg_learning"]
            )
            snap["pilot_bong_last_inference_per_symbol_ms"] = (
                optimizer_timing["bong_last_inference"]
            )
            snap["pilot_bong_avg_inference_per_symbol_ms"] = (
                optimizer_timing["bong_avg_inference"]
            )
            snap["cnn_comparison_last_learning_per_symbol_ms"] = (
                optimizer_timing["cnn_last_learning"]
            )
            snap["cnn_comparison_avg_learning_per_symbol_ms"] = (
                optimizer_timing["cnn_avg_learning"]
            )
            snap["cnn_comparison_last_inference_per_symbol_ms"] = (
                optimizer_timing["cnn_last_inference"]
            )
            snap["cnn_comparison_avg_inference_per_symbol_ms"] = (
                optimizer_timing["cnn_avg_inference"]
            )
            snap["ai_training_updates_published"] = (
                self._ai_bridge.training_updates_published)
            snap["successful_bong_adaptations"] = (
                getattr(
                    self._ai_bridge,
                    "successful_bong_adaptations",
                    self._ai_bridge.training_updates_published,
                )
            )
            snap["equalizer_architecture"] = (
                getattr(self._ai_bridge, "_equalizer_architecture", "legacy")
            )

            snap["pilot_bong_updates"] = self._ai_bridge._pilot_bong.update_count
            snap["pilot_bong_last_update_ms"] = (
                                self._ai_bridge._pilot_bong.last_update_ms
                            )
            snap["ltf_bong_updates"] = self._ai_bridge._ltf_bong.update_count
            snap["ltf_bong_last_update_ms"] = (
                                self._ai_bridge._ltf_bong.last_update_ms
                            )
            snap["ai_training_updates_rejected"] = (
                self._ai_bridge.training_updates_rejected)
            snap["ai_training_gate_evaluations"] = (
                self._ai_bridge.training_gate_evaluations)
            snap["ai_training_suppressed"] = bool(
                self._ai_training_suppressed
            )
            snap["ai_training_last_rejection_reason"] = (
                self._ai_bridge.last_training_rejection_reason)
            snap["ai_training_loss_series"] = (
                self._ai_bridge.training_loss_series)
            snap["ai_adaptation_gate_series"] = (
                self._ai_bridge.adaptation_gate_series)
            snap["ai_adaptation_gate_config"] = (
                self._ai_bridge.adaptation_gate_config)
            snap["ai_adaptation_weight_delta"] = (
                self._ai_bridge.adaptation_weight_delta)
            snap["ai_constellation_heatmap"] = (
                self._ai_bridge.constellation_heatmap)
            snap["ai_qam16_confidence_fallback"] = (
                self._ai_bridge.qam16_fallback_snapshot())
            snap["ai_frame_pipeline"] = (
                self._ai_bridge.frame_pipeline_snapshot)
        else:
            snap["timing_last_inference_ms"] = None
            snap["timing_avg_inference_ms"] = None
            snap["timing_last_training_ms"] = None
            snap["timing_avg_training_ms"] = None
            snap["timing_last_inference_per_frame_ms"] = None
            snap["timing_avg_inference_per_frame_ms"] = None
            snap["timing_last_training_per_frame_ms"] = None
            snap["timing_avg_training_per_frame_ms"] = None
            snap["timing_percentiles"] = None
            snap["timing_training_stages"] = None
            snap["cnn_comparison_mode"] = "frozen_full"
            snap["cnn_comparison_label"] = "CNN-SGD"
            for timing_key in (
                "pilot_bong_last_learning_per_symbol_ms",
                "pilot_bong_avg_learning_per_symbol_ms",
                "pilot_bong_last_inference_per_symbol_ms",
                "pilot_bong_avg_inference_per_symbol_ms",
                "cnn_comparison_last_learning_per_symbol_ms",
                "cnn_comparison_avg_learning_per_symbol_ms",
                "cnn_comparison_last_inference_per_symbol_ms",
                "cnn_comparison_avg_inference_per_symbol_ms",
            ):
                snap[timing_key] = None
            snap["ai_training_updates_published"] = 0
            snap["successful_bong_adaptations"] = 0
            snap["ai_training_updates_rejected"] = 0
            snap["ai_training_gate_evaluations"] = 0
            snap["ai_training_suppressed"] = False
            snap["ai_training_last_rejection_reason"] = None
            snap["ai_training_loss_series"] = []
            snap["ai_adaptation_gate_series"] = []
            snap["ai_adaptation_gate_config"] = {}
            snap["ai_adaptation_weight_delta"] = {}
            snap["ai_constellation_heatmap"] = None
            snap["ai_qam16_confidence_fallback"] = None
            snap["ai_frame_pipeline"] = None
            snap["equalizer_architecture"] = "none"


        snap.update(self._packet_decode_timing_snapshot())

        if self._synthetic_scan_timing_frozen_avg_infer_pf is not None:
            snap["timing_avg_inference_per_frame_ms"] = (
                self._synthetic_scan_timing_frozen_avg_infer_pf
            )
        if self._synthetic_scan_timing_frozen_avg_train_pf is not None:
            snap["timing_avg_training_per_frame_ms"] = (
                self._synthetic_scan_timing_frozen_avg_train_pf
            )

        # ----------------------------------------------------------------
        # QA instrumentation fields
        # All field names are stable â€” GUI and QA scripts depend on them.
        # ----------------------------------------------------------------

        # Queue depth (HG-08): instantaneous AI queue size
        snap["ai_queue_depth"] = self._ai_queue.qsize()
        snap["ai_packets_dropped"] = int(self._ai_packets_dropped)
        snap["ls_fec_parallel_count"] = self._ls_fec_parallel_count
        snap["ls_fec_local_fallback_count"] = self._ls_fec_local_fallback_count
        snap["ls_fec_worker_requested_cpu"] = (
            (cpu_plan()["ls"]
             if self._parallel_pilot_receiver is not None else 2)
            if self._ls_fec_pool is not None else None
        )
        snap["parallel_pilot_packet_count"] = self._parallel_pilot_packet_count
        snap['pilot_worker_placement'] = getattr(self._parallel_pilot_receiver,'worker_placement',None)
        snap["parallel_pilot_enabled"] = (
            self._parallel_pilot_receiver is not None
            or self._parallel_pilot_packet_count > 0
        )
        snap["parallel_pilot_failure"] = self._parallel_pilot_failure
        snap["parallel_pilot_avg_input_copy_ms"] = (
            self._parallel_pilot_input_copy_ms / self._parallel_pilot_packet_count
            if self._parallel_pilot_packet_count else None
        )
        snap["parallel_pilot_avg_join_ms"] = (
            self._parallel_pilot_join_ms / self._parallel_pilot_packet_count
            if self._parallel_pilot_packet_count else None
        )
        snap["parallel_pilot_avg_bong_service_ms"] = (
            self._parallel_pilot_bong_service_ms / self._parallel_pilot_packet_count
            if self._parallel_pilot_packet_count else None
        )
        snap["parallel_pilot_avg_sgd_service_ms"] = (
            self._parallel_pilot_sgd_service_ms / self._parallel_pilot_packet_count
            if self._parallel_pilot_packet_count else None
        )
        snap["ai_training_parallel"] = self._ai_bridge is not None
        snap["ai_inference_worker_cpu"] = (
            cpu_plan()["parent"]
            if self._parallel_pilot_receiver is not None else 0
        )
        snap["ai_training_worker_cpu"] = 2
        snap["ai_inference_worker_priority"] = "above_normal"
        snap["ai_training_worker_priority"] = "above_normal"
        snap["ai_training_queue_depth"] = self._ai_training_queue.qsize()
        snap["ai_training_worker_active_packet_id"] = (
            self._ai_training_active_packet_id)
        snap["ai_training_updates"] = int(self._ai_training_updates)
        snap["ai_training_dropped"] = int(self._ai_training_dropped)
        snap["ai_scan_jobs_discarded"] = int(self._ai_scan_jobs_discarded)
        snap["ai_inference_queue_wait_last_ms"] = (
            self._ai_inference_queue_wait_last_ms)
        snap["ai_inference_queue_wait_avg_ms"] = (
            self._ai_inference_queue_wait_avg_ms)
        snap["ai_inference_queue_wait_max_ms"] = round(
            self._ai_inference_queue_wait_max_ms, 3)
        snap["ai_training_queue_wait_last_ms"] = (
            self._ai_training_queue_wait_last_ms)
        snap["ai_training_queue_wait_avg_ms"] = (
            self._ai_training_queue_wait_avg_ms)
        snap["ai_training_queue_wait_max_ms"] = round(
            self._ai_training_queue_wait_max_ms, 3)
        snap["ai_worker_active_packet_id"] = self._ai_worker_active_packet_id
        snap["ai_worker_active_ms"] = (
            (time.perf_counter() - self._ai_worker_started_perf) * 1000.0
            if self._ai_worker_started_perf is not None else None
        )
        scan_payload = self._ber_scan_results or {}
        if include_packet_evidence:
            snap["ber_snr_scan"] = scan_payload
        else:
            from backend.snapshot_payload import live_scan_payload
            snap["ber_snr_scan"] = live_scan_payload(scan_payload)
        snap["txrx_buffer_health"] = {
            "rx_overruns": int(self._txrx_rx_overruns),
            "tx_underruns": int(self._txrx_tx_underruns),
            "rx_overruns_per_minute": self._buffer_event_rate_per_minute("rx"),
            "tx_underruns_per_minute": self._buffer_event_rate_per_minute("tx"),
            "rx_first_event_time": self._txrx_rx_first_event_time,
            "rx_last_event_time": self._txrx_rx_last_event_time,
            "tx_first_event_time": self._txrx_tx_first_event_time,
            "tx_last_event_time": self._txrx_tx_last_event_time,
            "rx_last_interval_s": self._txrx_rx_last_interval_s,
            "tx_last_interval_s": self._txrx_tx_last_interval_s,
            "rx_longest_clean_interval_s": self._buffer_longest_clean_interval("rx"),
            "tx_longest_clean_interval_s": self._buffer_longest_clean_interval("tx"),
            "last_line": self._txrx_buffer_health_last_line,
        }
        snap["network_adapter_diag"] = (
            self._network_diag_summary
            if self._network_diag_summary
            else (
                self._network_monitor.status()
                if self._network_monitor is not None else {}
            )
        )
        snap["sync_funnel"] = self._read_txrx_sync_funnel()
        snap['receiver_rates'] = dict(snap['sync_funnel'].get('receiver_rates', {}),
            ai_comparison_packets=int(self._ai_packets_processed),
            ai_comparison_paused=bool(self._ai_inference_suppressed))
        if hasattr(self, '_preamble_snr_display'):
            snap['preamble_snr'] = self._preamble_snr_display.snapshot()
            # Primary display and control share the corrected linear-power pool.
            # Retain branch dB means only under explicit diagnostic names.
            snap['branch_mean_current_snr_db'] = snap.get('current_snr_db')
            snap['branch_mean_effective_snr_db'] = snap.get('effective_snr_db')
            corrected = snap['preamble_snr']['smoothed_active_esn0_db']
            snap['current_snr_db'] = corrected
            snap['effective_snr_db'] = corrected

        # Forward progress (HG-11): seconds since last paired BER append.
        # None before the first pair is emitted.
        if self._last_paired_append_time is not None:
            snap["forward_progress_gap_s"] = round(
                _time.time() - self._last_paired_append_time, 3
            )
        else:
            snap["forward_progress_gap_s"] = None

        # AI path availability: ratio of paired (classical+AI) points to
        # packets for which the classical fast path produced a BER.  Both
        # numerator and denominator come from the single ai_raw tap:
        # classical runs synchronously in the ZMQ listener thread, AI runs
        # on the worker thread, and a pair is emitted only when both sides
        # complete for the same packet_id.  When BONG cannot keep up with
        # pps, paired_count stalls while classical_count keeps climbing â€”
        # exactly the throughput gap we want the metric to expose.
        with self._ai_lock:
            denom = self._classical_computed_count
            num = self._paired_count
        if denom > 0:
            snap["ai_path_availability"] = round(num / denom, 4)
        else:
            snap["ai_path_availability"] = None
        snap["classical_computed_count"] = denom
        snap["paired_count"] = num

        # Recent-window BER (QM-04): weighted average over last 50 paired
        # entries, not cumulative since startup.
        with self._ai_lock:
            sorted_pairs = sorted(self._paired_ber_series, key=lambda p: p[3])
            recent_pairs = sorted_pairs[-self._RECENT_WINDOW:]
        if len(recent_pairs) >= 1:
            classical_bers = [p[1] for p in recent_pairs]
            ai_bers = [p[2] for p in recent_pairs]
            snap["recent_classical_ber"] = round(
                sum(classical_bers) / len(classical_bers), 6
            )
            snap["recent_ai_ber"] = round(
                sum(ai_bers) / len(ai_bers), 6
            )
        else:
            snap["recent_classical_ber"] = None
            snap["recent_ai_ber"] = None

        # AI vs classical delta (QM-05): mean delta and win rate.
        # Only computed when paired series has >= 20 entries for
        # statistical relevance.
        if len(recent_pairs) >= 20:
            deltas = [p[2] - p[1] for p in recent_pairs]  # ai - classical
            snap["ai_delta_mean"] = round(
                sum(deltas) / len(deltas), 6
            )
            wins = sum(1 for d in deltas if d < 0)
            snap["ai_win_rate"] = round(wins / len(deltas), 4)
        else:
            snap["ai_delta_mean"] = None
            snap["ai_win_rate"] = None

        # Recent decode rate and BER-decode cross-validation (HG-12).
        # Uses the last-50 decode event window, aligned with the BER window.
        if len(self._recent_decode_events) >= 1:
            resolved_count = sum(1 for _, r in self._recent_decode_events if r)
            snap["recent_decode_rate"] = round(
                resolved_count / len(self._recent_decode_events), 4
            )
        else:
            snap["recent_decode_rate"] = None

        # BER-decode cross-validation: True means BER and decode are
        # consistent.  False means BER looks good but decodes are collapsing
        # (the "everything is fine" lie).
        recent_ber = snap.get("recent_classical_ber")
        recent_dr = snap.get("recent_decode_rate")
        if recent_ber is not None and recent_dr is not None:
            if recent_ber < 0.05:
                # BER looks good â€” decode rate must be >= 50%
                snap["ber_decode_valid"] = recent_dr >= 0.50
            else:
                # BER is bad â€” no cross-validation expectation
                snap["ber_decode_valid"] = True
        else:
            snap["ber_decode_valid"] = None

        snap["diag_foreign_ignored"] = self._diag_foreign_ignored
        snap["diag_same_enc_flushed"] = self._diag_same_enc_flushed
        snap["diag_symbols_skipped"] = self._diag_symbols_skipped
        snap["diag_lock_entered"] = self._diag_lock_entered
        snap["diag_lock_starts_ignored"] = self._diag_lock_starts_ignored
        snap["diag_lock_completed"] = self._diag_lock_completed
        snap["diag_lock_failed"] = self._diag_lock_failed

        # Readiness-based startup gate. A timeout is a degraded fallback,
        # not evidence that RF calibration or paired receiver output succeeded.
        # Recorded mode has no radio warmup â€” always complete.
        is_recorded = (self._cfg is not None
                       and self._cfg.mode == SessionMode.RECORDED)
        if is_recorded:
            snap["warmup_elapsed_s"] = 0.0
            snap["warmup_duration_s"] = 0.0
            snap["warmup_complete"] = True
            snap["warmup_timed_out"] = False
            snap["startup_readiness"] = {
                "mode": "recorded",
                "ready": True,
                "timed_out": False,
            }
        else:
            readiness = self._startup_readiness_snapshot(now=_time.time())
            snap["warmup_elapsed_s"] = round(readiness["elapsed_s"], 1)
            snap["warmup_duration_s"] = readiness["timeout_s"]
            snap["warmup_complete"] = bool(
                readiness["ready"] or readiness["timed_out"]
            )
            snap["warmup_timed_out"] = readiness["timed_out"]
            snap["startup_readiness"] = readiness

        # Synthetic channel overlay state (for GUI)
        if self._ai_bridge is not None:
            snap["channel_overlay_active"] = self._ai_bridge.overlay_active
            snap["channel_overlay_response_db"] = self._ai_bridge.overlay_response_db
            snap["channel_overlay_cfo"] = self._ai_bridge.overlay_cfo
            overlay_parameters = dict(self._ai_bridge.overlay_parameters)
            waveform_status = self._read_waveform_channel_status()
            waveform_response = waveform_status.get("channel_response_db_48")
            if (
                overlay_parameters.get("waveform_emulator_enabled")
                and isinstance(waveform_response, list)
                and len(waveform_response) == 48
                and all(np.isfinite(float(value)) for value in waveform_response)
            ):
                snap["channel_overlay_response_db"] = [
                    float(value) for value in waveform_response
                ]
                overlay_parameters.update({
                    "response_source": "waveform_emulator",
                    "waveform_packet_index": waveform_status.get(
                        "channel_response_packet_index"
                    ),
                    "waveform_config_revision_ns": waveform_status.get(
                        "config_revision_ns"
                    ),
                })
                # The matching revision is an acknowledgement from the
                # waveform process. Prefer its applied values in the GUI over
                # the controller's requested copy so the display describes
                # the channel that actually produced the response bar.
                for status_key, parameter_key in (
                    ("channel_seed", "seed"),
                    ("channel_profile", "profile"),
                    ("target_snr_db", "target_snr_db"),
                    ("noise_snr_db", "noise_snr_db"),
                    ("fading_mode", "fading_mode"),
                    ("coherence_packets", "coherence_packets"),
                    ("channel_evolution_alpha", "channel_evolution_alpha"),
                    ("nonlinear_evm_pct", "nonlinear_evm_pct"),
                    ("nonlinear_ampm_deg", "nonlinear_ampm_deg"),
                    ("nonlinear_memory_depth", "nonlinear_memory_depth"),
                    ("interference_sir_db", "interference_sir_db"),
                    ("interference_tone_offset_subcarriers",
                     "interference_tone_offset_subcarriers"),
                ):
                    if status_key in waveform_status:
                        overlay_parameters[parameter_key] = waveform_status[
                            status_key
                        ]
                latest_evm = waveform_status.get("latest_packet_evm")
                if isinstance(latest_evm, dict):
                    measured_evm = latest_evm.get("ppdu_measured_evm_pct")
                    if measured_evm is not None:
                        overlay_parameters["measured_evm_pct"] = measured_evm
                    overlay_parameters["measured_evm_packet_index"] = (
                        latest_evm.get("packet_index")
                    )
            snap["channel_overlay_parameters"] = overlay_parameters
        else:
            snap["channel_overlay_active"] = False
            snap["channel_overlay_response_db"] = []
            snap["channel_overlay_cfo"] = 0.0
            snap["channel_overlay_parameters"] = {}

        snap['arm_frontend']=getattr(self,'_last_arm_frontend',{})
        snap['header_policy']='ARM_gate_only_independent_host_LS_BONG_SGD'
        return snap

    def _read_waveform_channel_status(self) -> dict:
        """Return acknowledged waveform-channel telemetry for the active config."""
        if self._run_folder is None:
            return {}
        status_path = self._run_folder / "waveform_channel_overlay.status.json"
        try:
            status = json.loads(status_path.read_text(encoding="utf-8"))
            expected = getattr(self, "_last_waveform_config_revision", None)
            if expected is not None and int(status.get(
                "config_revision_ns", -1
            )) != int(expected):
                return {}
            return status if isinstance(status, dict) else {}
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            return {}

    def _refresh_decoded_payload_from_log(self) -> None:
        """Tail txrx.log and cache the most recent printed MAC payload text."""
        if not self._viterbi_enabled:
            self._latest_decoded_payload_text = ""
            self._latest_decoded_packet_id = None
            self._latest_decoded_pre_viterbi_errors = None
            self._latest_decoded_pre_viterbi_total_bits = None
            return
        if self._run_folder is None:
            return

        log_path = self._run_folder / "txrx.log"
        if self._decoded_payload_log_path != log_path:
            self._decoded_payload_log_path = log_path
            self._decoded_payload_log_offset = 0
            self._latest_decoded_payload_text = ""
            self._latest_decoded_packet_id = None
            self._latest_decoded_pre_viterbi_errors = None
            self._latest_decoded_pre_viterbi_total_bits = None

        if not log_path.exists():
            return

        try:
            size = log_path.stat().st_size
            if size < self._decoded_payload_log_offset:
                self._decoded_payload_log_offset = 0

            with log_path.open("r", encoding="utf-8", errors="ignore") as fh:
                fh.seek(self._decoded_payload_log_offset)
                latest_frame_bytes: Optional[int] = None
                for line in fh:
                    text = line.strip()
                    self._record_txrx_buffer_health(text)
                    if "[DECODE]" in text and "pkt=" in text:
                        pkt_part = text.split("pkt=", 1)[1].strip()
                        self._latest_decoded_packet_id = pkt_part.split()[0] or None
                        if "len=" in text:
                            try:
                                len_part = text.split("len=", 1)[1].strip()
                                latest_frame_bytes = int(len_part.split()[0])
                            except (TypeError, ValueError):
                                latest_frame_bytes = None
                    if "[VITERBI-PAYLOAD-ASCII]" in text and "text=" in text:
                        raw_payload = text.split("text=", 1)[1].strip()
                        payload = raw_payload
                        marker = payload.find("pkt_")
                        if marker >= 0:
                            payload = payload[marker:]
                        packet_id = self._latest_decoded_packet_id or ""
                        printable_tail = payload[len(packet_id):] if packet_id and payload.startswith(packet_id) else payload
                        printable_tail = printable_tail.strip(". ").strip()
                        if packet_id and not printable_tail:
                            byte_text = (
                                f"\nDecoded bytes: {latest_frame_bytes}"
                                if latest_frame_bytes is not None
                                else ""
                            )
                            self._latest_decoded_payload_text = (
                                f"{packet_id}\nZero-padded payload (no extra printable text){byte_text}"
                            )
                        else:
                            self._latest_decoded_payload_text = payload or raw_payload
                self._decoded_payload_log_offset = fh.tell()
        except OSError:
            return

    def _record_txrx_buffer_health(self, text: str) -> None:
        """Mirror SDR buffer warnings from txrx.log into the backend log."""
        lower = text.lower()
        if not lower:
            return

        # packet receiver/IIO prints compact O/U markers without a newline or word.
        # Count a leading run exactly; the previous word-only parser silently
        # missed these events and reported a healthy stream during overruns.
        rx_markers = len(text) - len(text.lstrip("O"))
        tx_markers = len(text) - len(text.lstrip("U"))
        rx_events = rx_markers or int(
            any(token in lower for token in ("overflow", "overrun")))
        tx_events = tx_markers or int(
            any(token in lower for token in ("underflow", "underrun")))
        if not rx_events and not tx_events:
            return

        self._txrx_buffer_health_last_line = text
        now = time.perf_counter()
        wall_time = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        if rx_events:
            self._record_buffer_event_timing("rx", now, wall_time)
        if tx_events:
            self._record_buffer_event_timing("tx", now, wall_time)
        self._txrx_rx_overruns += rx_events
        self._txrx_tx_underruns += tx_events
        log.warning(
            "TXRX buffer health event: rx_overruns=%d tx_underruns=%d "
            "rx_gap_s=%s rx_rate_per_min=%.2f tx_gap_s=%s tx_rate_per_min=%.2f | %s",
            self._txrx_rx_overruns,
            self._txrx_tx_underruns,
            self._format_buffer_interval(self._txrx_rx_last_interval_s),
            self._buffer_event_rate_per_minute("rx", now),
            self._format_buffer_interval(self._txrx_tx_last_interval_s),
            self._buffer_event_rate_per_minute("tx", now),
            text,
        )

    def _record_buffer_event_timing(
        self, kind: str, now: float, wall_time: str,
    ) -> None:
        first_attr = f"_txrx_{kind}_first_event_perf"
        last_attr = f"_txrx_{kind}_last_event_perf"
        interval_attr = f"_txrx_{kind}_last_interval_s"
        longest_attr = f"_txrx_{kind}_longest_clean_interval_s"
        first = getattr(self, first_attr)
        last = getattr(self, last_attr)
        if first is None:
            setattr(self, first_attr, now)
            setattr(self, f"_txrx_{kind}_first_event_time", wall_time)
        if last is not None:
            interval = now - last
            setattr(self, interval_attr, round(interval, 3))
            setattr(self, longest_attr, max(getattr(self, longest_attr), interval))
        setattr(self, last_attr, now)
        setattr(self, f"_txrx_{kind}_last_event_time", wall_time)

    def _buffer_event_rate_per_minute(
        self, kind: str, now: Optional[float] = None,
    ) -> float:
        count = self._txrx_rx_overruns if kind == "rx" else self._txrx_tx_underruns
        started = self._txrx_buffer_monitor_started_perf
        if not count or started is None:
            return 0.0
        elapsed = (now if now is not None else time.perf_counter()) - started
        if elapsed <= 0.0:
            return 0.0
        return round(count * 60.0 / elapsed, 2)

    def _buffer_longest_clean_interval(self, kind: str) -> float:
        longest = getattr(self, f"_txrx_{kind}_longest_clean_interval_s")
        last = getattr(self, f"_txrx_{kind}_last_event_perf")
        if last is not None:
            longest = max(longest, time.perf_counter() - last)
        elif self._txrx_buffer_monitor_started_perf is not None:
            longest = time.perf_counter() - self._txrx_buffer_monitor_started_perf
        return round(longest, 3)

    @staticmethod
    def _format_buffer_interval(value: Optional[float]) -> str:
        return "n/a" if value is None else f"{value:.3f}"

    def _read_txrx_sync_funnel(self) -> Dict[str, Any]:
        """Read the radio-process funnel counters persisted in txrx_diag.json."""
        if self._run_folder is None:
            return {}
        path = self._run_folder / "txrx_diag.json"
        try:
            diag = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return {}

        return {
            "short_passed": int(diag.get("short_candidates", 0)),
            "receiver_rates": {
                "rf_received_packets": (diag.get('python_rx_counts') or {}).get('received'),
                "rf_average_pps": diag.get('python_rx_receive_rate_pps',
                    diag.get('python_rx_processing_rate_pps') if
                    (diag.get('python_rx_counts') or {}).get('received') ==
                    (diag.get('python_rx_counts') or {}).get('processed') else None),
                "rf_timestamp_s": diag.get('_timestamp'),
                "rf_rate_scope": 'Host IQ reception since receiver startup; all tuning packets included',
            },
            "long_detected": int(diag.get("wifi_starts", 0)),
            "frame_gate_passed": int(diag.get("gate_passed", 0)),
            "frame_gate_gated": int(diag.get("gate_gated", 0)),
            "signal_headers": int(diag.get("signal_headers", 0)),
            "session_frames_started": int(diag.get("session_frames_started", 0)),
            "frame_size_ignored": int(diag.get("frame_size_ignored", 0)),
            "bundles_complete": int(diag.get("bundles_complete", 0)),
            "decoded": int(diag.get("decode_export_count", 0) or 0),
            "ai_captures_seen": int(diag.get("ai_captures_seen", 0)),
            "ai_packets_emitted": int(diag.get("ai_packets_emitted", 0)),
            "ai_timing_matched": int(diag.get("ai_timing_matched", 0)),
            "ai_unmatched_confirms": int(diag.get("ai_unmatched_confirms", 0)),
            "ai_dropped_unconfirmed": int(diag.get("ai_dropped_unconfirmed", 0)),
            "ai_dropped_incomplete": int(diag.get("ai_dropped_incomplete", 0)),
            "short_padding_samples_dropped": int(
                diag.get("short_padding_samples_dropped", 0)),
        }

    def _append_statistics_to_txrx_log(self, ai_result: AiResult) -> None:
        """Buffer backend timing statistics for a clean txrx.log append."""
        if self._run_folder is None or self._ai_bridge is None:
            return
        n_data = int(ai_result.n_data_symbols or 0)
        latest_training_ms = self._ai_bridge.last_training_ms or 0.0
        ltf_update_train_ms = float(latest_training_ms)
        amortized_per_active_ltf_carrier_ms = ltf_update_train_ms / 52.0
        per_data_frame_infer_ms = (
            float(ai_result.inference_ms) / float(n_data)
            if n_data > 0 else float(ai_result.inference_ms)
        )
        avg_training_ms = (
            self._ai_bridge.avg_training_ms
            if self._ai_bridge.avg_training_ms is not None else latest_training_ms
        )
        avg_inference_ms = (
            self._ai_bridge.avg_inference_ms
            if self._ai_bridge.avg_inference_ms is not None else float(ai_result.inference_ms)
        )
        avg_ltf_update_train_ms = (
            self._ai_bridge.avg_training_per_frame_ms
            if self._ai_bridge.avg_training_per_frame_ms is not None
            else ltf_update_train_ms
        )
        avg_per_data_frame_infer_ms = (
            self._ai_bridge.avg_inference_per_frame_ms
            if self._ai_bridge.avg_inference_per_frame_ms is not None
            else per_data_frame_infer_ms
        )
        pkt = self._ai_bridge.packets_processed
        line = (
            "STATISTICS: "
            f"pkt={pkt} "
            f"ltf_update_train_ms={ltf_update_train_ms:.3f} "
            f"amortized_per_active_ltf_carrier_ms={amortized_per_active_ltf_carrier_ms:.3f} "
            f"per_data_frame_infer_ms={per_data_frame_infer_ms:.3f} "
            f"avg_training_ms={avg_training_ms:.3f} "
            f"avg_inference_ms={avg_inference_ms:.3f} "
            f"avg_ltf_update_train_ms={avg_ltf_update_train_ms:.3f} "
            f"avg_per_data_frame_infer_ms={avg_per_data_frame_infer_ms:.3f}"
        )
        self._pending_txrx_statistics_lines.append(line)

    def _packet_timing_record(self, packet_id: int) -> Dict[str, Any]:
        """Return the mutable timing record for one packet id."""
        record = self._packet_timing_by_id.get(packet_id)
        if record is None:
            record = {"packet_id": int(packet_id)}
            self._packet_timing_by_id[int(packet_id)] = record
        return record

    def _update_packet_timing(self, packet_id: Optional[int], **fields: Any) -> None:
        """Merge per-packet timing fields into the controller cache."""
        if packet_id is None:
            return
        try:
            pid = int(packet_id)
        except (TypeError, ValueError):
            return
        record = self._packet_timing_record(pid)
        for key, value in fields.items():
            if value is None:
                continue
            if key == "backend_update_timestamp_s":
                prev = record.get(key)
                record[key] = max(float(prev), float(value)) if prev is not None else float(value)
            elif key == "backend_update_perf_s":
                prev = record.get(key)
                record[key] = max(float(prev), float(value)) if prev is not None else float(value)
            elif key in {"ltf_timestamp_s", "ltf_perf_s", "mac_decode_timestamp_s", "mac_decode_perf_s"}:
                if record.get(key) is None:
                    record[key] = value
            else:
                record[key] = value

    @staticmethod
    def _relative_ms(base_s: Optional[float], stage_s: Optional[float]) -> Optional[float]:
        if base_s is None or stage_s is None:
            return None
        return max(0.0, (float(stage_s) - float(base_s)) * 1000.0)

    @staticmethod
    def _fmt_timing_ms(value: Optional[float]) -> str:
        return f"{value:.3f}ms" if value is not None else "--"

    def _buffer_packet_timings_for_txrx_log(self) -> None:
        """Render one PKT-TIMING line per observed packet for txrx.log."""
        self._pending_txrx_packet_timing_lines.clear()
        stage_samples: Dict[str, list[float]] = {
            key: [] for key in (
                "stf_ltf", "fft", "ltf_equalizer", "frame_collect",
                "mac_decode", "backend", "end_to_end",
            )
        }
        for packet_id in sorted(self._packet_timing_by_id):
            record = self._packet_timing_by_id[packet_id]
            stf_perf = record.get("stf_perf_s", record.get("stf_timestamp_s"))
            sync_long_perf = record.get(
                "sync_long_perf_s", record.get("sync_long_timestamp_s"))
            fft_perf = record.get(
                "fft_perf_s", record.get("frame_gate_perf_s"))
            ltf_perf = record.get("ltf_perf_s", record.get("ltf_timestamp_s"))
            frame_emit_perf = record.get(
                "frame_emit_perf_s", record.get("frame_emit_timestamp_s"))
            mac_input_perf = record.get(
                "mac_input_perf_s", record.get("mac_input_timestamp_s"))
            mac_perf = record.get(
                "mac_decode_perf_s", record.get("mac_decode_timestamp_s"))
            stf_timestamp = record.get("stf_timestamp_s")
            mac_timestamp = record.get("mac_decode_timestamp_s")
            backend_timestamp = record.get("backend_update_timestamp_s")

            durations = {
                "stf_ltf": self._relative_ms(stf_perf, sync_long_perf),
                "fft": self._relative_ms(sync_long_perf, fft_perf),
                "ltf_equalizer": self._relative_ms(fft_perf, ltf_perf),
                "frame_collect": self._relative_ms(
                    ltf_perf,
                    mac_input_perf if mac_input_perf is not None else frame_emit_perf,
                ),
                "mac_decode": self._relative_ms(
                    mac_input_perf if mac_input_perf is not None else ltf_perf,
                    mac_perf,
                ),
                # perf_counter epochs differ between RX and backend processes.
                "backend": self._relative_ms(mac_timestamp, backend_timestamp),
                "end_to_end": self._relative_ms(stf_timestamp, backend_timestamp),
            }
            for stage, value in durations.items():
                if value is not None:
                    stage_samples[stage].append(value)
            line = (
                "PKT-TIMING: "
                f"pid={packet_id} "
                f"seq={record.get('rx_frame_seq', '--')} "
                f"STF->LTF={self._fmt_timing_ms(durations['stf_ltf'])} "
                f"FFT={self._fmt_timing_ms(durations['fft'])} "
                f"LTF/EQ={self._fmt_timing_ms(durations['ltf_equalizer'])} "
                f"FRAME={self._fmt_timing_ms(durations['frame_collect'])} "
                f"MAC={self._fmt_timing_ms(durations['mac_decode'])} "
                f"AI={self._fmt_timing_ms(record.get('ai_inference_ms'))} "
                f"LSMSE={self._fmt_timing_ms(record.get('lsmse_ms'))} "
                f"BACKEND={self._fmt_timing_ms(durations['backend'])} "
                f"END-TO-END={self._fmt_timing_ms(durations['end_to_end'])}"
            )
            self._pending_txrx_packet_timing_lines.append(line)

        if self._pending_txrx_packet_timing_lines:
            def average(stage: str) -> Optional[float]:
                values = stage_samples[stage]
                return sum(values) / len(values) if values else None

            summary = (
                "STAGE-TIMING-AVG: "
                f"packets={len(self._pending_txrx_packet_timing_lines)} "
                f"STF->LTF={self._fmt_timing_ms(average('stf_ltf'))} "
                f"FFT={self._fmt_timing_ms(average('fft'))} "
                f"LTF/EQ={self._fmt_timing_ms(average('ltf_equalizer'))} "
                f"FRAME={self._fmt_timing_ms(average('frame_collect'))} "
                f"MAC={self._fmt_timing_ms(average('mac_decode'))} "
                f"BACKEND={self._fmt_timing_ms(average('backend'))} "
                f"END-TO-END={self._fmt_timing_ms(average('end_to_end'))}"
            )
            self._pending_txrx_packet_timing_lines.insert(0, summary)

    def _flush_statistics_to_txrx_log(self) -> None:
        """Append buffered STATISTICS lines after txrx has stopped writing."""
        if (
            self._run_folder is None
            or (
                not self._pending_txrx_statistics_lines
                and not self._pending_txrx_packet_timing_lines
            )
        ):
            return
        log_path = self._run_folder / "txrx.log"
        try:
            with log_path.open("a", encoding="utf-8", errors="ignore") as fh:
                for line in self._pending_txrx_statistics_lines:
                    fh.write(line + "\n")
                for line in self._pending_txrx_packet_timing_lines:
                    fh.write(line + "\n")
        except OSError as exc:
            log.debug("Failed to append STATISTICS to txrx.log: %s", exc)
        finally:
            self._pending_txrx_statistics_lines.clear()
            self._pending_txrx_packet_timing_lines.clear()

    def write_metrics_snapshot(self, *, include_packet_evidence: bool | None = None) -> Dict[str, Any] | None:
        """Collect once, publish metrics_snapshot.json, and return that snapshot.

        Uses os.replace() which atomically overwrites the target on Windows
        without needing to delete it first.  Retries on PermissionError to
        handle the race where the GUI poller has the file open for reading.
        """
        if self._run_folder is None:
            return
        import os
        import tempfile
        import time as _time

        self._check_constellation_trigger()
        self._check_training_toggle()
        self._check_channel_overlay()
        self._poll_commands()

        # metrics_snapshot() intentionally samples several live subsystems.
        # Detach every nested container before json.dumps traverses it; scan
        # and AI workers may still be publishing telemetry at this point.
        snapshot_started = time.perf_counter()
        if include_packet_evidence is None:
            include_packet_evidence = self.state not in (
                SessionState.STARTING, SessionState.RUNNING,
            )
        snap = _detach_json_value(self.metrics_snapshot(
            include_packet_evidence=include_packet_evidence,
        ))
        self._record_ingest_timings({"snapshot_capture_detach": (time.perf_counter() - snapshot_started) * 1000})
        snap_path = self._run_folder / "metrics_snapshot.json"
        writer = getattr(self, "_artifact_writer", None)
        if writer is not None:
            writer.snapshot(snap)
            return snap
        content = json.dumps(snap, indent=2)

        fd, tmp_path = tempfile.mkstemp(
            dir=str(self._run_folder), suffix=".tmp", prefix="metrics_"
        )
        try:
            os.write(fd, content.encode("utf-8"))
            os.close(fd)
            # os.replace() is atomic and overwrites the target on Windows.
            # Retry up to 3 times if the GUI poller has the file open.
            for attempt in range(4):
                try:
                    os.replace(tmp_path, str(snap_path))
                    return snap
                except PermissionError:
                    if attempt < 3:
                        _time.sleep(0.05)
                    else:
                        raise
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

    def _check_constellation_trigger(self) -> None:
        """Check for constellation capture trigger file and generate data.

        Trigger file content:
          "capture"          â€” latest packet (button capture)
          "capture:PACKET_ID" â€” specific packet from ring buffer (chart click)
        """
        if self._run_folder is None or self._ai_bridge is None:
            return

        def publish_capture(path: Path, **values: Any) -> None:
            """Atomically expose a complete capture to the one-second GUI poll."""
            temp_path = path.with_suffix(".tmp.npz")
            np.savez(str(temp_path), **values)
            os.replace(str(temp_path), str(path))

        trigger = self._run_folder / "constellation_trigger"
        if not trigger.exists():
            return
        try:
            content = trigger.read_text(encoding="utf-8").strip()
            trigger.unlink()
        except OSError:
            return

        # Parse optional packet_id and display_index from trigger content.
        # Format: "capture" | "capture:PID:DISPLAY_IDX"
        target_pid: Optional[int] = None
        display_idx: int = -1  # -1 = latest (button capture)
        parts = content.split(":")
        if len(parts) >= 2:
            try:
                target_pid = int(parts[1])
            except (ValueError, IndexError):
                pass
        if len(parts) >= 3:
            try:
                display_idx = int(parts[2])
            except (ValueError, IndexError):
                pass

        # Columns of the 4Ã—N grid; also the count of highest-BER frames to pick.
        N_COLS = 5

        # Resolve which packet we're capturing, then pick top-BER frame indices
        # BEFORE asking ai_bridge to build the per-frame arrays.
        if target_pid is not None:
            selected_pid = target_pid
        else:
            buf = self._ai_bridge._constellation_buffer
            selected_pid = next(reversed(buf)) if buf else -1

        with self._ai_lock:
            ai_fb_full = list(self._ai_frame_bers.get(selected_pid, []))
            cl_fb_full = list(self._classical_frame_bers.get(selected_pid, []))

        if ai_fb_full or cl_fb_full:
            top_indices = self._top_k_frame_indices(ai_fb_full, cl_fb_full, N_COLS)
        else:
            top_indices = None  # fall back to first-N behavior in ai_bridge

        if target_pid is not None:
            data = self._ai_bridge.get_constellation_data_for_packet(
                target_pid, n_frames=N_COLS, frame_indices=top_indices,
            )
            if data is None:
                log.warning("Constellation capture: packet_id=%d not in buffer",
                            target_pid)
                out_path = self._run_folder / "constellation_capture.npz"
                publish_capture(
                    out_path,
                    error=True,
                    error_msg=f"Packet {target_pid} is no longer in the "
                              f"constellation buffer (evicted).",
                )
                return
        else:
            data = self._ai_bridge.get_constellation_data(n_frames=N_COLS)

        if data is None:
            log.warning("Constellation capture: no AI data available yet")
            out_path = self._run_folder / "constellation_capture.npz"
            publish_capture(
                out_path,
                error=True,
                error_msg="No AI constellation data available yet.\n"
                          "Wait for at least one packet to be processed.",
            )
            return

        # Resolve packet_id from data if we used fallback/latest
        resolved_pid = data.get("packet_id", -1)

        # Latest-button path: we only had selected_pid guessed above; if the
        # latest buffered pid differs, re-query frame BERs for the true pid.
        if target_pid is None and resolved_pid != selected_pid:
            with self._ai_lock:
                ai_fb_full = list(self._ai_frame_bers.get(resolved_pid, []))
                cl_fb_full = list(self._classical_frame_bers.get(resolved_pid, []))

        frame_indices = data.get("frame_indices", list(range(int(data["n_frames"]))))

        # Save as .npz for the GUI to plot.  The frame-BER arrays carry the
        # FULL per-frame list; `frame_indices` says which columns to show.
        out_path = self._run_folder / "constellation_capture.npz"
        publish_capture(
            out_path,
            n_bpsc=data["n_bpsc"],
            n_frames=data["n_frames"],
            equalizer_architecture=data.get("equalizer_architecture", "legacy"),
            ltf_input=np.array(data["ltf_input"]),
            ltf_avg=np.array(data["ltf_avg"]),
            ltf_ref=np.array(data["ltf_ref"]),
            ltf_training_target=np.array(data["ltf_training_target"]),
            ltf_expanded=np.array(data["ltf_expanded"]),
            ltf_expanded_ideal=np.array(data["ltf_expanded_ideal"]),
            raw=np.array(data["raw"]),
            preeq=np.array(data["preeq"]),
            ai_eq=np.array(data["ai_eq"]),
            ls_eq=np.array(data["ls_eq"]),
            ai_frame_ber=np.array(ai_fb_full, dtype=np.float64),
            cl_frame_ber=np.array(cl_fb_full, dtype=np.float64),
            frame_indices=np.array(frame_indices, dtype=np.int64),
            packet_id=resolved_pid,
            display_index=display_idx,
        )
        pid_info = f" pid={resolved_pid}" if resolved_pid >= 0 else " (latest)"
        log.info("Constellation capture saved: %s (%d frames, n_bpsc=%d%s)",
                 out_path, data["n_frames"], data["n_bpsc"], pid_info)

    def _save_constellation_buffer(self) -> None:
        """Persist the AI constellation ring buffer to disk for post-stop viewing."""
        if self._run_folder is None or self._ai_bridge is None:
            return
        buf = self._ai_bridge._constellation_buffer
        if not buf:
            return
        try:
            # Save each packet's constellation data keyed by packet_id.
            # Format: arrays named "pid_{id}_{view}" plus a metadata array.
            save_dict = {}
            pids = []
            N_COLS = 5
            for pid, entry in buf.items():
                with self._ai_lock:
                    ai_fb = list(self._ai_frame_bers.get(pid, []))
                    cl_fb = list(self._classical_frame_bers.get(pid, []))
                top_indices = (
                    self._top_k_frame_indices(ai_fb, cl_fb, N_COLS)
                    if (ai_fb or cl_fb) else None
                )
                data = self._ai_bridge._build_constellation_dict(
                    entry["raw_symbols"], entry["corrected_symbols"],
                    entry["ai_eq"], entry["n_bpsc"],
                    n_frames=N_COLS, frame_indices=top_indices,
                )
                if data is None:
                    continue
                pids.append(pid)
                prefix = f"pid_{pid}"
                frame_indices = data.get(
                    "frame_indices", list(range(int(data["n_frames"])))
                )
                save_dict[f"{prefix}_n_bpsc"] = data["n_bpsc"]
                save_dict[f"{prefix}_n_frames"] = data["n_frames"]
                save_dict[f"{prefix}_ltf_input"] = np.array(data["ltf_input"])
                save_dict[f"{prefix}_ltf_avg"] = np.array(data["ltf_avg"])
                save_dict[f"{prefix}_ltf_ref"] = np.array(data["ltf_ref"])
                save_dict[f"{prefix}_ltf_training_target"] = np.array(
                    data["ltf_training_target"]
                )
                save_dict[f"{prefix}_ltf_expanded"] = np.array(
                    data["ltf_expanded"]
                )
                save_dict[f"{prefix}_ltf_expanded_ideal"] = np.array(
                    data["ltf_expanded_ideal"]
                )
                save_dict[f"{prefix}_raw"] = np.array(data["raw"])
                save_dict[f"{prefix}_preeq"] = np.array(data["preeq"])
                save_dict[f"{prefix}_ai_eq"] = np.array(data["ai_eq"])
                save_dict[f"{prefix}_ls_eq"] = np.array(data["ls_eq"])
                save_dict[f"{prefix}_ai_frame_ber"] = np.array(ai_fb, dtype=np.float64)
                save_dict[f"{prefix}_cl_frame_ber"] = np.array(cl_fb, dtype=np.float64)
                save_dict[f"{prefix}_frame_indices"] = np.array(frame_indices, dtype=np.int64)
            save_dict["packet_ids"] = np.array(pids, dtype=np.int64)
            out = self._run_folder / "constellation_buffer.npz"
            np.savez(str(out), **save_dict)
            log.info("Constellation buffer saved: %s (%d packets)", out, len(pids))
        except Exception:
            log.exception("Failed to save constellation buffer")

    # ------------------------------------------------------------------
    # Session lifecycle
    # ------------------------------------------------------------------

    def start_session(self, cfg: SessionConfig, dry_run: bool = False) -> None:
        """
        Transition IDLE â†’ STARTING â†’ RUNNING.

        Live mode: builds TxPlan, writes tx_payload.json, derives TruthLedger,
        launches TX and RX subprocesses, writes run_config.json.

        Recorded mode: loads a prior run folder (RunConfig, TruthLedger,
        PacketBundles), creates a new replay run folder with source tracing
        fields, and replays bundles through _ingest_bundle().
        """
        if not getattr(cfg,'viterbi_enabled',True):
            raise ValueError('Soft-comparison measurements require Viterbi decoding enabled')
        if data_decoder_mode()!='soft':raise ValueError('Soft DATA decoding is required')
        self._session.transition(SessionState.STARTING)
        self._cfg = cfg
        self._reset_ber_accumulators("session start")
        with self._ai_lock:
            self._latest_comparison_packet_id = None
            self._latest_classical_decoded_payload_text = ""
            self._latest_classical_decode_success = None
            self._latest_classical_pre_viterbi_errors = None
            self._latest_classical_pre_viterbi_total_bits = None
            self._latest_classical_viterbi_path_metric = None
            self._latest_classical_post_viterbi_errors = None
            self._latest_classical_post_viterbi_total_bits = None
            self._latest_ai_decoded_payload_text = ""
            self._latest_ai_decode_success = None
            self._latest_ai_pre_viterbi_errors = None
            self._latest_ai_pre_viterbi_total_bits = None
            self._latest_ai_viterbi_path_metric = None
            self._latest_ai_post_viterbi_errors = None
            self._latest_ai_post_viterbi_total_bits = None
            self._latest_original_cnn_decode_success = None
            self._latest_original_cnn_pre_viterbi_errors = None
            self._latest_original_cnn_pre_viterbi_total_bits = None
            self._latest_original_cnn_viterbi_path_metric = None
            self._latest_original_cnn_post_viterbi_errors = None
            self._latest_original_cnn_post_viterbi_total_bits = None
        self._latest_decoded_payload_text = ""
        self._latest_decoded_packet_id = None
        self._latest_decoded_pre_viterbi_errors = None
        self._latest_decoded_pre_viterbi_total_bits = None
        self._live_tx_atten_db = abs(float(cfg.tx_gain_db))
        self._live_rx_gain_db = float(cfg.rx_gain_db)
        self._viterbi_enabled = bool(getattr(cfg, "viterbi_enabled", True))
        self._reset_synthetic_scan_timing_state()
        self._pending_txrx_statistics_lines.clear()
        self._pending_txrx_packet_timing_lines.clear()
        self._packet_timing_by_id.clear()
        with self._packet_decode_timing_lock:
            self._packet_service_samples_ms.clear()
            self._packet_latency_samples_ms.clear()
            for samples in self._packet_branch_samples_ms.values():
                samples.clear()
            self._packet_last_airtime_us = None
        self._recent_bundles_by_seq.clear()
        self._recent_bundle_seq_order.clear()
        self._recent_packet_id_by_seq.clear()
        self._txrx_rx_overruns = 0
        self._txrx_tx_underruns = 0
        self._txrx_buffer_health_last_line = ""
        self._network_monitor = None
        self._network_diag_summary = {}
        self._ai_training_updates = 0
        self._ai_training_dropped = 0
        self._ai_scan_jobs_discarded = 0
        self._ai_packets_dropped = 0
        self._ls_fec_parallel_count = 0
        self._ls_fec_local_fallback_count = 0
        self._parallel_pilot_packet_count = 0
        self._parallel_pilot_input_copy_ms = 0.0
        self._parallel_pilot_join_ms = 0.0
        self._parallel_pilot_bong_service_ms = 0.0
        self._parallel_pilot_sgd_service_ms = 0.0
        self._parallel_pilot_failure = None
        self._ai_last_inference_model_update_index = 0
        self._ai_last_inference_training_packet_id = None
        self._ai_inference_queue_wait_last_ms = None
        self._ai_inference_queue_wait_avg_ms = None
        self._ai_inference_queue_wait_max_ms = 0.0
        self._ai_training_queue_wait_last_ms = None
        self._ai_training_queue_wait_avg_ms = None
        self._ai_training_queue_wait_max_ms = 0.0
        self._txrx_buffer_monitor_started_perf = None
        for kind in ("rx", "tx"):
            setattr(self, f"_txrx_{kind}_first_event_perf", None)
            setattr(self, f"_txrx_{kind}_last_event_perf", None)
            setattr(self, f"_txrx_{kind}_first_event_time", None)
            setattr(self, f"_txrx_{kind}_last_event_time", None)
            setattr(self, f"_txrx_{kind}_last_interval_s", None)
            setattr(self, f"_txrx_{kind}_longest_clean_interval_s", 0.0)
        log.info("Session starting (mode=%s)", cfg.mode.value)

        if cfg.mode == SessionMode.RECORDED:
            self._start_recorded(cfg)
        else:
            self._start_live(cfg, dry_run)

        self._session.transition(SessionState.RUNNING)
        log.info("Session running")

    def _start_live(self, cfg: SessionConfig, dry_run: bool) -> None:
        """Live-mode start: build plan, derive truth, launch TX/RX."""
        transport_override = os.environ.get("PLUTO_RX_TRANSPORT")
        if transport_override:
            transport_override = transport_override.strip().lower()
            if cfg.rx_transport != transport_override:
                log.info(
                    "RX transport overridden by PLUTO_RX_TRANSPORT: %s -> %s",
                    cfg.rx_transport,
                    transport_override,
                )
                cfg.rx_transport = transport_override
        # Reset warmup calibration state for the new session
        self._radio_start_time = None
        self._cal_ltf_sum = None
        self._cal_ltf_count = 0
        self._cal_done = False
        self._calibration_cutoff_packet_id = None
        self._calibration_paired_ber_baseline = 0
        # AI training / Viterbi toggles from session config
        self._ai_training_enabled = getattr(cfg, 'ai_training_enabled', True)

        # Run folder
        self._session_id = rf.generate_session_id()
        self._run_folder = rf.create_run_folder(self._session_id)
        initial_neighbors = os.environ.get('WIFI_HOST_IQ_INITIAL_NEIGHBORS')
        if initial_neighbors:
            # Persist the complete preset before any RX process/RF startup.
            from python_rx.control_files import atomic_json
            atomic_json(self._run_folder / 'neighbor_aps.json', json.loads(initial_neighbors))
        self._ingest_timings = {}
        if os.environ.get("WIFI_ASYNC_ARTIFACTS", "1") != "0":
            from backend.artifact_writer import ArtifactWriter
            self._artifact_writer = ArtifactWriter(self._run_folder)
        self._artifact_writer_status = {}
        self._log_handler = rf.setup_session_log(self._run_folder)

        log.info("Session ID : %s", self._session_id)
        log.info("Run folder : %s", self._run_folder)

        # Build TxPlan
        self._tx_plan = build_tx_plan(cfg)

        # Write tx_payload.json â€” the single payload source artifact
        self._tx_payload_path, self._tx_payload_sha256 = \
            write_tx_payload_artifact(self._tx_plan, self._run_folder)

        # Derive TruthLedger from the same artifact file
        self._truth_ledger = derive_truth_ledger(
            self._tx_payload_path, self._session_id,
        )
        write_truth_ledger(self._truth_ledger, self._run_folder)

        # Stage 5: initialize MetricsEngine with codebook from artifact
        self._init_metrics_engine()

        # Write run_config.json with proof-of-source hash
        rf.write_run_config_start(
            self._run_folder, self._session_id, cfg, self._tx_payload_sha256,
        )

        # Emit run folder path early so the GUI can start the progress bar
        # BEFORE the TX-ready wait (which can take 15-30s).
        # This line is parsed by _PipeDrainThread in backend_launcher.py.
        print(f"RUN_FOLDER:{self._run_folder.resolve()}", flush=True)

        # Launch TX and RX
        if not dry_run:
            self._launch_tx_rx(cfg)
        else:
            log.info("Dry-run mode: TX/RX launch skipped")

    def _start_recorded(self, cfg: SessionConfig) -> None:
        """Recorded-mode start: load source run, create replay folder, replay ai_raw.

        After the single-tap redesign, recorded replay uses only
        `ai_raw_packets.jsonl` from the source run.  The fast classical path
        (`ai_bridge.compute_classical_only`) and the AI slow path both run
        off that single stream, identical to live mode.  `packet_bundles.jsonl`
        is no longer replayed â€” bundle-path BER never fed the chart even in
        live mode, and rebuilding header-stats/suppression telemetry from a
        recording is not worth the cost.
        """
        from recorded.reader import (
            read_run_config, read_truth_ledger, read_ai_raw_packets,
        )

        source_path = Path(cfg.recorded_run_path)
        log.info("Loading recorded run from: %s", source_path)

        source_rc = read_run_config(source_path)
        source_truth = read_truth_ledger(source_path)
        source_ai_raw = read_ai_raw_packets(source_path)
        source_session_id = source_rc["session_id"]

        if not source_ai_raw:
            raise RuntimeError(
                f"Recorded replay: {source_path} has no ai_raw_packets.jsonl "
                f"(or the file is empty).  Runs recorded before the single-tap "
                f"redesign (2026-04-10) are not supported â€” they only have "
                f"packet_bundles.jsonl, which no longer feeds the BER chart."
            )

        # New run folder for this replay
        self._session_id = rf.generate_session_id()
        self._run_folder = rf.create_run_folder(self._session_id)
        self._log_handler = rf.setup_session_log(self._run_folder)

        log.info("Replay session ID : %s", self._session_id)
        log.info("Replay run folder : %s", self._run_folder)
        log.info("Source run ID     : %s", source_session_id)
        log.info("Source AI raw pkts: %d", len(source_ai_raw))

        # Copy truth and payload artifacts from source run into replay folder
        import shutil
        for fname in ("tx_payload.json", "truth_ledger.json"):
            src = source_path / fname
            if src.exists():
                shutil.copy2(src, self._run_folder / fname)

        # Compute proof-of-source hash from the copied artifact
        tp_path = self._run_folder / "tx_payload.json"
        self._tx_payload_sha256 = compute_payload_hash(tp_path) if tp_path.exists() else ""

        # Store truth ledger
        self._truth_ledger = source_truth

        # Write run_config with recorded-source trace fields
        rf.write_run_config_start(
            self._run_folder,
            self._session_id,
            cfg,
            self._tx_payload_sha256,
            source_recorded_run_path=str(source_path),
            source_recorded_run_id=source_session_id,
            packet_bundle_count=len(source_ai_raw),
        )

        # Emit run folder path for GUI (same protocol as live mode)
        print(f"RUN_FOLDER:{self._run_folder.resolve()}", flush=True)

        # Stage 5: initialize MetricsEngine (still needed for codebook
        # lookup used by classical truth matching; bundle ingestion is
        # just not exercised in recorded mode any more).
        self._init_metrics_engine()

        # Store AI raw packets for paced replay by the main loop.
        # NOT replayed here â€” __main__.py drives the pacing so the GUI
        # poller sees the graph build up gradually.
        self._pending_replay_ai_raw = source_ai_raw

    def stop_session(self) -> None:
        """
        Transition RUNNING â†’ STOPPING â†’ IDLE.
        Combined mode: stop single TXRX process.
        Separate mode: stop RX first, then TX.
        Flush final artifacts.
        """
        lease = getattr(self, '_radio_lease', None)
        self._radio_lease = None
        try:
            if self.state == SessionState.IDLE:
                return
            if self.state == SessionState.STARTING:
                self._session.transition(SessionState.ERROR)
                log.error("Aborting partially started session: %s", self._session_id)
            elif self.state not in (SessionState.ERROR, SessionState.STOPPING):
                self._session.transition(SessionState.STOPPING)
            log.info("Session stopping: %s", self._session_id)

            # Let an active scan leave a truthful partial report before stopping
            # its radio and worker dependencies. The scan checks this event every
            # 500 ms while collecting packets.
            if self._ber_scan_thread is not None and self._ber_scan_thread.is_alive():
                self._ber_scan_stop_event.set()
                self._ber_scan_thread.join(timeout=5.0)
                if self._ber_scan_thread.is_alive():
                    log.warning("Scan thread did not finalize before SDR shutdown")
                    if self._ber_scan_results is not None:
                        self._ber_scan_results["status"] = "stopped"
                        self._ber_scan_results["stop_reason"] = "session_stopped"
                        if self._active_scan_type == "synthetic_noise":
                            self._write_synthetic_scan_report()
            self._reset_synthetic_scan_timing_state()

            # Combined mode: single process handles both TX and RX
            if self._txrx_proc is not None:
                from tx.launcher import stop_txrx
                log.info("Stopping combined TXRX...")
                stop_txrx(self._txrx_proc)
                self._health.unregister("txrx")
                self._txrx_proc = None

            # Separate mode: stop RX first (prevent overflow logging after TX stops)


            # Stop TX
            if self._tx_proc is not None:
                from tx.launcher import stop_tx
                log.info("Stopping TX...")
                stop_tx(self._tx_proc)
                self._health.unregister("tx")
                self._tx_proc = None

            self._stop_network_monitor()

            # Keep ingestion and AI processing alive until the radio has flushed
            # its final extractor packet, then finish every accepted AI job.
            self._stop_zmq_listener()
            self.drain_ai_queue()
            self.drain_ai_training_queue()
            self._stop_ai_worker()
            self._stop_ai_training_worker()
            writer = self._artifact_writer
            if writer is not None:
                try:
                    writer.close()
                finally:
                    self._artifact_writer_status = writer.status()
                    self._artifact_writer = None

            # Flush final artifacts
            if self._run_folder is not None:
                self._buffer_packet_timings_for_txrx_log()
                self._flush_statistics_to_txrx_log()
                rf.write_run_config_stop(self._run_folder)
                self._save_constellation_buffer()

            # Teardown session log
            if self._log_handler is not None:
                rf.teardown_session_log(self._log_handler)
                self._log_handler = None

            self._session.transition(SessionState.IDLE)
            log.info("Session idle")
        finally:
            if lease is not None and not lease.close():
                log.error('Radio shutdown not acknowledged; check device watchdog status')

    def get_health(self) -> dict:
        """Return current health status of all registered processes."""
        lease = getattr(self, '_radio_lease', None)
        if lease is not None and lease.lost.is_set():
            raise RuntimeError('Radio safety guard ended: '+str(lease.error or lease.reason))
        return self._health.poll_all()

    @property
    def auto_stop_requested(self) -> bool:
        """Whether a successfully completed synthetic run requested shutdown."""
        event = getattr(self, "_auto_stop_requested", None)
        return bool(event is not None and event.is_set())

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _start_network_monitor(self) -> None:
        if self._run_folder is None or self._network_monitor is not None:
            return
        self._network_monitor = NetworkAdapterMonitor(
            self._run_folder,
            PLUTO_NETWORK_INTERFACE_ALIAS,
            PLUTO_NETWORK_LINK_SPEED_MBPS,
        )
        self._network_diag_summary = self._network_monitor.start()

    def _stop_network_monitor(self) -> None:
        if self._network_monitor is None:
            return
        self._network_diag_summary = self._network_monitor.stop()
        self._network_monitor = None

    def _init_metrics_engine(self) -> None:
        """Initialize the MetricsEngine from tx_payload.json artifact."""
        tp_path = self._run_folder / "tx_payload.json" if self._run_folder else None
        if tp_path is None or not tp_path.exists():
            log.warning("No tx_payload.json â€” MetricsEngine not initialized")
            return

        artifact = json.loads(tp_path.read_text(encoding="utf-8"))
        encoding = artifact["encoding"]
        codebook = artifact.get("size_codebook", [])

        if not codebook or self._truth_ledger is None:
            log.warning("Missing codebook or truth ledger â€” MetricsEngine not initialized")
            return

        self._session_encoding = encoding
        self._metrics_engine = MetricsEngine(
            truth_ledger=self._truth_ledger,
            encoding=encoding,
            codebook=codebook,
        )
        log.info("MetricsEngine initialized: encoding=%d, codebook_size=%d",
                 encoding, len(codebook))

        # Keep the raw sizes for diagnostics. Equal-length payload identities
        # are resolved from their known coded truths, not from RX sequence.
        self._ai_codebook_lookup = {
            (encoding, size): index
            for index, size in enumerate(codebook)
            if codebook.count(size) == 1
        }

        # Initialize AI bridge from the model store (fail-loud).
        #
        # Every model lives in ai/models/<key>/ with a self-contained
        # model_config.json and a weights-only live.npz.  If the selected
        # key, its config, or its checkpoint is missing, we log an error
        # and leave self._ai_bridge = None â€” no silent fallback to a
        # different model.  See ai/common/model_store.py.
        model_key = getattr(self._cfg, 'ai_model_key', 'bong_baseline')
        try:
            entry = get_model(model_key)
        except ModelStoreError as exc:
            log.error(
                "Model store lookup failed for '%s': %s â€” AI disabled for this session",
                model_key, exc,
            )
            self._ai_bridge = None
        else:
            try:
                self._ai_bridge = AiBridge.from_model_entry(
                    entry,
                    cnn_pilot_sgd_enabled=bool(getattr(
                        self._cfg, "cnn_pilot_sgd_enabled", False,
                    )),
                    equalizer_architecture=str(getattr(
                        self._cfg, "equalizer_architecture", "legacy",
                    )),
                )
                log.info(
                    "AiBridge initialized from model store: model=%s checkpoint=%s",
                    entry.key, entry.live_checkpoint,
                )
                self._start_ai_worker()
                self._start_ai_training_worker()
            except Exception as exc:
                log.error(
                    "AiBridge initialization failed (model=%s): %s",
                    entry.key, exc,
                )
                self._ai_bridge = None


    def replay_next_batch(self, batch_size: int = 5) -> bool:
        """Replay the next batch of pending AI raw packets.

        Returns True if there are more data to replay, False when done.
        Called by __main__.py in a paced loop so the GUI sees gradual updates.
        In the single-tap design both classical and AI BER are produced by
        `_ingest_ai_raw_packet`, so ai_raw is the only stream we replay.
        """
        pending_ai = getattr(self, "_pending_replay_ai_raw", None)
        if not pending_ai:
            return False

        ai_batch = pending_ai[:batch_size]
        del pending_ai[:batch_size]
        for data in ai_batch:
            self._ingest_ai_raw_packet(data)

        if not pending_ai:
            log.info("Replay complete")
            return False
        return True

    def _ingest_bundle(
        self,
        bundle: PacketBundle,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Optional[Any]:
        """
        Process a single PacketBundle â€” shared entry point for live and recorded.

        Persists to packet_bundles.jsonl (with optional extra metadata for
        provisional packetization fields: symbol_count, boundary_method,
        flush_gap_s, flush_reason).

        Returns BerResult from MetricsEngine if BER was computed, else None.
        """
        self._bundles_ingested += 1
        log.debug("Ingested bundle %s (total: %d)",
                  bundle.rx_packet_handle, self._bundles_ingested)

        # Persist bundle to run folder
        if self._run_folder is not None:
            from recorded.writer import append_bundle
            append_bundle(self._run_folder, bundle, extra=extra)

        # Feed the bundle through MetricsEngine for header stats, identity
        # accounting, and suppression telemetry.  The returned BerResult is
        # intentionally not used any more â€” the paired BER chart is fed
        # from the ai_raw tap (see _ingest_ai_raw_packet).  SNR display is
        # also populated from the ai_raw tap via LTF estimation.
        if self._metrics_engine is not None:
            self._metrics_engine.process_bundle(bundle)
        return None

    def _deserialize_raw_symbols(self, data: Dict[str, Any]):
        """Convert a raw ai_raw JSON payload into a list of 64-bin complex arrays.

        Returns None if the payload is malformed or contains too few symbols
        for classical / AI processing.
        """
        cached = data.get("_shared_raw_symbols_64")
        if cached is not None:
            return cached
        raw_flat = data.get("raw_symbols", [])
        symbol_count = data.get("symbol_count", 0)
        if symbol_count < 4 or len(raw_flat) != symbol_count * 128:
            return None
        raw_arr = np.array(raw_flat, dtype=np.float64)
        symbols_64 = []
        for s in range(symbol_count):
            chunk = raw_arr[s * 128: (s + 1) * 128]
            cpx = chunk[0::2] + 1j * chunk[1::2]
            cpx.setflags(write=False)
            symbols_64.append(cpx)
        # The listener and AI workers hand off this same packet dictionary.
        # Keep one immutable set of arrays instead of rebuilding every FFT
        # symbol from the JSON list on each worker.
        data["_shared_raw_symbols_64"] = symbols_64
        return symbols_64

    @staticmethod
    def _signal_identity_from_data(data: Dict[str, Any]) -> Optional[tuple[int, int]]:
        """Return the SIGNAL identity already validated by frame_equalizer."""
        encoding = data.get("encoding")
        frame_bytes = data.get("frame_bytes")
        try:
            encoding = int(encoding)
            frame_bytes = int(frame_bytes)
        except (TypeError, ValueError):
            return None
        if encoding not in range(8) or not 0 < frame_bytes <= 4095:
            return None
        return encoding, frame_bytes

    def _record_backend_rejection(
        self, path: str, reason: str, packet_id: Optional[int],
        capture_id: Optional[int] = None,
    ) -> None:
        key = f"{path}_{reason}"
        with self._ai_lock:
            count = self._backend_rejections.get(key, 0) + 1
            self._backend_rejections[key] = count
        if count <= 10 or count % 100 == 0:
            log.warning(
                "BACKEND-REJECT path=%s reason=%s packet_id=%s "
                "capture_id=%s count=%d",
                path, reason, packet_id, capture_id, count,
            )

    def _attach_waveform_channel_telemetry(self, data: Dict[str, Any]) -> None:
        """Join waveform PPDU telemetry to an RX packet by STF timestamp."""
        if self._run_folder is None or data.get("channel_packet_index") is not None:
            return
        try:
            timestamp_ns = int(round(
                float(data.get("stf_timestamp_s")) * 1_000_000_000.0
            ))
        except (TypeError, ValueError, OverflowError):
            return
        try:
            stf_perf_ns = int(round(
                float(data.get("stf_perf_s")) * 1_000_000_000.0
            ))
        except (TypeError, ValueError, OverflowError):
            stf_perf_ns = None

        telemetry_path = self._run_folder / "waveform_channel_overlay.calibration.jsonl"
        if telemetry_path != self._waveform_telemetry_path:
            self._waveform_telemetry_path = telemetry_path
            self._waveform_telemetry_offset = 0
            self._waveform_telemetry_by_timestamp_ns.clear()
        if telemetry_path.exists():
            try:
                if telemetry_path.stat().st_size < self._waveform_telemetry_offset:
                    self._waveform_telemetry_offset = 0
                    self._waveform_telemetry_by_timestamp_ns.clear()
                with telemetry_path.open("r", encoding="utf-8") as handle:
                    handle.seek(self._waveform_telemetry_offset)
                    while True:
                        line_start = handle.tell()
                        line = handle.readline()
                        if not line:
                            break
                        if not line.endswith("\n"):
                            handle.seek(line_start)
                            break
                        try:
                            record = json.loads(line)
                            telemetry_timestamp = record.get("stf_timestamp_s")
                            if telemetry_timestamp is None:
                                telemetry_timestamp = record["timestamp_s"]
                            record_timestamp_ns = int(round(
                                float(telemetry_timestamp) * 1_000_000_000.0
                            ))
                            try:
                                record_perf_ns = int(round(
                                    float(record.get("stf_perf_s"))
                                    * 1_000_000_000.0
                                ))
                            except (TypeError, ValueError, OverflowError):
                                record_perf_ns = None
                            self._waveform_telemetry_by_timestamp_ns[
                                (record_timestamp_ns, record_perf_ns)
                            ] = record
                        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                            log.warning("Ignoring malformed waveform telemetry line")
                    self._waveform_telemetry_offset = handle.tell()
            except OSError:
                log.exception("Could not read waveform channel telemetry")
                return

        record = self._waveform_telemetry_by_timestamp_ns.get(
            (timestamp_ns, stf_perf_ns)
        )
        # Old telemetry did not contain the monotonic STF clock. Retain the
        # timestamp-only join for replaying those runs.
        if record is None:
            record = self._waveform_telemetry_by_timestamp_ns.get(
                (timestamp_ns, None)
            )
        if record is None and self._waveform_telemetry_by_timestamp_ns:
            nearest_key = min(
                self._waveform_telemetry_by_timestamp_ns,
                key=lambda value: abs(value[0] - timestamp_ns),
            )
            perf_matches = (
                stf_perf_ns is None
                or nearest_key[1] is None
                or abs(nearest_key[1] - stf_perf_ns) <= 1_000
            )
            if abs(nearest_key[0] - timestamp_ns) <= 1_000 and perf_matches:
                record = self._waveform_telemetry_by_timestamp_ns[nearest_key]
        if record is None:
            return

        try:
            packet_index = int(record["packet_index"])
        except (KeyError, TypeError, ValueError):
            return
        if packet_index <= 0:
            return
        coherence = 1
        if self._ai_bridge is not None:
            try:
                coherence = max(1, int(
                    self._ai_bridge.overlay_parameters.get("coherence_packets", 1)
                ))
            except (TypeError, ValueError):
                coherence = 1
        data["channel_packet_index"] = packet_index
        data["channel_block_index"] = (packet_index - 1) // coherence
        data["channel_packet_in_block"] = ((packet_index - 1) % coherence) + 1
        data["channel_index_basis"] = "waveform_ppdu_timestamp"
        data["channel_config_revision_ns"] = record.get("config_revision_ns")
        data["channel_requested_evm_pct"] = record.get("requested_evm_pct")
        data["channel_measured_evm_pct"] = record.get("ppdu_measured_evm_pct")
        data["channel_ppdu_output_rms_ratio"] = record.get(
            "ppdu_output_rms_ratio"
        )
        for name in ("ppdu_complete", "ppdu_samples_measured", "ppdu_samples_expected",
                     "candidate_input_peak", "candidate_output_peak"):
            data["channel_"+name] = record.get(name)

        if len(self._waveform_telemetry_by_timestamp_ns) > 8192:
            for old_key in list(self._waveform_telemetry_by_timestamp_ns)[:-4096]:
                del self._waveform_telemetry_by_timestamp_ns[old_key]

    def _ingest_ai_raw_packet(self, data: Dict[str, Any]) -> None:
        started = time.perf_counter()
        timings = {}
        for name in ("confirmation_dispatch_ms", "capture_wait_for_confirm_ms",
                     "confirm_wait_for_capture_ms", "capture_ready_to_emit_ms"):
            if data.get(name) is not None:
                timings[name.removesuffix("_ms")] = float(data[name])
        received = data.get("_listener_received_wall_s")
        emitted = data.get("frame_emit_timestamp_s")
        if emitted is not None:
            timings["emit_to_listener"] = max(0.0, ((received or time.time()) - emitted) * 1000)
        try:
            self._ingest_ai_raw_packet_impl(data, timings, started)
        finally:
            timings["ingest_total"] = (time.perf_counter() - started) * 1000
            self._record_ingest_timings(timings)

    def _record_ingest_timings(self, timings):
        from collections import deque
        with self._ingest_timing_lock:
            for name, value in timings.items():
                self._ingest_timings.setdefault(name, deque(maxlen=500)).append(value)

    def _ingest_timing_snapshot(self):
        if not hasattr(self, "_ingest_timing_lock"):
            return {}
        with self._ingest_timing_lock:
            samples = {key: np.asarray(list(values)) for key, values in self._ingest_timings.items()}
        return {key: dict(count=int(values.size), last=float(values[-1]),
                          mean=float(values.mean()), p95=float(np.percentile(values, 95)),
                          maximum=float(values.max())) for key, values in samples.items()}

    def _ingest_ai_raw_packet_impl(self, data: Dict[str, Any], timings, ingest_started) -> None:
        """Run LS equalization on ingest and queue LS FEC alongside BONG/SGD.

        LS and the AI methods use the same post-FFT symbols. LS FEC receives
        only hard decisions, while the AI worker joins all results by packet ID.
        """
        data["_host_ingest_started_perf_s"] = ingest_started
        stage_started = time.perf_counter()
        self._attach_waveform_channel_telemetry(data)
        timings["attach_telemetry"] = (time.perf_counter() - stage_started) * 1000
        # Persist AI raw packet to run folder (live mode only â€” skip during replay
        # to avoid re-writing data that was loaded from the source run folder)
        is_recorded = (self._cfg is not None
                       and self._cfg.mode == SessionMode.RECORDED)
        if (
            self._run_folder is not None
            and not is_recorded
            and self._save_ai_raw_packets
        ):
            from recorded.writer import append_ai_raw_packet
            stage_started = time.perf_counter()
            writer = getattr(self, "_artifact_writer", None)
            if writer is not None:
                writer.record_raw(data)
            else:
                append_ai_raw_packet(self._run_folder, data)
            timings["raw_record_submit"] = (time.perf_counter() - stage_started) * 1000

        packet_id = data.get("packet_id")
        try:
            packet_id_int = int(packet_id) if packet_id is not None else None
        except (TypeError, ValueError):
            packet_id_int = None
        self._update_packet_timing(
            packet_id_int,
            stf_timestamp_s=data.get("stf_timestamp_s", data.get("capture_timestamp_s")),
            stf_perf_s=data.get("stf_perf_s"),
            sync_long_timestamp_s=data.get("sync_long_timestamp_s"),
            sync_long_perf_s=data.get("sync_long_perf_s"),
            frame_gate_timestamp_s=data.get("frame_gate_timestamp_s"),
            frame_gate_perf_s=data.get("frame_gate_perf_s"),
            ltf_timestamp_s=data.get("ltf_timestamp_s"),
            ltf_perf_s=data.get("ltf_perf_s"),
            fft_timestamp_s=data.get("fft_timestamp_s"),
            fft_perf_s=data.get("fft_perf_s"),
            frame_emit_timestamp_s=data.get("frame_emit_timestamp_s"),
            frame_emit_perf_s=data.get("frame_emit_perf_s"),
            rx_frame_seq=data.get("rx_frame_seq"),
        )

        stage_started = time.perf_counter()
        symbols_64 = self._deserialize_raw_symbols(data)
        timings["deserialize"] = (time.perf_counter() - stage_started) * 1000
        if symbols_64 is None:
            self._record_backend_rejection(
                "capture", "malformed_raw_symbols", packet_id_int,
                data.get("capture_id"))
            return

        # Before any branch/header decision: one common measurement, including
        # packets whose independent host decoders subsequently fail.
        if data.get('arm_lsig_gate_passed'):
            from python_rx.snr_measurement import measure, DisplaySNR
            session = data.get('session_id', '')
            if getattr(self, '_preamble_snr_session', None) != session:
                self._preamble_snr_records = {}
                self._preamble_snr_display = DisplaySNR()
                self._preamble_snr_session = session
            if packet_id_int not in self._preamble_snr_records:
                measurement = data.get('snr_measurements') or measure(symbols_64)
                self._preamble_snr_records[packet_id_int] = measurement
                if len(self._preamble_snr_records) > 10000:
                    self._preamble_snr_records.pop(next(iter(self._preamble_snr_records)))
                context = (session, json.dumps(data.get('snr_display_context', {}), sort_keys=True),
                           self._live_tx_atten_db, self._live_rx_gain_db)
                self._preamble_snr_display.update(measurement, context)

        stage_started = time.perf_counter()
        trusted_identity = self._signal_identity_from_data(data)
        ls_header_identity = None
        data["_raw_l_sig_validated"] = False
        try:
            if data.get('arm_lsig_gate_passed'):
                from backend.lsig_hypotheses import decode_ls_header
                raw_l_sig,diagnostic=decode_ls_header(symbols_64[:3])
                data['_lsig_diagnostic']=diagnostic
                self._last_arm_frontend=dict(data.get('arm_frontend',{}))
            else:
                raw_l_sig = decode_l_sig(symbols_64[0], symbols_64[1], symbols_64[2])
        except Exception:
            log.exception(
                "Raw LS L-SIG decode failed pid=%s capture_id=%s",
                packet_id, data.get("capture_id"),
            )
            self._record_backend_rejection(
                "ls_header", "decode_exception", packet_id_int,
                data.get("capture_id"))
            raw_l_sig = None
        data["_raw_l_sig_identity"] = (
            tuple(raw_l_sig[:2]) if raw_l_sig is not None else None
        )
        if raw_l_sig is None:
            self._record_backend_rejection(
                "ls_header", "decode_failed", packet_id_int,
                data.get("capture_id"))
        elif trusted_identity is not None and raw_l_sig[:2] != trusted_identity:
            log.warning(
                "LS-HEADER-MISMATCH packet_id=%s capture_id=%s "
                "receiver=%s raw_ls=%s",
                packet_id, data.get("capture_id"),
                trusted_identity, raw_l_sig[:2],
            )
            self._record_backend_rejection(
                "ls_header", "identity_mismatch", packet_id_int,
                data.get("capture_id"))
        else:
            ls_header_identity = raw_l_sig[:2]
            data["_raw_l_sig_validated"] = True

        timings["ls_header"] = (time.perf_counter() - stage_started) * 1000
        stage_started = time.perf_counter()
        capture_integrity = _capture_tail_power_integrity(symbols_64)
        timings["integrity"] = (time.perf_counter() - stage_started) * 1000
        if not capture_integrity["passed"]:
            log.warning(
                "CAPTURE-INTEGRITY packet_id=%s capture_id=%s reason=%s "
                "tail_ratio=%.4f tail_rms=%.6f reference_rms=%.6f",
                packet_id,
                data.get("capture_id"),
                capture_integrity["reason"],
                capture_integrity.get("tail_min_rms_ratio", 0.0),
                capture_integrity.get("tail_min_rms", 0.0),
                capture_integrity.get("reference_rms", 0.0),
            )
            self._record_backend_rejection(
                "capture", str(capture_integrity["reason"]), packet_id_int,
                data.get("capture_id"),
            )
            return

        # Packet identity is anchored by the edge candidate marker. A failed
        # LS header affects the LS lane, not the BONG/SGD header attempts.
        if not self._cal_done:
            if ls_header_identity is not None:
                self._collect_calibration_ltf(data)

        if self._ai_bridge is None:
            return

        # Apply CFO, multipath, and AWGN exactly once. LS, training, frozen
        # CNN, and adapted CNN then observe the same degraded packet even if
        # the asynchronous workers run after the GUI changes a slider.
        stage_started = time.perf_counter()
        channel_symbols_64, channel_overlay_active = (
            self._ai_bridge.prepare_channel_symbols(symbols_64)
        )
        timings["channel_prepare"] = (time.perf_counter() - stage_started) * 1000
        overlay_parameters = self._ai_bridge.overlay_parameters
        data["_paired_noise_metadata"] = {
            key: overlay_parameters[key] for key in (
                "noise_sequence", "noise_rng_policy", "noise_rng_state_before",
                "noise_packet_index", "noise_symbol_count", "noise_snr_db", "target_snr_db",
            ) if key in overlay_parameters
        }
        for output_key, parameter_key in (
            ("channel_packet_index", "packet_index"),
            ("channel_block_index", "block_index"),
            ("channel_packet_in_block", "packet_in_block"),
        ):
            value = overlay_parameters.get(parameter_key)
            if value is not None:
                data[output_key] = int(value)
        if overlay_parameters.get("block_index") is not None:
            data["channel_index_basis"] = "receiver_accepted_packet"
        data["_paired_channel_symbols_64"] = channel_symbols_64
        data["_paired_channel_overlay_active"] = channel_overlay_active

        # The pre-overlay header is only an acquisition/layout diagnostic.
        # Score LS against the same degraded header seen by both pilot lanes.
        if not data.get('arm_lsig_gate_passed'):
            _measure_degraded_ls_header(data, channel_symbols_64, trusted_identity)
        data["_ls_header_done_perf_s"] = time.perf_counter()
        data["_ls_header_done_wall_s"] = time.time()

        # --- Fast classical path (runs here, in the ZMQ listener thread) ---
        # Compute LS+ZF+hard-slice BER against truth before the packet is
        # handed to the AI worker.  This is what the coverage metric treats
        # as the denominator, and it is the same symbols the AI worker will
        # later process, so comparison is exact.
        if (packet_id is not None and self._truth_ledger is not None
                and (trusted_identity is not None or ls_header_identity is not None)):
            try:
                t_ls_start = time.perf_counter()
                cl_result = self._ai_bridge.compute_classical_only(
                    symbols_64,
                    signal_identity=trusted_identity or ls_header_identity,
                    channel_symbols_64=channel_symbols_64,
                    channel_overlay_active=channel_overlay_active,
                )
                lsmse_ms = (time.perf_counter() - t_ls_start) * 1000.0
                timings["classical_equalize"] = lsmse_ms
            except Exception:
                log.exception("Classical fast-path error pid=%d", packet_id)
                cl_result = None
                lsmse_ms = None
            self._update_packet_timing(packet_id_int, lsmse_ms=lsmse_ms)
            if cl_result is not None:
                data['_ls_equalizer_timing']={
                    'channel_estimation_ms':getattr(cl_result,'channel_estimation_ms',None),
                    'equalization_ms':getattr(cl_result,'equalization_ms',None),
                    'data_symbols':cl_result.n_data_symbols,
                }
                self._record_classical_from_raw(packet_id, cl_result, data)
                data["_ls_fec_future"] = self._submit_ls_fec(packet_id)
            else:
                reason = (
                    "processing_with_trusted_signal"
                    if trusted_identity is not None else "l_sig_decode"
                )
                self._record_backend_rejection("classical", reason, packet_id)

        stage_started = time.perf_counter()
        enqueue_perf = time.perf_counter()
        data["_ai_inference_enqueue_perf_s"] = enqueue_perf
        # Capture before this packet can reach the training queue. Its LTF
        # update is not allowed to decode its own DATA payload.
        data["_ai_model_snapshot"] = (
            self._ai_bridge.capture_inference_model_snapshot(
                packet_id=packet_id_int,
            )
        )
        ai_enqueued = False
        timings["model_snapshot"] = (time.perf_counter() - stage_started) * 1000
        data["_ai_skip_inference"] = self._ai_inference_suppressed
        try:
            self._ai_queue.put_nowait(data)
            ai_enqueued = True
            timings["ingest_to_enqueue"] = (time.perf_counter() - ingest_started) * 1000
        except queue.Full:
            ls_future = data.get("_ls_fec_future")
            if ls_future is not None:
                ls_future.cancel()
            # AI can't keep up â€” drop this packet (expected at ~700ms/pkt)
            self._ai_packets_dropped = getattr(self, '_ai_packets_dropped', 0) + 1
            if self._ai_packets_dropped % 20 == 1:
                log.info("AI queue full, dropped %d packets so far (queue=%d)",
                         self._ai_packets_dropped, self._ai_queue.qsize())

        if (
            self._ai_training_enabled
            and self._ai_training_running
            and not self._ai_training_suppressed
            and not getattr(self._ai_bridge, "pilot_bong_enabled", False)
            and (
                self._ai_training_packet_budget is None
                or self._ai_training_packet_budget > 0
            )
        ):
            data["_ai_training_enqueue_perf_s"] = enqueue_perf
            try:
                self._ai_training_queue.put_nowait(data)
                if self._ai_training_packet_budget is not None:
                    self._ai_training_packet_budget -= 1
            except queue.Full:
                self._ai_training_dropped += 1
                if self._ai_training_dropped % 20 == 1:
                    log.warning(
                        "AI training queue full, dropped %d updates (queue=%d)",
                        self._ai_training_dropped,
                        self._ai_training_queue.qsize(),
                    )

    @staticmethod
    def _per_frame_bers(rx_bits: list, truth_bits: list, n_bpsc: int) -> list:
        """Split paired bit streams into 48*n_bpsc chunks (one per DATA frame) and
        return BER per chunk.  Any trailing partial chunk is ignored."""
        bits_per_frame = 48 * n_bpsc
        if bits_per_frame <= 0 or not rx_bits:
            return []
        n_frames = len(rx_bits) // bits_per_frame
        out: list = []
        for i in range(n_frames):
            s = i * bits_per_frame
            e = s + bits_per_frame
            r = rx_bits[s:e]
            t = truth_bits[s:e]
            errs = sum(1 for a, b in zip(r, t) if a != b)
            out.append(errs / bits_per_frame)
        return out

    def _store_frame_bers(self, store, packet_id: int, bers: list) -> None:
        """Insert per-frame BERs into a bounded OrderedDict keyed by packet_id."""
        store[packet_id] = bers
        while len(store) > self._frame_ber_max:
            store.popitem(last=False)

    @staticmethod
    def _top_k_frame_indices(
        ai_fb: list, cl_fb: list, k: int
    ) -> list:
        """Pick the k DATA-frame indices with the highest BER across both paths.

        Ranking key per frame i:  max(ai_fb[i], cl_fb[i])  with NaN treated as
        -inf so the valid side wins.  Frames where both are NaN are excluded.
        Ties break toward the lower original index.  The returned indices are
        re-sorted in ascending order to preserve temporal reading."""
        import math
        n = max(len(ai_fb), len(cl_fb))
        scored: list = []
        for i in range(n):
            a = ai_fb[i] if i < len(ai_fb) else float("nan")
            c = cl_fb[i] if i < len(cl_fb) else float("nan")
            a_ok = isinstance(a, (int, float)) and not math.isnan(a)
            c_ok = isinstance(c, (int, float)) and not math.isnan(c)
            if not a_ok and not c_ok:
                continue
            ranked = max(
                a if a_ok else float("-inf"),
                c if c_ok else float("-inf"),
            )
            scored.append((ranked, i))
        # Highest BER first, original index as tiebreak
        scored.sort(key=lambda x: (-x[0], x[1]))
        picked = [i for _, i in scored[:k]]
        picked.sort()
        return picked

    def _record_classical_from_raw(
        self, packet_id: int, cl_result, channel_metadata: Optional[dict] = None,
    ) -> None:
        """Compute classical BER from a ClassicalResult and record it.

        Performs identity lookup against the truth ledger, computes BER
        against the matching truth entry, stores the result keyed by
        packet_id, bumps `_classical_computed_count`, and appends the
        LTF-derived SNR to the smoothing window.  Called in the ZMQ
        listener thread.
        """
        from metrics.ber import compute_ber_from_bits
        from metrics.demapper import extract_bits

        if self._truth_ledger is None:
            return

        n_bpsc = cl_result.n_bpsc
        from metrics.truth_resolver import resolve_coded_truth
        resolution = resolve_coded_truth(
            self._truth_ledger,
            cl_result.encoding,
            cl_result.frame_bytes,
            list(cl_result.classical_hard_bytes),
            n_bpsc,
        )
        if resolution is None:
            log.debug(
                "Classical: ambiguous/unknown identity enc=%d bytes=%d pid=%d",
                cl_result.encoding, cl_result.frame_bytes, packet_id,
            )
            return
        truth_entry = resolution.entry
        loop_index = truth_entry.loop_index

        truth_bits = extract_bits(truth_entry.coded_bit_truth, n_bpsc)
        cl_bits = extract_bits(cl_result.classical_hard_bytes, n_bpsc)
        if len(cl_bits) != len(truth_bits):
            return
        ber, n_errors, n_total = compute_ber_from_bits(cl_bits, truth_bits)
        frame_bers = self._per_frame_bers(cl_bits, truth_bits, n_bpsc)
        observed_ber, observed_errors = ber, n_errors
        l_sig_valid = bool((channel_metadata or {}).get("_raw_l_sig_validated", True))
        ber, n_errors, n_total, frame_bers = _score_lsig_erasure(
            ber, n_errors, n_total, frame_bers, l_sig_valid,
        )
        expected_psdu = build_mac_frame(truth_entry.payload_bytes)

        with self._ai_lock:
            self._classical_results[packet_id] = {
                "ber": ber, "n_errors": n_errors, "n_total": n_total,
                "l_sig_valid": l_sig_valid,
                "l_sig_identity": (channel_metadata or {}).get(
                    "_raw_l_sig_identity"
                ),
                "observed_pre_viterbi_ber": observed_ber,
                "observed_pre_viterbi_bit_errors": observed_errors,
                "ber_scoring_policy": "lsig_packet_erasure",
                "hard_decisions": list(cl_result.classical_hard_bytes),
                "soft_bits": cl_result.soft_bits,
                "gain_soft": cl_result.pilot_gain_soft_bits,
                "control_log_file": str(self._run_folder/"ls_gain_control.jsonl"),
                "encoding": int(cl_result.encoding),
                "frame_bytes": int(cl_result.frame_bytes),
                "loop_index": int(loop_index),
                "tx_packet_id": str(truth_entry.packet_id),
                "expected_psdu": expected_psdu,
                "current_snr_db": cl_result.snr_db,
                "effective_snr_db": cl_result.effective_snr_db,
                "stf_timestamp_s": (channel_metadata or {}).get(
                    "stf_timestamp_s"
                ),
                "stf_perf_s": (channel_metadata or {}).get("stf_perf_s"),
                "rx_start_seq": (channel_metadata or {}).get("rx_start_seq"),
                "edge_stream_id": (channel_metadata or {}).get("edge_stream_id"),
                "edge_packet_seq": (channel_metadata or {}).get("edge_packet_seq"),
                "edge_candidate_ordinal": (channel_metadata or {}).get(
                    "edge_candidate_ordinal"
                ),
                "edge_adc_sample_index": (channel_metadata or {}).get(
                    "edge_adc_sample_index"
                ),
                "edge_stf_offset": (channel_metadata or {}).get("edge_stf_offset"),
                "channel_block_index": (channel_metadata or {}).get(
                    "channel_block_index"
                ),
                "channel_packet_index": (channel_metadata or {}).get(
                    "channel_packet_index"
                ),
                "channel_packet_in_block": (channel_metadata or {}).get(
                    "channel_packet_in_block"
                ),
                "channel_index_basis": (channel_metadata or {}).get(
                    "channel_index_basis"
                ),
                "channel_config_revision_ns": (channel_metadata or {}).get(
                    "channel_config_revision_ns"
                ),
                "channel_requested_evm_pct": (channel_metadata or {}).get(
                    "channel_requested_evm_pct"
                ),
                "channel_measured_evm_pct": (channel_metadata or {}).get(
                    "channel_measured_evm_pct"
                ),
                "channel_ppdu_output_rms_ratio": (channel_metadata or {}).get(
                    "channel_ppdu_output_rms_ratio"
                ),
            }
            self._store_frame_bers(self._classical_frame_bers, packet_id, frame_bers)
            self._classical_total_errors += n_errors
            self._classical_total_bits += n_total
            self._classical_computed_count += 1
            if packet_id > self._max_classical_pid:
                self._max_classical_pid = packet_id
            if cl_result.snr_db is not None:
                self._recent_snr_window.append(float(cl_result.snr_db))
            if cl_result.effective_snr_db is not None:
                self._recent_effective_snr_window.append(float(cl_result.effective_snr_db))
            elif not cl_result.channel_overlay_active:
                self._recent_effective_snr_window.clear()
            self._try_pair_and_prune(packet_id)

    def _submit_ls_fec(self, packet_id: int) -> Optional[Future]:
        """Queue the small LS decision block without blocking packet ingestion."""
        pool = getattr(self, "_ls_fec_pool", None)
        if pool is None or not self._ls_fec_slots.acquire(blocking=False):
            return None
        with self._ai_lock:
            classical = self._classical_results.get(packet_id)
            arguments = None if classical is None else (
                packet_id, bytes(classical["hard_decisions"]), classical["encoding"],
                classical["frame_bytes"], classical["expected_psdu"],
                classical["l_sig_valid"], classical.get("l_sig_identity"),
                classical.get("soft_bits"),classical.get("gain_soft"),classical.get("control_log_file"),
            )
        if arguments is None:
            self._ls_fec_slots.release()
            return None
        try:
            future = pool.submit(_ls_fec_job, *arguments)
        except RuntimeError:
            self._ls_fec_slots.release()
            log.exception("LS FEC worker unavailable; using comparison worker")
            return None
        future.add_done_callback(lambda _future: self._ls_fec_slots.release())
        return future

    def drain_ai_queue(self, timeout: float = 30.0) -> None:
        """Wait for the AI worker thread to process all queued packets."""
        if self._ai_bridge is None:
            return
        import time as _time
        deadline = _time.monotonic() + timeout
        while self._ai_queue.unfinished_tasks and _time.monotonic() < deadline:
            if (
                self._active_scan_type == "synthetic_noise"
                and self._ber_scan_stop_event.is_set()
            ):
                break
            _time.sleep(0.1)
        remaining = self._ai_queue.unfinished_tasks
        if remaining:
            log.warning(
                "AI queue drain timeout: %d jobs unfinished (active pid=%s, queued=%d)",
                remaining,
                self._ai_worker_active_packet_id,
                self._ai_queue.qsize(),
            )
        else:
            log.info("AI queue drained successfully")

    def _discard_pending_ai_jobs(self, reason: str) -> int:
        """Discard queued inference/training captured before an SNR boundary."""
        discarded = 0
        while True:
            try:
                dropped = self._ai_queue.get_nowait()
            except queue.Empty:
                break
            else:
                ls_future = dropped.get("_ls_fec_future")
                if ls_future is not None:
                    ls_future.cancel()
                discarded += 1
                self._ai_queue.task_done()
        training_discarded = 0
        training_queue = getattr(self, "_ai_training_queue", None)
        while training_queue is not None:
            try:
                training_queue.get_nowait()
            except queue.Empty:
                break
            else:
                training_discarded += 1
                training_queue.task_done()
        discarded += training_discarded
        if getattr(self, "_ai_bridge", None) is not None:
            self._ai_bridge.reset_adaptation_gate(reason)
            deadline = time.monotonic() + 30.0
            while (
                getattr(self, "_ai_training_active_packet_id", None) is not None
                and time.monotonic() < deadline
            ):
                time.sleep(0.01)
            self._ai_bridge.reset_adaptation_gate(reason)
            if getattr(self, "_ai_training_active_packet_id", None) is not None:
                log.warning(
                    "Active BONG training did not stop before AI boundary: pid=%s",
                    self._ai_training_active_packet_id,
                )
        inference_deadline = time.monotonic() + 5.0
        while (
            getattr(self, "_ai_worker_active_packet_id", None) is not None
            and time.monotonic() < inference_deadline
        ):
            time.sleep(0.01)
        if getattr(self, "_ai_worker_active_packet_id", None) is not None:
            log.warning(
                "Active AI inference did not stop before AI boundary: pid=%s",
                self._ai_worker_active_packet_id,
            )
        self._ai_scan_jobs_discarded = (
            getattr(self, "_ai_scan_jobs_discarded", 0) + discarded
        )
        if discarded:
            log.info("Discarded %d stale AI jobs: %s", discarded, reason)
        return discarded

    def _prepare_synthetic_bong_for_measurement(self) -> None:
        """Adapt on a bounded warmup, then freeze BONG for point measurement."""
        bridge = getattr(self, "_ai_bridge", None)
        if bridge is not None and getattr(bridge, "pilot_bong_enabled", False):
            # Standalone BONG updates synchronously from the LTF and pilots in
            # the frame it equalizes. The legacy training worker has no work
            # for this path, so waiting on its budget advances the fading
            # trajectory until the 30-second timeout.
            self._ai_training_suppressed = True
            self._ai_training_packet_budget = None
            log.info(
                "Synthetic point uses same-frame standalone BONG; legacy "
                "training warmup skipped"
            )
            return
        training_thread = getattr(self, "_ai_training_thread", None)
        if (
            training_thread is None
            or not training_thread.is_alive()
            or not getattr(self, "_ai_training_enabled", False)
        ):
            self._ai_training_suppressed = True
            self._ai_training_packet_budget = None
            return

        self._ai_training_packet_budget = _SYNTHETIC_SCAN_ADAPTATION_PACKETS
        self._ai_training_suppressed = False
        deadline = time.monotonic() + 30.0
        while (
            self._ai_training_packet_budget > 0
            and not self._ber_scan_stop_event.is_set()
            and time.monotonic() < deadline
        ):
            time.sleep(0.05)
        self._ai_training_suppressed = True
        self._ai_training_packet_budget = None
        self.drain_ai_training_queue(timeout=30.0)
        log.info(
            "Synthetic point BONG warmup complete; adaptation frozen for "
            "measurement (warmup_packets=%d)",
            _SYNTHETIC_SCAN_ADAPTATION_PACKETS,
        )

    def drain_ai_training_queue(self, timeout: float = 30.0) -> None:
        """Wait for asynchronous model updates without blocking live inference."""
        if self._ai_bridge is None:
            return
        deadline = time.monotonic() + timeout
        while (
            self._ai_training_queue.unfinished_tasks
            and time.monotonic() < deadline
        ):
            time.sleep(0.1)
        remaining = self._ai_training_queue.unfinished_tasks
        if remaining:
            log.warning(
                "AI training queue drain timeout: %d jobs unfinished "
                "(active pid=%s, queued=%d)",
                remaining,
                self._ai_training_active_packet_id,
                self._ai_training_queue.qsize(),
            )
        else:
            log.info("AI training queue drained successfully")

    def _record_ai_queue_wait(self, kind: str, wait_ms: float) -> None:
        last_attr = f"_ai_{kind}_queue_wait_last_ms"
        avg_attr = f"_ai_{kind}_queue_wait_avg_ms"
        max_attr = f"_ai_{kind}_queue_wait_max_ms"
        previous = getattr(self, avg_attr)
        average = wait_ms if previous is None else 0.1 * wait_ms + 0.9 * previous
        setattr(self, last_attr, round(wait_ms, 3))
        setattr(self, avg_attr, round(average, 3))
        setattr(self, max_attr, max(getattr(self, max_attr), wait_ms))

    @staticmethod
    def _configure_ai_worker_thread(cpu: int, priority: int, name: str) -> None:
        """Pin one Windows worker thread and set its relative priority."""
        import sys
        if sys.platform != "win32":
            return
        try:
            import ctypes
            kernel32 = ctypes.windll.kernel32
            kernel32.GetCurrentThread.restype = ctypes.c_void_p
            kernel32.SetThreadAffinityMask.argtypes = [
                ctypes.c_void_p, ctypes.c_size_t]
            kernel32.SetThreadAffinityMask.restype = ctypes.c_size_t
            kernel32.SetThreadPriority.argtypes = [
                ctypes.c_void_p, ctypes.c_int]
            kernel32.SetThreadPriority.restype = ctypes.c_int
            thread = kernel32.GetCurrentThread()
            previous_mask = kernel32.SetThreadAffinityMask(thread, 1 << cpu)
            priority_ok = kernel32.SetThreadPriority(thread, priority)
            if not previous_mask or not priority_ok:
                log.warning(
                    "%s scheduling incomplete: cpu=%d affinity_ok=%s priority_ok=%s",
                    name, cpu, bool(previous_mask), bool(priority_ok),
                )
            else:
                log.info(
                    "%s scheduling applied: cpu=%d priority=%d",
                    name, cpu, priority,
                )
        except Exception:
            log.exception("%s scheduling setup failed", name)

    def _start_ai_worker(self) -> None:
        """Start the dedicated AI processing thread."""
        if self._ai_bridge is None:
            return
        if os.environ.get("WIFI_PARALLEL_PILOT_PROCESSES") == "1":
            if (not self._ai_bridge.pilot_bong_enabled
                    or not self._ai_bridge._cnn_pilot_sgd_enabled
                    or self._ai_bridge._ltf_bong_mode != "lean"
                    or self._ai_bridge._equalizer_architecture != "legacy"):
                raise RuntimeError(
                    "Parallel pilot workers require legacy Lean LTF with pilot SGD"
                )
            from backend.parallel_pilot import ParallelPilotReceiver
            self._parallel_pilot_receiver = ParallelPilotReceiver(
                self._ai_bridge._model_key or "bong_baseline", run_folder=self._run_folder,
            )
        try:
            self._ls_fec_pool = ProcessPoolExecutor(
                max_workers=1, mp_context=multiprocessing.get_context("spawn"),
                initializer=_ls_fec_process_init,
            )
            self._ls_fec_pool.submit(time.time)  # Start before RF packets arrive.
        except (OSError, RuntimeError):
            log.exception("LS FEC process unavailable; using comparison worker")
            if self._ls_fec_pool is not None:
                self._ls_fec_pool.shutdown(wait=False, cancel_futures=True)
                self._ls_fec_pool = None
        self._ai_running = True
        self._ai_prefetched_data = None

        def _worker():
            import numpy as np
            from metrics.ber import compute_ber_from_bits
            from metrics.demapper import extract_bits

            self._configure_ai_worker_thread(
                cpu_plan()["parent"] if self._parallel_pilot_receiver is not None else 0,
                1, "AI inference worker",
            )

            while (self._ai_running or not self._ai_queue.empty()
                   or self._ai_prefetched_data is not None):
                try:
                    data = self._ai_prefetched_data
                    if data is None:
                        data = self._ai_queue.get(timeout=0.5)
                    else:
                        self._ai_prefetched_data = None
                except queue.Empty:
                    continue

                try:
                    packet_id = data.get("packet_id")
                    self._ai_worker_active_packet_id = packet_id
                    self._ai_worker_started_perf = data.get(
                        "_parallel_started_perf", time.perf_counter(),
                    )
                    enqueued = data.get("_ai_inference_enqueue_perf_s")
                    if enqueued is not None:
                        self._record_ai_queue_wait(
                            "inference",
                            (self._ai_worker_started_perf - float(enqueued)) * 1000.0,
                        )
                    if data.get("_ai_skip_inference", False):
                        continue
                    if self._ai_packets_processed < 5:
                        log.info(
                            "AI worker processing pid=%s symbols=%s queue=%d",
                            packet_id,
                            data.get("symbol_count"),
                            self._ai_queue.qsize(),
                        )
                    self._process_ai_raw_packet(data, np, compute_ber_from_bits, extract_bits)
                except Exception:
                    log.exception("AI worker: unhandled exception processing packet")
                finally:
                    self._ai_worker_active_packet_id = None
                    self._ai_worker_started_perf = None
                    self._ai_queue.task_done()

        self._ai_thread = threading.Thread(target=_worker, daemon=True, name="ai-worker")
        self._ai_thread.start()
        log.info("AI worker thread started")

    def _start_ai_training_worker(self) -> None:
        """Train a private model concurrently and publish immutable snapshots."""
        if self._ai_bridge is None:
            return
        self._ai_training_running = True

        def _worker():
            # The update occupies its dedicated core only briefly; above-normal
            # priority reduces GUI/background preemption without affecting TX/RX.
            self._configure_ai_worker_thread(2, 1, "AI training worker")
            training_model = None
            training_generation = self._ai_bridge.model_generation

            while self._ai_training_running or not self._ai_training_queue.empty():
                try:
                    data = self._ai_training_queue.get(timeout=0.5)
                except queue.Empty:
                    continue
                try:
                    packet_id = data.get("packet_id")
                    self._ai_training_active_packet_id = packet_id
                    started = time.perf_counter()
                    enqueued = data.get("_ai_training_enqueue_perf_s")
                    if enqueued is not None:
                        self._record_ai_queue_wait(
                            "training", (started - float(enqueued)) * 1000.0)
                    if not self._ai_training_enabled:
                        continue
                    if training_generation != self._ai_bridge.model_generation:
                        training_generation = self._ai_bridge.model_generation
                    symbols_64 = self._deserialize_raw_symbols(data)
                    if symbols_64 is None:
                        continue
                    training_ms = self._ai_bridge.train_raw_packet(
                        symbols_64,
                        training_model,
                        expected_generation=training_generation,
                        packet_id=packet_id,
                        signal_identity=self._signal_identity_from_data(data),
                        channel_symbols_64=data.get(
                            "_paired_channel_symbols_64"
                        ),
                    )
                    if training_ms is not None:
                        self._ai_training_updates += 1
                        if (
                            self._ai_training_updates <= 3
                            or self._ai_training_updates % 100 == 0
                        ):
                            log.info(
                                "AI parallel training update #%d pid=%s "
                                "training=%.1fms queue=%d",
                                self._ai_training_updates,
                                packet_id,
                                training_ms,
                                self._ai_training_queue.qsize(),
                            )
                    else:
                        self._record_backend_rejection(
                            "training", "signal_or_processing", packet_id)
                except Exception:
                    log.exception("AI training worker: update failed")
                finally:
                    self._ai_training_active_packet_id = None
                    self._ai_training_queue.task_done()

        self._ai_training_thread = threading.Thread(
            target=_worker, daemon=True, name="ai-training-worker")
        self._ai_training_thread.start()
        log.info("AI parallel training worker started")

    def _stop_ai_worker(self) -> None:
        """Stop the AI worker thread."""
        self._ai_running = False
        if self._ai_thread is not None:
            self._ai_thread.join(timeout=3.0)
            self._ai_thread = None
        if self._ls_fec_pool is not None:
            self._ls_fec_pool.shutdown(wait=True, cancel_futures=True)
            self._ls_fec_pool = None
        if self._parallel_pilot_receiver is not None:
            self._parallel_pilot_receiver.close()
            self._parallel_pilot_receiver = None

    def _stop_ai_training_worker(self) -> None:
        """Stop the asynchronous model-training worker."""
        self._ai_training_running = False
        if self._ai_training_thread is not None:
            self._ai_training_thread.join(timeout=3.0)
            self._ai_training_thread = None

    # ------------------------------------------------------------------ #
    #  Warmup calibration â€” refine hardware pre-eq from live LTF
    # ------------------------------------------------------------------ #

    _CAL_MIN_PACKETS = 20  # minimum packets before computing calibration

    def _collect_calibration_ltf(self, data: Dict[str, Any]) -> None:
        """
        Accumulate packet-LTF observations during calibration warmup.

        Once enough packets are collected, compute the residual channel
        H_res from the post-pre-eq LTF data and refine the calibration:
          H_inv_new = H_inv_old * (1 / H_res)

        The updated calibration is saved to the npz file; the pre-eq block
        in the flowgraph detects the file change and reloads automatically.
        """
        import numpy as _np

        raw_flat = data.get("raw_symbols", [])
        sym_count = data.get("symbol_count", 0)
        if sym_count < 4 or len(raw_flat) != sym_count * 128:
            return

        raw_arr = _np.array(raw_flat, dtype=_np.float64)
        # Extract the two FFT repetitions inside this packet's one LTF field.
        ltf0 = raw_arr[0:128]
        ltf0 = ltf0[0::2] + 1j * ltf0[1::2]
        ltf1 = raw_arr[128:256]
        ltf1 = ltf1[0::2] + 1j * ltf1[1::2]
        ltf_avg = (ltf0 + ltf1) / 2.0

        if self._cal_ltf_sum is None:
            self._cal_ltf_sum = _np.zeros(64, dtype=_np.complex128)
        self._cal_ltf_sum += ltf_avg
        self._cal_ltf_count += 1

        if self._cal_ltf_count >= self._CAL_MIN_PACKETS:
            with self._ai_lock:
                self._calibration_paired_ber_baseline = len(
                    self._paired_ber_series
                )
            try:
                self._calibration_cutoff_packet_id = int(data.get("packet_id"))
            except (TypeError, ValueError):
                self._calibration_cutoff_packet_id = None
            self._compute_warmup_calibration()

    def _compute_warmup_calibration(self) -> None:
        """Compute refined calibration from accumulated LTF data and save."""
        import numpy as _np
        from ai.common.data_io import subcarrier_to_64, LONG_FRAME_SYMBOLS

        self._cal_done = True

        # Build LTF reference
        ltf_ref = _np.zeros(64, dtype=_np.complex128)
        for sc_idx, symbol in LONG_FRAME_SYMBOLS.items():
            ltf_ref[subcarrier_to_64[sc_idx]] = complex(symbol)
        active = _np.abs(ltf_ref) > 0.01

        # Average packet-LTF observations across warmup packets (post-pre-eq).
        rx_ltf = self._cal_ltf_sum / self._cal_ltf_count

        # Residual channel: H_res = RX_LTF / known_LTF
        H_res = _np.ones(64, dtype=_np.complex128)
        H_res[active] = rx_ltf[active] / ltf_ref[active]

        # Load current calibration, or bootstrap identity so warmup can
        # generate the very first hardware_channel.npz from scratch.
        cal_path = Path(__file__).resolve().parent.parent / "calibration" / "hardware_channel.npz"
        cal_path.parent.mkdir(parents=True, exist_ok=True)

        if not cal_path.exists():
            H_old = _np.ones(64, dtype=_np.complex128)
            H_inv_old = _np.ones(64, dtype=_np.complex128)
            log.info(
                "Warmup calibration: bootstrapping identity calibration at %s",
                cal_path,
            )
        else:
            try:
                cal_data = _np.load(cal_path)
                H_old = _np.asarray(
                    cal_data["H"], dtype=_np.complex128).copy()
                H_inv_old = _np.asarray(
                    cal_data["H_inv"], dtype=_np.complex128).copy()
                if H_old.shape != (64,) or H_inv_old.shape != (64,):
                    raise ValueError("calibration matrices must have shape (64,)")
                # Guard, DC, and unused bins must remain a pass-through rather
                # than inheriting legacy zero-filled calibration entries.
                H_old[~active] = 1.0 + 0.0j
                H_inv_old[~active] = 1.0 + 0.0j
            except Exception as exc:
                log.warning(
                    "Warmup calibration: failed to load existing calibration, "
                    "bootstrapping identity instead: %s",
                    exc,
                )
                H_old = _np.ones(64, dtype=_np.complex128)
                H_inv_old = _np.ones(64, dtype=_np.complex128)

        # Refine: H_inv_new = H_inv_old / H_res  (on active subcarriers)
        H_inv_new = H_inv_old.copy()
        nonzero = _np.abs(H_res) > 0.01
        H_inv_new[nonzero] = H_inv_old[nonzero] / H_res[nonzero]

        # Remove bulk phase from the refined H_inv
        active_nz = nonzero & active
        if _np.any(active_nz):
            unit_phasors = H_inv_new[active_nz] / _np.abs(H_inv_new[active_nz])
            bulk_phase = _np.angle(_np.sum(unit_phasors))
            H_inv_new[active_nz] *= _np.exp(-1j * bulk_phase)

        # Update H to reflect the full channel (H_old * H_res)
        H_new = H_old.copy()
        H_new[nonzero] = H_old[nonzero] * H_res[nonzero]

        # Save â€” the pre-eq block will detect the mtime change and reload
        _np.savez(cal_path, H=H_new, H_inv=H_inv_new)

        # Log summary
        H_res_active = H_res[active]
        res_mag = _np.abs(H_res_active)
        res_phase = _np.angle(H_res_active, deg=True)
        log.info(
            "Warmup calibration refined from %d packets: "
            "residual |H| [%.3f, %.3f] phase_std=%.1f deg",
            self._cal_ltf_count,
            res_mag.min(), res_mag.max(), res_phase.std(),
        )

        # Free accumulator memory
        self._cal_ltf_sum = None

    def _prefetch_parallel_packet(self) -> None:
        """Submit one FIFO lookahead before publishing the current result.

        Keep queue ownership until the normal worker reports this packet and
        calls task_done. Only the process lanes run ahead; parent state remains
        owned by the inference thread.
        """
        if self._ai_prefetched_data is not None:
            return
        try:
            data = self._ai_queue.get_nowait()
        except queue.Empty:
            return
        self._ai_prefetched_data = data
        if data.get("_ai_skip_inference", False):
            return
        future = Future()
        try:
            symbols = data.get("_paired_channel_symbols_64")
            if symbols is None:
                raw = self._deserialize_raw_symbols(data)
                if raw is None:
                    raise ValueError("Invalid lookahead packet symbols")
                symbols, overlay = self._ai_bridge.prepare_channel_symbols(raw)
                data["_paired_channel_symbols_64"] = symbols
                data["_paired_channel_overlay_active"] = overlay
            with self._ai_lock:
                classical = self._classical_results.get(data["packet_id"])
                loop_index = classical.get("loop_index") if classical else None
            truth = next((entry for entry in self._truth_ledger.entries
                          if entry.loop_index == loop_index), None) if self._truth_ledger else None
            snapshot = data.get("_ai_model_snapshot")
            data["_parallel_started_perf"] = time.perf_counter()
            future = self._parallel_pilot_receiver.submit_packet(
                int(data["packet_id"]),
                int(snapshot.generation if snapshot is not None else 0),
                symbols, self._signal_identity_from_data(data),
                bool(data.get("_paired_channel_overlay_active", False)),
                build_mac_frame(truth.payload_bytes) if truth is not None else None,
                iq_windows=data.get("_iq_windows"),
            )
        except Exception as exc:
            # Attribute a failed lookahead to its own packet, not the result
            # currently being published. The normal error path consumes it.
            future.set_exception(exc)
        data["_parallel_future"] = future

    def _process_ai_raw_packet(self, data, np, compute_ber_from_bits, extract_bits) -> None:
        """
        Process a raw post-FFT packet from the AI frame extractor.

        Runs on the dedicated inference thread. Deserializes raw symbols,
        runs L_SIG decode and DATA inference against a stable model snapshot,
        computes AI BER against truth, stores result keyed by packet_id.
        """
        if self._metrics_engine is None:
            return

        packet_id = data.get("packet_id")
        if packet_id is None:
            log.warning("AI raw packet missing packet_id, skipping")
            return

        symbols_64 = self._deserialize_raw_symbols(data)
        if symbols_64 is None:
            return

        # Resolve the exact packet identity before creating the visualization
        # cloud. This is display-only truth: it is never supplied to either
        # equalizer or hard slicer. Keying by loop_index supports schedules
        # containing different transmitted packets.
        heatmap_truth_symbols = None
        heatmap_truth_entry = None
        if self._truth_ledger is not None:
            with self._ai_lock:
                classical_identity = self._classical_results.get(packet_id)
                heatmap_loop_index = (
                    classical_identity.get("loop_index")
                    if classical_identity is not None else None
                )
            heatmap_truth_entry = next(
                (
                    entry for entry in self._truth_ledger.entries
                    if entry.loop_index == heatmap_loop_index
                ),
                None,
            )
            if heatmap_truth_entry is not None:
                heatmap_truth_symbols = list(heatmap_truth_entry.symbol_truth)

        # Training is handled by ai-training-worker on a private model. This
        # worker never waits for an LTF update and atomically sees only fully
        # published model snapshots from earlier packets.
        try:
            if self._parallel_pilot_receiver is not None:
                channel_symbols = data.get("_paired_channel_symbols_64")
                if channel_symbols is None:
                    channel_symbols, overlay_active = (
                        self._ai_bridge.prepare_channel_symbols(symbols_64)
                    )
                else:
                    overlay_active = bool(data.get(
                        "_paired_channel_overlay_active", False,
                    ))
                snapshot = data.get("_ai_model_snapshot")
                prefetched = data.pop("_parallel_future", None)
                parallel = prefetched.result(timeout=30.0) if prefetched is not None else self._parallel_pilot_receiver.process_packet(
                    int(packet_id),
                    int(snapshot.generation if snapshot is not None else 0),
                    channel_symbols, self._signal_identity_from_data(data),
                    overlay_active,
                    (build_mac_frame(heatmap_truth_entry.payload_bytes)
                     if heatmap_truth_entry is not None else None),
                    iq_windows=data.get("_iq_windows"),
                )
                self._prefetch_parallel_packet()
                ai_result = self._ai_bridge.accept_parallel_pilot_result(
                    parallel, channel_symbols, int(packet_id),
                    heatmap_truth_symbols,
                )
                self._parallel_pilot_packet_count += 1
                self._parallel_pilot_input_copy_ms += parallel.input_copy_ms
                self._parallel_pilot_join_ms += parallel.join_ms
                self._parallel_pilot_bong_service_ms += parallel.bong_service_ms
                self._parallel_pilot_sgd_service_ms += parallel.sgd_service_ms
            else:
                from cnn_live.bootstrap import prepare_bridge
                prepare_bridge(self._ai_bridge,data.get("_iq_windows"),self._signal_identity_from_data(data)[0])
                ai_result = self._ai_bridge.process_raw_packet(
                    symbols_64,
                    skip_training=True,
                    packet_id=packet_id,
                    signal_identity=self._signal_identity_from_data(data),
                    channel_symbols_64=data.get("_paired_channel_symbols_64"),
                    channel_overlay_active=data.get(
                        "_paired_channel_overlay_active"
                    ),
                    model_snapshot=data.get("_ai_model_snapshot"),
                    truth_symbols=heatmap_truth_symbols,
                    online_adaptation_enabled=self._ai_training_enabled,
                )
        except Exception as exc:
            log.error("AI bridge error: %s", exc)
            if self._parallel_pilot_receiver is not None:
                self._parallel_pilot_failure = (
                    f"packet {packet_id}: {type(exc).__name__}: {exc}"
                )
                log.exception("Parallel pilot worker failed; aborting scan")
                if (self._active_scan_type == "synthetic_noise"
                        and self._ber_scan_results is not None):
                    self._ber_scan_results["stop_reason"] = (
                        "parallel_pilot_worker_failed"
                    )
                    self._ber_scan_results["worker_failure_detail"] = (
                        self._parallel_pilot_failure
                    )
                    self._ber_scan_stop_event.set()
            return

        if ai_result is None:
            reason = (
                "processing_with_trusted_signal"
                if self._signal_identity_from_data(data) is not None
                else "l_sig_decode"
            )
            self._record_backend_rejection("ai", reason, packet_id)
            return

        self._record_synthetic_scan_timing(ai_result)
        if self._run_folder is not None and os.environ.get('WIFI_SAVE_REFINEMENT_INPUTS')=='1':
            from ai.common.refinement_capture import append_packet
            snap=data.get('_ai_model_snapshot')
            append_packet(self._run_folder,packet_id,snap.generation if snap is not None else 0,
                data['_paired_channel_symbols_64'],self._signal_identity_from_data(data),
                data.get('_paired_channel_overlay_active',False))
        if getattr(ai_result, "lsig_diagnostics", None) is not None and self._run_folder is not None:
            try:
                with (self._run_folder / "lsig_hypotheses.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"packet_id": packet_id,
                        "noise": data.get("_paired_noise_metadata", {}),
                        "sample_integrity": data.get("sample_integrity"),
                        "waveform_integrity": {key:data.get("channel_"+key) for key in
                            ("ppdu_complete","candidate_input_peak","candidate_output_peak")},
                        "ls": data.get("_lsig_diagnostic"),
                        **ai_result.lsig_diagnostics}) + "\n")
            except OSError as exc:
                log.warning("L-SIG diagnostic write failed: %s", exc)


        # Resolve the same transmitted codeword for every receiver method.
        if self._truth_ledger is None:
            return

        n_bpsc = ai_result.n_bpsc
        # Reuse the identity selected from LS decisions so LS, BONG, and CNN
        # are always scored against exactly the same transmitted codeword.
        with self._ai_lock:
            classical_identity = self._classical_results.get(packet_id)
            loop_index = (
                classical_identity.get("loop_index")
                if classical_identity is not None else None
            )
        truth_entry = next(
            (
                entry for entry in self._truth_ledger.entries
                if entry.loop_index == loop_index
            ),
            None,
        )

        if truth_entry is None:
            log.debug("AI: no LS-resolved truth entry pid=%d", packet_id)
            return

        truth_bits = extract_bits(truth_entry.coded_bit_truth, n_bpsc)
        ai_bits = extract_bits(ai_result.ai_hard_bytes, n_bpsc)
        original_cnn_bits = extract_bits(
            ai_result.original_cnn_hard_bytes, n_bpsc
        )
        ltf_only_bits = (
            extract_bits(ai_result.ltf_only_hard_bytes, n_bpsc)
            if ai_result.ltf_only_hard_bytes is not None else None
        )
        pilot_shadow_bits = {
            str(strength): extract_bits(hard_bytes, n_bpsc)
            for strength, hard_bytes in (
                ai_result.pilot_phase_shadow_hard_bytes or {}
            ).items()
        }

        if (len(ai_bits) != len(truth_bits)
                or len(original_cnn_bits) != len(truth_bits)
                or (ltf_only_bits is not None
                    and len(ltf_only_bits) != len(truth_bits))
                or any(
                    len(bits) != len(truth_bits)
                    for bits in pilot_shadow_bits.values()
                )):
            log.debug(
                "AI: length mismatch adapted=%d original=%d ltf_only=%s "
                "truth=%d pid=%d",
                len(ai_bits), len(original_cnn_bits),
                None if ltf_only_bits is None else len(ltf_only_bits),
                len(truth_bits), packet_id,
            )
            return

        ber, n_errors, n_total = compute_ber_from_bits(ai_bits, truth_bits)
        original_ber, original_errors, original_total = compute_ber_from_bits(
            original_cnn_bits, truth_bits
        )
        if ltf_only_bits is not None:
            ltf_only_ber, ltf_only_errors, ltf_only_total = (
                compute_ber_from_bits(ltf_only_bits, truth_bits)
            )
            ltf_only_plane_errors, ltf_only_plane_totals = (
                _interleaved_bit_plane_counts(
                    ltf_only_bits, truth_bits, n_bpsc,
                )
            )
        else:
            ltf_only_ber = None
            ltf_only_errors = ltf_only_total = None
            ltf_only_plane_errors = ltf_only_plane_totals = None
        pilot_phase_shadow = {}
        for strength, bits in pilot_shadow_bits.items():
            shadow_ber, shadow_errors, shadow_total = compute_ber_from_bits(
                bits, truth_bits,
            )
            shadow_plane_errors, shadow_plane_totals = (
                _interleaved_bit_plane_counts(bits, truth_bits, n_bpsc)
            )
            pilot_phase_shadow[strength] = {
                "ber": shadow_ber,
                "n_errors": shadow_errors,
                "n_total": shadow_total,
                "bit_plane_errors": shadow_plane_errors,
                "bit_plane_totals": shadow_plane_totals,
            }
        frame_bers = self._per_frame_bers(ai_bits, truth_bits, n_bpsc)
        original_frame_bers = self._per_frame_bers(
            original_cnn_bits, truth_bits, n_bpsc,
        )
        observed_bong_ber, observed_bong_errors = ber, n_errors
        observed_sgd_ber, observed_sgd_errors = original_ber, original_errors
        ber, n_errors, n_total, frame_bers = _score_lsig_erasure(
            ber, n_errors, n_total, frame_bers,
            ai_result.bong_lsig_valid is not False,
        )
        original_ber, original_errors, original_total, original_frame_bers = (
            _score_lsig_erasure(
                original_ber, original_errors, original_total,
                original_frame_bers, ai_result.sgd_lsig_valid is not False,
            )
        )
        plane_errors, plane_totals = _interleaved_bit_plane_counts(
            ai_bits, truth_bits, n_bpsc,
        )
        if ai_result.bong_lsig_valid is False:
            plane_errors = list(plane_totals)
        expected_psdu = build_mac_frame(truth_entry.payload_bytes)
        if self._parallel_pilot_receiver is not None:
            if parallel.bong_fec is None or parallel.sgd_fec is None:
                raise RuntimeError(
                    f"Parallel pilot FEC missing for packet {packet_id}"
                )
            ai_fec = parallel.bong_fec
            original_cnn_fec = parallel.sgd_fec
            bong_fec_done_perf = parallel.bong_done_perf
            bong_fec_done_wall = parallel.bong_done_wall
            sgd_fec_done_perf = parallel.sgd_done_perf
            sgd_fec_done_wall = parallel.sgd_done_wall
        else:
            ai_fec = _fec_decode_summary(
                ai_result.ai_hard_bytes,
                ai_result.encoding,
                ai_result.frame_bytes,
                expected_psdu,
                ai_result.ai_soft_bits,
            )
            if ai_result.bong_lsig_valid is False:
                _apply_lsig_fec_erasure(ai_fec)
            ai_fec["l_sig_identity"] = ai_result.bong_lsig_identity
            ai_fec["l_sig_valid"] = ai_result.bong_lsig_valid
            bong_fec_done_perf = time.perf_counter()
            bong_fec_done_wall = time.time()
            original_cnn_fec = _fec_decode_summary(
                ai_result.original_cnn_hard_bytes,
                ai_result.encoding,
                ai_result.frame_bytes,
                expected_psdu,
                ai_result.original_cnn_soft_bits,
            )
            if ai_result.sgd_lsig_valid is False:
                _apply_lsig_fec_erasure(original_cnn_fec)
            original_cnn_fec["l_sig_identity"] = ai_result.sgd_lsig_identity
            original_cnn_fec["l_sig_valid"] = ai_result.sgd_lsig_valid
            sgd_fec_done_perf = time.perf_counter()
            sgd_fec_done_wall = time.time()
        ltf_only_fec = parallel.ltf_only_fec if self._parallel_pilot_receiver is not None else (
            _fec_decode_summary(
                ai_result.ltf_only_hard_bytes,
                ai_result.encoding,
                ai_result.frame_bytes,
                expected_psdu,
                ai_result.ltf_only_soft_bits,
            )
            if ai_result.ltf_only_hard_bytes is not None else None
        )

        # Classical decisions were recorded synchronously before this packet
        # entered the AI queue. Decode them here to keep FEC off the ingest path.
        with self._ai_lock:
            classical_pending = self._classical_results.get(packet_id)
            classical_fec_input = dict(classical_pending) if classical_pending else None
        classical_fec = None
        ls_fec_done_perf = None
        ls_fec_done_wall = None
        ls_fec_source = None
        ls_fec_join_wait_ms = 0.0
        ls_fec_service_ms = None
        if classical_fec_input is not None:
            ls_future = data.get("_ls_fec_future")
            if ls_future is not None:
                try:
                    ls_join_started = time.perf_counter()
                    (completed_id, classical_fec, ls_fec_done_perf,
                     ls_fec_done_wall, ls_fec_service_ms) = ls_future.result(timeout=0.25)
                    ls_fec_join_wait_ms = (
                        time.perf_counter() - ls_join_started
                    ) * 1000.0
                    if completed_id != packet_id:
                        raise ValueError("LS FEC packet ID differs from AI packet ID")
                    ls_fec_source = "process"
                    self._ls_fec_parallel_count += 1
                except TimeoutError:
                    log.warning("LS FEC worker timed out for packet %s; decoding locally", packet_id)
                    classical_fec = None
                    ls_future.cancel()
                except Exception:
                    log.exception("LS FEC worker failed for packet %s; decoding locally", packet_id)
                    classical_fec = None
                    ls_future.cancel()
            if classical_fec is None:
                (_, classical_fec, ls_fec_done_perf,
                 ls_fec_done_wall, ls_fec_service_ms) = _ls_fec_job(
                    packet_id, bytes(classical_fec_input["hard_decisions"]),
                    classical_fec_input["encoding"],
                    classical_fec_input["frame_bytes"],
                    classical_fec_input["expected_psdu"],
                    classical_fec_input["l_sig_valid"],
                    classical_fec_input.get("l_sig_identity"),
                    classical_fec_input.get("soft_bits"),classical_fec_input.get("gain_soft"),classical_fec_input.get("control_log_file"),
                )
                ls_fec_source = "local_fallback"
                self._ls_fec_local_fallback_count += 1
        # The LS header can fail while the independently decoded BONG/SGD
        # headers succeed. Keep that packet in the RF-slot ledger with an
        # explicit LS failure; no payload FEC was attempted for this lane.
        ls_fec_for_ledger = classical_fec
        if ls_fec_for_ledger is None and not data.get("_raw_l_sig_validated", False):
            ls_fec_for_ledger = {
                "decode_success": False,
                "l_sig_identity": None,
                "l_sig_valid": False,
                "data_decoder": "soft",
                "fec_attempted": False,
                "post_viterbi_bit_errors": int(ai_result.frame_bytes)*8,
                "post_viterbi_total_bits": int(ai_result.frame_bytes)*8,
            }
            if self._run_folder is not None:
                with (self._run_folder/"ls_gain_control.jsonl").open("a",encoding="utf8") as stream:
                    stream.write(json.dumps(dict(packet_id=packet_id,fec=ls_fec_for_ledger))+"\n")
            ls_fec_done_perf = data.get("_ls_header_done_perf_s")
            ls_fec_done_wall = data.get("_ls_header_done_wall_s")
        branch_host_ms = self._record_branch_host_timing(
            data.get("_host_ingest_started_perf_s"),
            {"ls": ls_fec_done_perf, "bong": bong_fec_done_perf,
             "sgd": sgd_fec_done_perf},
        )
        if self._run_folder is not None:
            if os.environ.get('WIFI_SAVE_DATA_DECODER_EVIDENCE') == '1':
                decoder_evidence = {
                    'packet_id': packet_id, 'encoding': ai_result.encoding,
                    'frame_bytes': ai_result.frame_bytes, 'data_decoder': data_decoder_mode(),
                    'methods': {
                        name: {'hard_decisions': list(hard) if hard is not None else [],
                               'decode_success': bool(fec and fec.get('decode_success')),
                               'l_sig_valid': fec.get('l_sig_valid') if fec else False}
                        for name, hard, fec in (
                            ('LS', classical_fec_input.get('hard_decisions') if classical_fec_input else None, classical_fec),
                            ('BONG', ai_result.ai_hard_bytes, ai_fec),
                            ('SGD', ai_result.original_cnn_hard_bytes, original_cnn_fec))}}
                with (self._run_folder/'data_decoder_evidence.jsonl').open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps(decoder_evidence)+'\n')
            # RX STF is the earliest packet timestamp shared by all three
            # branches. The SDR does not provide a per-packet RF TX timestamp.
            stf_wall = data.get("stf_timestamp_s")
            enqueue_perf = data.get("_ai_inference_enqueue_perf_s")
            worker_perf = self._ai_worker_started_perf

            def elapsed_ms(start, end):
                return None if start is None or end is None else max(
                    0.0, (float(end) - float(start)) * 1000.0
                )

            fec_timing = {
                "lsig_packet_policy": scoring_policy(),
                "packet_id": packet_id,
                "rx_frame_seq": data.get("rx_frame_seq"),
                "frame_bytes": ai_result.frame_bytes,
                "n_data_symbols": ai_result.n_data_symbols,
                "rx_stf_timestamp_s": stf_wall,
                "tx_rf_timestamp_s": None,
                "rx_start_seq": data.get("rx_start_seq"),
                "edge_stream_id": data.get("edge_stream_id"),
                "edge_packet_seq": data.get("edge_packet_seq"),
                "edge_candidate_ordinal": data.get("edge_candidate_ordinal"),
                "edge_adc_sample_index": data.get("edge_adc_sample_index"),
                "edge_stf_offset": data.get("edge_stf_offset"),
                "timestamp_scope": ("Host IQ receipt to branch FEC; RF/ARM acquisition and prior transport excluded" if data.get("arm_lsig_gate_passed") else "RX STF detection to branch FEC; RF TX start unavailable"),
                "arm_frontend": data.get("arm_frontend"),
                "host_ingest_started_perf_s": data.get("_host_ingest_started_perf_s"),
                "host_timing_scope": (
                    "Raw-packet host ingest to branch FEC completion; "
                    "header rejection ends at header decision; excludes RF acquisition"
                ),
                "queue_wait_ms": elapsed_ms(enqueue_perf, worker_perf),
                "ls_fec_source": ls_fec_source,
                "ls_fec_join_wait_ms": ls_fec_join_wait_ms,
                "ls_fec_service_ms": ls_fec_service_ms,
                "ls_equalizer_timing": data.get('_ls_equalizer_timing'),
                "pilot_bong_service_ms": (
                    parallel.bong_service_ms
                    if self._parallel_pilot_receiver is not None else None
                ),
                "pilot_sgd_service_ms": (
                    parallel.sgd_service_ms
                    if self._parallel_pilot_receiver is not None else None
                ),
                "pilot_shared_input_copy_ms": (
                    parallel.input_copy_ms
                    if self._parallel_pilot_receiver is not None else None
                ),
                "pilot_join_ms": (
                    parallel.join_ms
                    if self._parallel_pilot_receiver is not None else None
                ),
                "methods": {
                    name: {
                        "fec_completed_timestamp_s": wall,
                        "host_ingest_to_fec_ms": branch_host_ms.get(
                            "ls" if name == "LS" else "bong" if name == "BONG" else "sgd"
                        ),
                        "completion_kind": (
                            "header_rejection" if name == "LS" and classical_fec is None
                            else "fec"
                        ),
                        "rx_stf_to_fec_ms": None if data.get("arm_lsig_gate_passed") else elapsed_ms(stf_wall, wall),
                        "host_fft_receipt_to_fec_ms": elapsed_ms(stf_wall,wall) if data.get("arm_lsig_gate_passed") else None,
                        "queue_to_fec_ms": elapsed_ms(enqueue_perf, perf),
                        "worker_to_fec_ms": elapsed_ms(worker_perf, perf),
                        "decode_success": bool(result["decode_success"]),
                        "post_viterbi_bit_errors": result.get("post_viterbi_bit_errors"),
                        "post_viterbi_total_bits": result.get("post_viterbi_total_bits"),
                        "data_decoder": result.get("data_decoder", "soft"),
                        "l_sig_identity": result.get("l_sig_identity"),
                        "l_sig_valid": result.get("l_sig_valid"),
                    }
                    for name, perf, wall, result in (
                        ("BONG", bong_fec_done_perf, bong_fec_done_wall, ai_fec),
                        (
                            "one_step_SGD" if ai_result.cnn_comparison_mode == "pilot_sgd"
                            else "frozen_CNN",
                            sgd_fec_done_perf, sgd_fec_done_wall, original_cnn_fec,
                        ),
                        ("LS", ls_fec_done_perf, ls_fec_done_wall, ls_fec_for_ledger),
                    ) if result is not None
                },
            }
            try:
                with (self._run_folder / "fec_timing.jsonl").open(
                    "a", encoding="utf-8"
                ) as stream:
                    stream.write(json.dumps(fec_timing, separators=(",", ":")) + "\n")
            except OSError:
                log.exception("Could not persist per-branch FEC timing")

        if not self._ai_training_suppressed:
            self._ai_bridge.report_decode_outcome(
                update_index=int(ai_result.inference_model_update_index),
                bong_success=bool(ai_fec["decode_success"]),
                ls_success=bool(
                    classical_fec is not None
                    and classical_fec["decode_success"]
                ),
                cnn_success=bool(original_cnn_fec["decode_success"]),
            )

        with self._ai_lock:
            paired_for_display = (
                classical_fec is not None
                and classical_fec_input is not None
                and packet_id in self._classical_results
            )
            if paired_for_display:
                self._classical_results[packet_id].update(classical_fec)
            self._ai_results[packet_id] = {
                "ber": ber, "n_errors": n_errors, "n_total": n_total,
                "bong_l_sig_valid": ai_result.bong_lsig_valid,
                "sgd_l_sig_valid": ai_result.sgd_lsig_valid,
                "observed_bong_pre_viterbi_ber": observed_bong_ber,
                "observed_bong_pre_viterbi_bit_errors": observed_bong_errors,
                "observed_sgd_pre_viterbi_ber": observed_sgd_ber,
                "observed_sgd_pre_viterbi_bit_errors": observed_sgd_errors,
                "original_cnn_frame_bers": original_frame_bers,
                "ber_scoring_policy": "lsig_packet_erasure",
                "inference_model_update_index": (
                    ai_result.inference_model_update_index
                ),
                "inference_training_packet_id": (
                    ai_result.inference_training_packet_id
                ),
                "original_cnn_ber": original_ber,
                "original_cnn_n_errors": original_errors,
                "original_cnn_n_total": original_total,
                "ltf_only_ber": ltf_only_ber,
                "ltf_only_n_errors": ltf_only_errors,
                "ltf_only_n_total": ltf_only_total,
                "ltf_only_bit_plane_errors": ltf_only_plane_errors,
                "ltf_only_bit_plane_totals": ltf_only_plane_totals,
                "ltf_only_block_error": (
                    int(ltf_only_fec["block_error"])
                    if ltf_only_fec is not None else None
                ),
                "ltf_only_decode_success": (
                    bool(ltf_only_fec["decode_success"])
                    if ltf_only_fec is not None else None
                ),
                "ltf_only_viterbi_path_metric": (
                    ltf_only_fec["viterbi_path_metric"]
                    if ltf_only_fec is not None else None
                ),
                "ltf_only_post_viterbi_bit_errors": (
                    ltf_only_fec["post_viterbi_bit_errors"]
                    if ltf_only_fec is not None else None
                ),
                "ltf_only_post_viterbi_total_bits": (
                    ltf_only_fec["post_viterbi_total_bits"]
                    if ltf_only_fec is not None else None
                ),
                "pilot_phase_shadow": pilot_phase_shadow,
                "pilot_phase_strengths": ai_result.pilot_phase_strengths or [],
                "pilot_phase_confidences": (
                    ai_result.pilot_phase_confidences or []
                ),
                "pilot_residual_target_norms": (
                    ai_result.pilot_residual_target_norms or []
                ),
                "pilot_optimizer_learning": (
                    ai_result.pilot_optimizer_learning or {}
                ),

                "bong_sgd_pre_slicer_rms_delta_per_symbol": (
                    ai_result.bong_sgd_pre_slicer_rms_delta_per_symbol or []
                ),
                "bong_sgd_pre_slicer_max_delta_per_symbol": (
                    ai_result.bong_sgd_pre_slicer_max_delta_per_symbol or []
                ),
                "bong_sgd_hard_bit_disagreements_per_symbol": (
                    ai_result.bong_sgd_hard_bit_disagreements_per_symbol or []
                ),
                "bong_sgd_hard_bits_compared_per_symbol": (
                    ai_result.bong_sgd_hard_bits_compared_per_symbol or []
                ),
                "ltf_packet_local_16qam": ai_result.ltf_packet_local_16qam,
                "ltf_inverse_residual_strength": (
                    ai_result.ltf_inverse_residual_strength
                ),
                "ltf_inverse_residual_proposed_strength": (
                    ai_result.ltf_inverse_residual_proposed_strength
                ),
                "ltf_inverse_residual_accepted": (
                    ai_result.ltf_inverse_residual_accepted
                ),
                "ltf_inverse_base_validation_loss": (
                    ai_result.ltf_inverse_base_validation_loss
                ),
                "ltf_inverse_candidate_validation_loss": (
                    ai_result.ltf_inverse_candidate_validation_loss
                ),
                "ltf_inverse_validation_loss": (
                    ai_result.ltf_inverse_validation_loss
                ),
                "original_cnn_block_error": int(
                    original_cnn_fec["block_error"]
                ),
                "original_cnn_decode_success": bool(
                    original_cnn_fec["decode_success"]
                ),
                "original_cnn_viterbi_path_metric": (
                    original_cnn_fec["viterbi_path_metric"]
                ),
                "original_cnn_post_viterbi_bit_errors": (
                    original_cnn_fec["post_viterbi_bit_errors"]
                ),
                "original_cnn_post_viterbi_total_bits": (
                    original_cnn_fec["post_viterbi_total_bits"]
                ),
                **ai_fec,
                "channel_block_index": data.get("channel_block_index"),
                "channel_packet_index": data.get("channel_packet_index"),
                "channel_packet_in_block": data.get("channel_packet_in_block"),
                "channel_index_basis": data.get("channel_index_basis"),
                "channel_config_revision_ns": data.get(
                    "channel_config_revision_ns"
                ),
                "channel_requested_evm_pct": data.get(
                    "channel_requested_evm_pct"
                ),
                "channel_measured_evm_pct": data.get(
                    "channel_measured_evm_pct"
                ),
            }
            self._ai_last_inference_model_update_index = (
                ai_result.inference_model_update_index
            )
            self._ai_last_inference_training_packet_id = (
                ai_result.inference_training_packet_id
            )
            self._store_frame_bers(self._ai_frame_bers, packet_id, frame_bers)
            self._ai_total_errors += n_errors
            self._ai_total_bits += n_total
            self._original_cnn_total_errors += original_errors
            self._original_cnn_total_bits += original_total
            self._ai_packets_processed += 1
            if self._ai_bit_plane_n_bpsc != n_bpsc:
                self._ai_bit_plane_n_bpsc = n_bpsc
                self._ai_bit_plane_errors = [0] * n_bpsc
                self._ai_bit_plane_totals = [0] * n_bpsc
            self._ai_bit_plane_errors = [
                total + packet
                for total, packet in zip(
                    self._ai_bit_plane_errors, plane_errors,
                )
            ]
            self._ai_bit_plane_totals = [
                total + packet
                for total, packet in zip(
                    self._ai_bit_plane_totals, plane_totals,
                )
            ]
            processed_count = self._ai_packets_processed
            cumulative_plane_errors = list(self._ai_bit_plane_errors)
            cumulative_plane_totals = list(self._ai_bit_plane_totals)
            if packet_id > self._max_ai_pid:
                self._max_ai_pid = packet_id
            if paired_for_display:
                self._record_latest_decode_comparison(
                    packet_id,
                    self._classical_results[packet_id],
                    self._ai_results[packet_id],
                )
            self._try_pair_and_prune(packet_id)

        self._update_packet_timing(
            packet_id,
            ai_inference_ms=float(ai_result.inference_ms),
            backend_update_timestamp_s=time.time(),
            backend_update_perf_s=time.perf_counter(),
        )
        # One sample per completed, FEC-decoded packet. Service starts when
        # the AI worker takes the packet; latency also includes its queue wait.
        # Both end after the packet's decode result has been stored above.
        completed_perf = time.perf_counter()
        worker_started = self._ai_worker_started_perf
        enqueued = data.get("_ai_inference_enqueue_perf_s")
        with self._packet_decode_timing_lock:
            if worker_started is not None:
                self._packet_service_samples_ms.append(
                    max(0.0, (completed_perf - worker_started) * 1000.0)
                )
            if enqueued is not None:
                self._packet_latency_samples_ms.append(
                    max(0.0, (completed_perf - float(enqueued)) * 1000.0)
                )
            self._packet_last_airtime_us = (
                20.0 + 4.0 * float(ai_result.n_data_symbols or 0)
            )
        log.info(
            "AI BER: adapted=%.6f original=%.6f ltf_only=%s (%d bits) "
            "pid=%d loop=%d "
            "inference=%.1fms bong_update=%d trained_by_pid=%s",
            ber, original_ber,
            "n/a" if ltf_only_ber is None else f"{ltf_only_ber:.6f}",
            n_total, packet_id, loop_index,
            ai_result.inference_ms,
            ai_result.inference_model_update_index,
            ai_result.inference_training_packet_id,
        )
        log.info(
            "AI-DECODE pid=%d success=%s crc=%s pre=%d/%d path=%s post=%s/%s "
            "message=%s",
            packet_id,
            ai_fec["decode_success"],
            ai_fec["crc_ok"],
            n_errors,
            n_total,
            ai_fec["viterbi_path_metric"],
            ai_fec["post_viterbi_bit_errors"],
            ai_fec["post_viterbi_total_bits"],
            ai_fec["decoded_payload_text"] or "<decode failed>",
        )
        if classical_fec is not None:
            log.info(
                "PAIRED-DECODE pid=%d tx=%s "
                "LS(success=%s crc=%s pre=%d/%d post=%s/%s) "
                "BONG(success=%s crc=%s pre=%d/%d post=%s/%s) "
                "CNN(success=%s crc=%s pre=%d/%d post=%s/%s)",
                packet_id,
                truth_entry.packet_id,
                classical_fec["decode_success"],
                classical_fec["crc_ok"],
                classical_fec_input["n_errors"],
                classical_fec_input["n_total"],
                classical_fec["post_viterbi_bit_errors"],
                classical_fec["post_viterbi_total_bits"],
                ai_fec["decode_success"],
                ai_fec["crc_ok"],
                n_errors,
                n_total,
                ai_fec["post_viterbi_bit_errors"],
                ai_fec["post_viterbi_total_bits"],
                original_cnn_fec["decode_success"],
                original_cnn_fec["crc_ok"],
                original_errors,
                original_total,
                original_cnn_fec["post_viterbi_bit_errors"],
                original_cnn_fec["post_viterbi_total_bits"],
            )
            if ai_result.bong_sgd_pre_slicer_rms_delta_per_symbol:
                rms_values = ai_result.bong_sgd_pre_slicer_rms_delta_per_symbol
                target_norms = ai_result.pilot_residual_target_norms or []
                max_values = (
                    ai_result.bong_sgd_pre_slicer_max_delta_per_symbol or []
                )
                disagreement_bits = sum(
                    ai_result.bong_sgd_hard_bit_disagreements_per_symbol or []
                )
                compared_bits = sum(
                    ai_result.bong_sgd_hard_bits_compared_per_symbol or []
                )
                log.info(
                    "OPTIMIZER-DIFF pid=%d symbols=%d pre_slicer_rms=%.9g "
                    "pre_slicer_max=%.9g hard_disagree=%d/%d rate=%.9g "
                    "target_norm_mean=%.9g target_norm_max=%.9g",
                    packet_id,
                    len(rms_values),
                    math.sqrt(sum(value * value for value in rms_values)
                              / len(rms_values)),
                    max(max_values) if max_values else 0.0,
                    disagreement_bits,
                    compared_bits,
                    disagreement_bits / compared_bits if compared_bits else 0.0,
                    sum(target_norms) / len(target_norms) if target_norms else 0.0,
                    max(target_norms) if target_norms else 0.0,
                )
                learning = ai_result.pilot_optimizer_learning or {}
                bong_before = learning.get("bong_loss_before", [])
                bong_after = learning.get("bong_loss_after", [])
                sgd_before = learning.get("sgd_loss_before", [])
                sgd_after = learning.get("sgd_loss_after", [])
                if bong_before and sgd_before:
                    log.info(
                        "OPTIMIZER-LEARNING pid=%d "
                        "BONG(loss=%.9g->%.9g reduction=%.6f accepted=%.3f "
                        "pred_norm=%.9g->%.9g) "
                        "SGD(loss=%.9g->%.9g reduction=%.6f accepted=%.3f "
                        "pred_norm=%.9g->%.9g)",
                        packet_id,
                        sum(bong_before) / len(bong_before),
                        sum(bong_after) / len(bong_after),
                        1.0 - sum(bong_after) / sum(bong_before)
                        if sum(bong_before) > 0.0 else 0.0,
                        sum(learning["bong_step_accepted"])
                        / len(learning["bong_step_accepted"]),
                        sum(learning["bong_prediction_norm_before"])
                        / len(learning["bong_prediction_norm_before"]),
                        sum(learning["bong_prediction_norm_after"])
                        / len(learning["bong_prediction_norm_after"]),
                        sum(sgd_before) / len(sgd_before),
                        sum(sgd_after) / len(sgd_after),
                        1.0 - sum(sgd_after) / sum(sgd_before)
                        if sum(sgd_before) > 0.0 else 0.0,
                        sum(learning["sgd_step_accepted"])
                        / len(learning["sgd_step_accepted"]),
                        sum(learning["sgd_prediction_norm_before"])
                        / len(learning["sgd_prediction_norm_before"]),
                        sum(learning["sgd_prediction_norm_after"])
                        / len(learning["sgd_prediction_norm_after"]),
                    )
        if processed_count <= 5 or processed_count % 20 == 0:
            plane_summary = ", ".join(
                f"b{plane}={errors / total if total else 0.0:.6f}"
                f" ({errors}/{total})"
                for plane, (errors, total) in enumerate(zip(
                    cumulative_plane_errors, cumulative_plane_totals,
                ))
            )
            log.info(
                "AI bit-plane BER cumulative (LSB-first): %s",
                plane_summary,
            )
        self._append_statistics_to_txrx_log(ai_result)

    def _record_latest_decode_comparison(
        self,
        packet_id: int,
        classical_result: Dict[str, Any],
        ai_result: Dict[str, Any],
    ) -> None:
        """Store one paired post-overlay decode result for the payload panel.

        The caller holds ``_ai_lock``. Both result dictionaries are the same
        classical/AI decisions consumed by the paired BER and BLER graphs.
        """
        classical_result, ai_result, _ = score_paired_packet(
            classical_result, ai_result, scoring_policy()
        )
        self._latest_comparison_packet_id = int(packet_id)
        self._latest_classical_decoded_payload_text = str(
            classical_result.get("decoded_payload_text", "") or ""
        )
        self._latest_classical_decode_success = bool(
            classical_result.get("decode_success", False)
        )
        self._latest_classical_pre_viterbi_errors = int(
            classical_result["n_errors"]
        )
        self._latest_classical_pre_viterbi_total_bits = int(
            classical_result["n_total"]
        )
        self._latest_classical_viterbi_path_metric = (
            classical_result.get("viterbi_path_metric")
        )
        self._latest_classical_post_viterbi_errors = (
            classical_result.get("post_viterbi_bit_errors")
        )
        self._latest_classical_post_viterbi_total_bits = (
            classical_result.get("post_viterbi_total_bits")
        )
        self._latest_ai_decoded_payload_text = str(
            ai_result.get("decoded_payload_text", "") or ""
        )
        self._latest_ai_decode_success = bool(
            ai_result.get("decode_success", False)
        )
        self._latest_ai_pre_viterbi_errors = int(ai_result["n_errors"])
        self._latest_ai_pre_viterbi_total_bits = int(ai_result["n_total"])
        self._latest_ai_viterbi_path_metric = ai_result.get(
            "viterbi_path_metric"
        )
        self._latest_ai_post_viterbi_errors = ai_result.get(
            "post_viterbi_bit_errors"
        )
        self._latest_ai_post_viterbi_total_bits = ai_result.get(
            "post_viterbi_total_bits"
        )
        self._latest_original_cnn_decode_success = ai_result.get(
            "original_cnn_decode_success"
        )
        self._latest_original_cnn_pre_viterbi_errors = int(
            ai_result.get("original_cnn_n_errors", 0)
        )
        self._latest_original_cnn_pre_viterbi_total_bits = int(
            ai_result.get("original_cnn_n_total", 0)
        )
        self._latest_original_cnn_viterbi_path_metric = ai_result.get(
            "original_cnn_viterbi_path_metric"
        )
        self._latest_original_cnn_post_viterbi_errors = ai_result.get(
            "original_cnn_post_viterbi_bit_errors"
        )
        self._latest_original_cnn_post_viterbi_total_bits = ai_result.get(
            "original_cnn_post_viterbi_total_bits"
        )

    def _try_pair_and_prune(self, packet_id: int) -> None:
        """
        If both classical and AI results exist for packet_id, emit a paired
        BER point.  Then prune stale unmatched entries.

        MUST be called with self._ai_lock held.
        """
        if packet_id in self._classical_results and packet_id in self._ai_results:
            c = self._classical_results.pop(packet_id)
            a = self._ai_results.pop(packet_id)
            raw_c, raw_a = c, a
            c, a, joint_lsig_erasure = score_paired_packet(c, a, scoring_policy())
            if joint_lsig_erasure:
                # Ingest already counted the raw DATA decisions. Replace that
                # contribution so GUI cumulative BER agrees with paired curves.
                self._classical_total_errors += c.get("n_errors", 0) - raw_c.get("n_errors", 0)
                self._ai_total_errors += a.get("n_errors", 0) - raw_a.get("n_errors", 0)
                self._original_cnn_total_errors += (
                    a.get("original_cnn_n_errors", 0) - raw_a.get("original_cnn_n_errors", 0)
                )
                self._classical_frame_bers[packet_id] = [
                    0.5 for _ in self._classical_frame_bers.get(packet_id, [])
                ]
                self._ai_frame_bers[packet_id] = [
                    0.5 for _ in self._ai_frame_bers.get(packet_id, [])
                ]

            self._paired_index += 1
            self._paired_count += 1
            classical_ber = _post_viterbi_ber(c)
            ai_ber = _post_viterbi_ber(a)
            original_cnn_ber = _post_viterbi_ber(
                a,
                error_key="original_cnn_post_viterbi_bit_errors",
                total_key="original_cnn_post_viterbi_total_bits",
                fallback_key="original_cnn_ber",
            )
            classical_snr_ber = _post_viterbi_ber(
                c, error_key="n_errors", total_key="n_total", fallback_key="ber"
            )
            ai_snr_ber = _post_viterbi_ber(
                a, error_key="n_errors", total_key="n_total", fallback_key="ber"
            )
            original_cnn_snr_ber = _post_viterbi_ber(
                a,
                error_key="original_cnn_n_errors",
                total_key="original_cnn_n_total",
                fallback_key="original_cnn_ber",
            )
            ber_point = (
                self._paired_index, classical_ber, ai_ber, packet_id,
            )
            if "original_cnn_ber" in a:
                ber_point += (original_cnn_ber,)
            if "frame_bytes" in c:
                if len(ber_point) == 4:
                    ber_point += (ai_ber,)
                ber_point += (int(c["frame_bytes"]),)
            self._paired_scan_metadata[int(packet_id)] = {
                "current_snr_db": c.get("current_snr_db"),
                "effective_snr_db": c.get("effective_snr_db"),
                "stf_timestamp_s": c.get("stf_timestamp_s"),
                "stf_perf_s": c.get("stf_perf_s"),
                "rx_start_seq": c.get("rx_start_seq"),
                "edge_stream_id": c.get("edge_stream_id"),
                "edge_packet_seq": c.get("edge_packet_seq"),
                "edge_candidate_ordinal": c.get("edge_candidate_ordinal"),
                "edge_adc_sample_index": c.get("edge_adc_sample_index"),
                "edge_stf_offset": c.get("edge_stf_offset"),
                "channel_block_index": c.get("channel_block_index"),
                "channel_packet_index": c.get("channel_packet_index"),
                "channel_packet_in_block": c.get("channel_packet_in_block"),
                "channel_index_basis": c.get("channel_index_basis"),
                "channel_config_revision_ns": c.get(
                    "channel_config_revision_ns"
                ),
                "channel_requested_evm_pct": c.get(
                    "channel_requested_evm_pct"
                ),
                "channel_measured_evm_pct": c.get(
                    "channel_measured_evm_pct"
                ),
                "channel_ppdu_output_rms_ratio": c.get(
                    "channel_ppdu_output_rms_ratio"
                ),
                "loop_index": c.get("loop_index"),
                "tx_packet_id": c.get("tx_packet_id"),
                "classical_l_sig_valid": c.get("l_sig_valid"),
                "bong_l_sig_valid": a.get("bong_l_sig_valid"),
                "sgd_l_sig_valid": a.get("sgd_l_sig_valid"),
                "ber_scoring_policy": (
                    JOINT_POLICY if scoring_policy() == JOINT_POLICY else "lsig_packet_erasure"
                ),
                "joint_lsig_erasure": joint_lsig_erasure,
                "classical_observed_pre_viterbi_ber": c.get(
                    "observed_pre_viterbi_ber"
                ),
                "bong_observed_pre_viterbi_ber": a.get(
                    "observed_bong_pre_viterbi_ber"
                ),
                "sgd_observed_pre_viterbi_ber": a.get(
                    "observed_sgd_pre_viterbi_ber"
                ),
                "sgd_data_frame_bers": a.get("original_cnn_frame_bers"),
                "ber_definition": "post_viterbi_payload",
                "snr_ber_definition": "pre_viterbi_coded_bits",
                "classical_pre_viterbi_bit_errors": int(c.get("n_errors", 0)),
                "classical_pre_viterbi_total_bits": int(c.get("n_total", 0)),
                "classical_bit_errors": int(
                    c.get("post_viterbi_bit_errors")
                    if c.get("post_viterbi_bit_errors") is not None
                    else c.get("n_errors", 0)
                ),
                "classical_total_bits": int(
                    c.get("post_viterbi_total_bits")
                    if c.get("post_viterbi_total_bits") is not None
                    else c.get("n_total", 0)
                ),
                "ai_pre_viterbi_bit_errors": int(a.get("n_errors", 0)),
                "ai_pre_viterbi_total_bits": int(a.get("n_total", 0)),
                "ltf_only_pre_viterbi_ber": a.get("ltf_only_ber"),
                "ltf_only_pre_viterbi_bit_errors": a.get(
                    "ltf_only_n_errors"
                ),
                "ltf_only_pre_viterbi_total_bits": a.get(
                    "ltf_only_n_total"
                ),
                "ltf_only_bit_plane_errors": a.get(
                    "ltf_only_bit_plane_errors"
                ),
                "ltf_only_bit_plane_totals": a.get(
                    "ltf_only_bit_plane_totals"
                ),
                "ltf_only_block_error": a.get("ltf_only_block_error"),
                "ltf_only_decode_success": a.get("ltf_only_decode_success"),
                "ltf_only_viterbi_path_metric": a.get(
                    "ltf_only_viterbi_path_metric"
                ),
                "ltf_only_post_viterbi_bit_errors": a.get(
                    "ltf_only_post_viterbi_bit_errors"
                ),
                "ltf_only_post_viterbi_total_bits": a.get(
                    "ltf_only_post_viterbi_total_bits"
                ),
                "pilot_phase_shadow": a.get("pilot_phase_shadow", {}),
                "pilot_phase_strengths": a.get("pilot_phase_strengths", []),
                "pilot_phase_confidences": a.get(
                    "pilot_phase_confidences", []
                ),
                "pilot_residual_target_norms": a.get(
                    "pilot_residual_target_norms", []
                ),
                "pilot_optimizer_learning": a.get(
                    "pilot_optimizer_learning", {}
                ),
                "bong_sgd_pre_slicer_rms_delta_per_symbol": a.get(
                    "bong_sgd_pre_slicer_rms_delta_per_symbol", []
                ),
                "bong_sgd_pre_slicer_max_delta_per_symbol": a.get(
                    "bong_sgd_pre_slicer_max_delta_per_symbol", []
                ),
                "bong_sgd_hard_bit_disagreements_per_symbol": a.get(
                    "bong_sgd_hard_bit_disagreements_per_symbol", []
                ),
                "bong_sgd_hard_bits_compared_per_symbol": a.get(
                    "bong_sgd_hard_bits_compared_per_symbol", []
                ),
                "ltf_packet_local_16qam": a.get(
                    "ltf_packet_local_16qam", False
                ),
                "ltf_inverse_residual_strength": a.get(
                    "ltf_inverse_residual_strength"
                ),
                "ltf_inverse_residual_proposed_strength": a.get(
                    "ltf_inverse_residual_proposed_strength"
                ),
                "ltf_inverse_residual_accepted": a.get(
                    "ltf_inverse_residual_accepted"
                ),
                "ltf_inverse_base_validation_loss": a.get(
                    "ltf_inverse_base_validation_loss"
                ),
                "ltf_inverse_candidate_validation_loss": a.get(
                    "ltf_inverse_candidate_validation_loss"
                ),
                "ltf_inverse_validation_loss": a.get(
                    "ltf_inverse_validation_loss"
                ),
                "ai_bit_errors": int(
                    a.get("post_viterbi_bit_errors")
                    if a.get("post_viterbi_bit_errors") is not None
                    else a.get("n_errors", 0)
                ),
                "ai_total_bits": int(
                    a.get("post_viterbi_total_bits")
                    if a.get("post_viterbi_total_bits") is not None
                    else a.get("n_total", 0)
                ),
                "original_cnn_pre_viterbi_bit_errors": int(
                    a.get("original_cnn_n_errors", 0)
                ),
                "original_cnn_pre_viterbi_total_bits": int(
                    a.get("original_cnn_n_total", 0)
                ),
                "original_cnn_bit_errors": int(
                    a.get("original_cnn_post_viterbi_bit_errors")
                    if a.get("original_cnn_post_viterbi_bit_errors") is not None
                    else a.get("original_cnn_n_errors", 0)
                ),
                "original_cnn_total_bits": int(
                    a.get("original_cnn_post_viterbi_total_bits")
                    if a.get("original_cnn_post_viterbi_total_bits") is not None
                    else a.get("original_cnn_n_total", 0)
                ),
                "classical_viterbi_path_metric": c.get(
                    "viterbi_path_metric"
                ),
                "classical_post_viterbi_bit_errors": c.get(
                    "post_viterbi_bit_errors"
                ),
                "classical_post_viterbi_total_bits": c.get(
                    "post_viterbi_total_bits"
                ),
                "ai_viterbi_path_metric": a.get("viterbi_path_metric"),
                "ai_post_viterbi_bit_errors": a.get(
                    "post_viterbi_bit_errors"
                ),
                "ai_post_viterbi_total_bits": a.get(
                    "post_viterbi_total_bits"
                ),
                "original_cnn_viterbi_path_metric": a.get(
                    "original_cnn_viterbi_path_metric"
                ),
                "original_cnn_post_viterbi_bit_errors": a.get(
                    "original_cnn_post_viterbi_bit_errors"
                ),
                "original_cnn_post_viterbi_total_bits": a.get(
                    "original_cnn_post_viterbi_total_bits"
                ),
            }
            # Keep the LTF-only BER and measured SNR from the same packet.
            ltf_snr = c.get("effective_snr_db")
            if ltf_snr is None:
                ltf_snr = c.get("current_snr_db")
            ltf_ber = a.get("ltf_only_ber")
            if (ltf_snr is not None and ltf_ber is not None
                    and math.isfinite(float(ltf_snr))
                    and math.isfinite(float(ltf_ber))):
                self._ltf_ber_snr_series.append(
                    (float(ltf_snr), float(ltf_ber), int(packet_id))
                )
            self._paired_ber_series.append(ber_point)
            if "block_error" in c and "block_error" in a:
                classical_block_error = int(c["block_error"])
                ai_block_error = int(a["block_error"])
                original_cnn_block_error = int(
                    a.get("original_cnn_block_error", ai_block_error)
                )
                bler_point = (
                    self._paired_index,
                    classical_block_error,
                    ai_block_error,
                    packet_id,
                )
                if "original_cnn_block_error" in a:
                    bler_point += (original_cnn_block_error,)
                if "frame_bytes" in c:
                    if len(bler_point) == 4:
                        bler_point += (ai_block_error,)
                    bler_point += (int(c["frame_bytes"]),)
                self._paired_bler_series.append(bler_point)
                self._classical_block_errors += classical_block_error
                self._ai_block_errors += ai_block_error
                self._original_cnn_block_errors += original_cnn_block_error
                self._blocks_compared += 1
            # Live per-packet points use that packet's common input powers,
            # independent of decoder success and later-arriving packets.
            measurement = self._preamble_snr_records.get(packet_id, {})
            snap_snr = measurement.get('active_esn0_db') if measurement.get('valid') else None
            if snap_snr is not None:
                snr_point = (
                    snap_snr, classical_snr_ber, ai_snr_ber, packet_id,
                )
                if "original_cnn_ber" in a:
                    snr_point += (original_cnn_snr_ber,)
                self._paired_snr_series.append(snr_point)
                if len(self._paired_snr_series) > self._RECENT_WINDOW:
                    self._paired_snr_series = self._paired_snr_series[-self._RECENT_WINDOW:]
            # QA: forward progress timestamp (HG-11)
            self._last_paired_append_time = time.time()

        # Suppressed inference intentionally creates an ID gap. Keep warnings
        # muted until the first AI result captured after that boundary arrives.
        suppressed_until = getattr(self, "_ai_desync_suppressed_until_pid", None)
        waiting_for_post_suppression_ai = (
            suppressed_until is not None and self._max_ai_pid <= suppressed_until
        )
        if suppressed_until is not None and self._max_ai_pid > suppressed_until:
            self._ai_desync_suppressed_until_pid = None

        # Desync detection: warn if one side is unexpectedly far ahead.
        gap = abs(self._max_classical_pid - self._max_ai_pid)
        intentionally_suppressed = bool(
            getattr(self, "_ai_inference_suppressed", False)
            or waiting_for_post_suppression_ai
        )
        if intentionally_suppressed:
            self._desync_logged = False
        elif gap > 50 and not self._desync_logged:
            log.warning(
                "Packet-ID desync detected: classical max_pid=%d, AI max_pid=%d (gap=%d). "
                "This may indicate dropped frames in one path.",
                self._max_classical_pid, self._max_ai_pid, gap,
            )
            self._desync_logged = True
        elif gap <= 10:
            self._desync_logged = False  # reset once re-synchronized

        # Prune stale unmatched entries beyond the sliding window.
        # Use min() so we only prune entries that BOTH sides have moved past.
        # Using max() would cause the faster side (classical) to prune entries
        # before the slower side (AI, ~700ms/pkt) can match them.
        min_pid = min(self._max_classical_pid, self._max_ai_pid)
        cutoff = min_pid - self._stale_window
        if cutoff > 0:
            stale_classical = [pid for pid in self._classical_results if pid < cutoff]
            stale_ai = [pid for pid in self._ai_results if pid < cutoff]
            for pid in stale_classical:
                del self._classical_results[pid]
            for pid in stale_ai:
                del self._ai_results[pid]
            if stale_classical or stale_ai:
                log.debug("Pruned stale unmatched entries: %d classical, %d AI (cutoff pid=%d)",
                          len(stale_classical), len(stale_ai), cutoff)

    def _reset_ber_accumulators(self, reason: str) -> None:
        """Reset all BER tracking state (controller + metrics engine).

        Called when channel overlay parameters change so that BER metrics
        reflect only the current channel condition.
        """
        with self._ai_lock:
            from python_rx.snr_measurement import DisplaySNR
            self._preamble_snr_display = DisplaySNR()
            self._classical_results.clear()
            self._ai_results.clear()
            self._classical_frame_bers.clear()
            self._ai_frame_bers.clear()
            self._paired_ber_series.clear()
            self._paired_snr_series.clear()
            self._paired_bler_series.clear()
            self._paired_scan_metadata.clear()
            self._classical_block_errors = 0
            self._ai_block_errors = 0
            self._original_cnn_block_errors = 0
            self._blocks_compared = 0
            self._paired_index = 0
            self._classical_total_errors = 0
            self._classical_total_bits = 0
            self._ai_total_errors = 0
            self._ai_total_bits = 0
            self._original_cnn_total_errors = 0
            self._original_cnn_total_bits = 0
            self._ai_bit_plane_n_bpsc = None
            self._ai_bit_plane_errors.clear()
            self._ai_bit_plane_totals.clear()
            self._classical_computed_count = 0
            self._paired_count = 0
            self._recent_snr_window.clear()
            self._recent_effective_snr_window.clear()
            self._ltf_ber_snr_series.clear()
            self._desync_logged = False
            self._last_paired_append_time = None
            self._recent_decode_events.clear()
        if self._metrics_engine is not None:
            self._metrics_engine.reset_ber()
        log.info("BER accumulators reset: %s", reason)

    def _check_training_toggle(self) -> None:
        """Check for training toggle signal file from the GUI."""
        if self._run_folder is None:
            return
        toggle_path = self._run_folder / "ai_training_toggle"
        if not toggle_path.exists():
            return
        try:
            content = toggle_path.read_text(encoding="utf-8").strip()
            toggle_path.unlink()
            new_state = content == "1"
            if new_state != self._ai_training_enabled:
                self._ai_training_enabled = new_state
                log.info("AI training toggled: %s",
                         "enabled" if new_state else "disabled")
        except (OSError, ValueError):
            pass

    def _check_channel_overlay(self) -> None:
        """Check for channel overlay signal file from the GUI."""
        if self._run_folder is None or self._ai_bridge is None:
            return
        overlay_path = self._run_folder / "channel_overlay.json"
        if not overlay_path.exists():
            return
        synthetic_scan_running = (
            self._active_scan_type == "synthetic_noise"
            and self._ber_scan_results is not None
            and self._ber_scan_results.get("status") == "running"
        )
        try:
            content = overlay_path.read_text(encoding="utf-8").strip()
            overlay_path.unlink()
            cfg = json.loads(content)
            if synthetic_scan_running:
                log.warning("Ignored GUI channel change during synthetic scan")
                return
            alpha_pct = cfg.get("alpha_pct", 0)
            tau = cfg.get("tau", 4)
            noise_snr_db = cfg.get("noise_snr_db")
            cfo = cfg.get("cfo", 0.0)
            channel_profile = cfg.get("channel_profile", "off")
            channel_seed = cfg.get("channel_seed", 80211)
            target_snr_db = cfg.get("target_snr_db")
            fading_mode = cfg.get("fading_mode", "static")
            channel_evolution_alpha = cfg.get(
                "channel_evolution_alpha", DEFAULT_CHANNEL_EVOLUTION_ALPHA,
            )
            waveform_emulator_enabled = bool(cfg.get("waveform_emulator_enabled", False))
            nonlinear_evm_pct = float(cfg.get("nonlinear_evm_pct", 0.0))
            nonlinear_ampm_deg = float(cfg.get("nonlinear_ampm_deg", 0.0))
            nonlinear_memory_depth = int(cfg.get("nonlinear_memory_depth", 0))
            interference_sir_db = cfg.get("interference_sir_db")
            interference_tone_offset_subcarriers = float(cfg.get(
                "interference_tone_offset_subcarriers", 7.25,
            ))
            self._set_channel_overlay_config(
                alpha_pct=alpha_pct,
                tau=tau,
                noise_snr_db=noise_snr_db,
                cfo=cfo,
                reset_reason="overlay changed",
                channel_profile=channel_profile,
                channel_seed=channel_seed,
                target_snr_db=target_snr_db,
                fading_mode=fading_mode,
                coherence_packets=1,
                channel_evolution_alpha=channel_evolution_alpha,
                waveform_emulator_enabled=waveform_emulator_enabled,
                nonlinear_evm_pct=nonlinear_evm_pct,
                nonlinear_ampm_deg=nonlinear_ampm_deg,
                nonlinear_memory_depth=nonlinear_memory_depth,
                interference_sir_db=interference_sir_db,
                interference_tone_offset_subcarriers=(
                    interference_tone_offset_subcarriers
                ),
            )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            log.warning("Failed to read channel overlay config: %s", exc)

    def _set_channel_overlay_config(
        self,
        alpha_pct: int,
        tau: int,
        noise_snr_db: Optional[float],
        cfo: float,
        reset_reason: str,
        channel_profile: str = "off",
        channel_seed: int = 80211,
        target_snr_db: Optional[float] = None,
        fading_mode: str = "static",
        coherence_packets: int = DEFAULT_CHANNEL_HOLD_PACKETS,
        channel_evolution_alpha: float = DEFAULT_CHANNEL_EVOLUTION_ALPHA,
        waveform_emulator_enabled: bool = False,
        nonlinear_evm_pct: float = 0.0,
        nonlinear_ampm_deg: float = 0.0,
        nonlinear_memory_depth: int = 0,
        interference_sir_db: Optional[float] = None,
        interference_tone_offset_subcarriers: float = 7.25,
        reset_ber_metrics: bool = True,
    ) -> None:
        """Apply overlay settings and keep BER/reset bookkeeping consistent."""
        if self._ai_bridge is None:
            return
        # Runtime fading evolves on every packet. Channel-hold configuration
        # was removed from the GUI and is deliberately ignored here.
        coherence_packets = 1
        self._ai_bridge.set_channel_overlay(
            alpha_pct=alpha_pct,
            tau=tau,
            noise_snr_db=noise_snr_db,
            cfo=cfo,
            channel_profile=channel_profile,
            channel_seed=channel_seed,
            target_snr_db=target_snr_db,
            fading_mode=fading_mode,
            coherence_packets=coherence_packets,
            channel_evolution_alpha=channel_evolution_alpha,
            waveform_emulator_enabled=waveform_emulator_enabled,
            nonlinear_evm_pct=nonlinear_evm_pct,
            nonlinear_ampm_deg=nonlinear_ampm_deg,
            nonlinear_memory_depth=nonlinear_memory_depth,
            interference_sir_db=interference_sir_db,
            interference_tone_offset_subcarriers=(
                interference_tone_offset_subcarriers
            ),
        )
        self._write_waveform_channel_config(
            alpha_pct=alpha_pct,
            tau=tau,
            noise_snr_db=noise_snr_db,
            target_snr_db=target_snr_db,
            cfo=cfo,
            channel_profile=channel_profile,
            channel_seed=channel_seed,
            fading_mode=fading_mode,
            coherence_packets=coherence_packets,
            channel_evolution_alpha=channel_evolution_alpha,
            waveform_emulator_enabled=waveform_emulator_enabled,
            nonlinear_evm_pct=nonlinear_evm_pct,
            nonlinear_ampm_deg=nonlinear_ampm_deg,
            nonlinear_memory_depth=nonlinear_memory_depth,
            interference_sir_db=interference_sir_db,
            interference_tone_offset_subcarriers=(
                interference_tone_offset_subcarriers
            ),
        )
        new_cfg = (
            alpha_pct, tau, noise_snr_db, cfo,
            str(channel_profile), int(channel_seed), target_snr_db,
            str(fading_mode), max(1, int(coherence_packets)),
            bool(waveform_emulator_enabled), float(nonlinear_evm_pct),
            float(nonlinear_ampm_deg), int(nonlinear_memory_depth),
            float(channel_evolution_alpha),
            None if interference_sir_db is None else float(interference_sir_db),
            float(interference_tone_offset_subcarriers),
        )
        if new_cfg != self._prev_overlay_cfg:
            self._ai_bridge.reset_adaptation_gate(reset_reason)
            any_active_now = (
                alpha_pct > 0
                or noise_snr_db is not None
                or abs(cfo) > 0.0
                or str(channel_profile) != "off"
                or target_snr_db is not None
                or (waveform_emulator_enabled and nonlinear_evm_pct > 0.0)
                or interference_sir_db is not None
            )
            any_active_prev = False
            if self._prev_overlay_cfg is not None:
                previous = list(self._prev_overlay_cfg)
                defaults = [
                    0, 4, None, 0.0, "off", 80211, None, "static",
                    DEFAULT_CHANNEL_HOLD_PACKETS,
                ]
                previous.extend(defaults[len(previous):])
                pa, _pt, pn, pc, profile, _seed, target, _mode, _coherence = (
                    previous[:9]
                )
                any_active_prev = (
                    pa > 0 or pn is not None or abs(pc) > 0.0
                    or profile != "off" or target is not None
                )
            if self._prev_overlay_cfg is not None and len(previous) >= 11:
                any_active_prev = any_active_prev or (
                    bool(previous[9]) and float(previous[10]) > 0.0
                )
            if any_active_now or any_active_prev:
                if reset_ber_metrics:
                    self._reset_ber_accumulators(reset_reason)
                else:
                    # Tuner steps must forget the previous SNR estimate, but
                    # retain packet-ID maps long enough for the asynchronous
                    # AI worker to complete live BER/BLER pairs.
                    with self._ai_lock:
                        self._recent_snr_window.clear()
                        self._recent_effective_snr_window.clear()
                    log.info("SNR windows reset: %s", reset_reason)
            if (self._cfg is not None
                    and getattr(self._cfg, "ai_reset_on_overlay_change", False)
                    and self._prev_overlay_cfg is not None):
                self._ai_bridge.reset()
                log.info("AiBridge reset: %s (ai_reset_on_overlay_change=True)", reset_reason)
        self._prev_overlay_cfg = new_cfg

    def _write_waveform_channel_config(self, **values: Any) -> None:
        """Atomically publish the exact channel used by the waveform block."""
        if getattr(self, "_run_folder", None) is None:
            return
        path = self._run_folder / "waveform_channel_overlay.json"
        # A unique name prevents a second publisher/retry from reusing a temp
        # file that is still visible to Windows file-system filters.
        temporary = path.with_name(
            f".{path.name}.{os.getpid()}.{threading.get_ident()}."
            f"{time.time_ns()}.tmp"
        )
        self._last_waveform_config_revision = None
        try:
            revision = time.time_ns()
            values.setdefault(
                "interference_sir_db", _SYNTHETIC_SCAN_INTERFERENCE_SIR_DB,
            )
            values.setdefault(
                "interference_tone_offset_subcarriers",
                _SYNTHETIC_SCAN_INTERFERENCE_TONE_OFFSET,
            )
            values["config_revision_ns"] = revision
            temporary.write_text(
                json.dumps(values, indent=2) + "\n", encoding="utf-8"
            )
            # Windows readers can briefly hold the target file open.
            # Retry the actual replace rather than immediately consuming all
            # higher-level acknowledgment attempts.
            for attempt in range(8):
                try:
                    os.replace(temporary, path)
                    self._last_waveform_config_revision = revision
                    return
                except PermissionError:
                    if attempt == 7:
                        raise
                    time.sleep(0.025 * (attempt + 1))
        except OSError as exc:
            log.warning("Failed to publish waveform channel config: %s", exc)
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass

    def _wait_for_waveform_channel_config(self, timeout: float = 2.0) -> bool:
        """Wait until the packet receiver waveform block acknowledges our revision."""
        if getattr(self, "_run_folder", None) is None:
            return False
        expected = getattr(self, "_last_waveform_config_revision", None)
        if expected is None:
            return False
        status_path = self._run_folder / "waveform_channel_overlay.status.json"
        revision_ack_path = status_path.with_name(
            f"{status_path.name}.{int(expected)}.ack.json"
        )
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and not self._ber_scan_stop_event.is_set():
            for candidate in (revision_ack_path, status_path):
                try:
                    status = json.loads(candidate.read_text(encoding="utf-8"))
                    if int(status.get("config_revision_ns", -1)) == int(expected):
                        if candidate == revision_ack_path:
                            try:
                                revision_ack_path.unlink(missing_ok=True)
                            except OSError:
                                pass
                        return True
                except (OSError, ValueError, json.JSONDecodeError):
                    pass
            time.sleep(0.05)
        log.warning("Waveform channel did not acknowledge revision %s", expected)
        return False

    def _set_channel_overlay_config_with_ack(
        self, *, attempts: int = 3, ack_timeout: float = 3.0, **values: Any,
    ) -> bool:
        """Publish a waveform channel revision and require RX acknowledgment."""
        attempts = max(1, int(attempts))
        for attempt in range(1, attempts + 1):
            attempt_values = dict(values)
            reason = str(attempt_values.get("reset_reason", "channel update"))
            if attempt > 1:
                attempt_values["reset_reason"] = (
                    f"{reason} acknowledgment retry {attempt}/{attempts}"
                )
            self._set_channel_overlay_config(**attempt_values)
            if self._wait_for_waveform_channel_config(timeout=ack_timeout):
                return True
            if self._ber_scan_stop_event.is_set():
                return False
            if attempt < attempts:
                # Avoid three immediate retries when publication itself hit a
                # transient Windows sharing violation.
                time.sleep(0.05 * attempt)
        log.error(
            "Waveform channel revision was not acknowledged after %d attempts",
            attempts,
        )
        return False

    def _poll_commands(self) -> None:
        """Check for GUI command file and execute commands."""
        if self._run_folder is None:
            return
        cmd_path = self._run_folder / "gui_command.json"
        if not cmd_path.exists():
            return
        try:
            content = cmd_path.read_text(encoding="utf-8").strip()
            cmd_path.unlink()
            cmd = json.loads(content)
            cmd_type = cmd.get("type")
            if cmd_type == "start_ber_scan":
                self._start_ber_scan()
            elif cmd_type == "start_synthetic_noise_scan":
                self._start_synthetic_noise_scan(
                    cmd.get("channel_config"), cmd.get("scan_settings"),
                )
            elif cmd_type == "stop_ber_scan":
                self._stop_ber_scan()
            elif cmd_type == "stop_synthetic_noise_scan":
                self._stop_ber_scan()
            elif cmd_type == "set_ai_raw_save":
                self._save_ai_raw_packets = bool(cmd.get("enabled", True))
                log.info(
                    "ai_raw_packets persistence set to %s",
                    self._save_ai_raw_packets,
                )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            log.warning("Failed to read GUI command: %s", exc)

    def _start_ber_scan(self) -> None:
        """Start BER vs SNR scan."""
        if self._ai_bridge is None:
            log.warning("Cannot start BER scan: AI bridge not initialized")
            return
        if self._ber_scan_thread is not None and self._ber_scan_thread.is_alive():
            log.info("BER scan already running")
            return
        self._active_scan_type = "rf"
        self._ber_scan_stop_event.clear()
        self._ber_scan_thread = threading.Thread(
            target=self._perform_ber_scan, daemon=True, name="ber-scan"
        )
        self._ber_scan_thread.start()

    def _record_branch_host_timing(self, start, completions) -> Dict[str, float]:
        """Record actual branch endpoints, independent of future-join order."""
        measured = {}
        if start is None or not np.isfinite(float(start)):
            return measured
        for name, end in completions.items():
            if end is None:
                continue
            elapsed = (float(end) - float(start)) * 1000.0
            if np.isfinite(elapsed) and elapsed >= 0.0:
                measured[name] = elapsed
        with self._packet_decode_timing_lock:
            for name, elapsed in measured.items():
                self._packet_branch_samples_ms[name].append(elapsed)
        return measured

    def _packet_decode_timing_snapshot(self) -> Dict[str, Any]:
        """Packet-level host service and queue-to-FEC latency, in ms."""
        with self._packet_decode_timing_lock:
            service = np.asarray(self._packet_service_samples_ms, dtype=float)
            latency = np.asarray(self._packet_latency_samples_ms, dtype=float)
            airtime_us = self._packet_last_airtime_us
            branches = {
                name: np.asarray(samples, dtype=float)
                for name, samples in getattr(self, "_packet_branch_samples_ms", {}).items()
            }
        result: Dict[str, Any] = {
            "timing_packet_count": int(latency.size),
            "timing_packet_last_airtime_us": airtime_us,
            "timing_packet_reference_budget_us": 100.0,
        }
        for name, samples in (("service", service), ("latency", latency)):
            for statistic in ("last", "avg", "p95", "max"):
                result[f"timing_packet_{statistic}_{name}_ms"] = None
            if samples.size:
                result[f"timing_packet_last_{name}_ms"] = float(samples[-1])
                result[f"timing_packet_avg_{name}_ms"] = float(samples.mean())
                result[f"timing_packet_p95_{name}_ms"] = float(
                    np.percentile(samples, 95)
                )
                result[f"timing_packet_max_{name}_ms"] = float(samples.max())
        for name in ("ls", "bong", "sgd"):
            samples = branches.get(name, np.asarray([], dtype=float))
            result[f"timing_host_{name}_count"] = int(samples.size)
            result[f"timing_host_{name}_avg_ms"] = float(samples.mean()) if samples.size else None
            result[f"timing_host_{name}_p95_ms"] = float(np.percentile(samples, 95)) if samples.size else None
        return result

    def _reset_synthetic_scan_timing_state(self) -> None:
        """Clear synthetic-scan timing accumulators and frozen overrides."""
        self._synthetic_scan_timing_sum_infer_pf = 0.0
        self._synthetic_scan_timing_sum_train_pf = 0.0
        self._synthetic_scan_timing_count = 0
        self._synthetic_scan_timing_frozen_avg_infer_pf = None
        self._synthetic_scan_timing_frozen_avg_train_pf = None

    def _record_synthetic_scan_timing(self, ai_result: AiResult) -> None:
        """Accumulate per-frame timing while a synthetic-noise scan is active."""
        if self._active_scan_type != "synthetic_noise":
            return
        if self._ber_scan_results is None:
            return
        if self._ber_scan_results.get("status") != "running":
            return

        n_data = int(ai_result.n_data_symbols or 0)
        train_per_frame = (
            float(self._ai_bridge.avg_training_per_frame_ms)
            if (
                self._ai_bridge is not None
                and self._ai_bridge.avg_training_per_frame_ms is not None
            )
            else 0.0
        )
        infer_per_frame = (
            float(ai_result.inference_ms) / float(n_data)
            if n_data > 0 else float(ai_result.inference_ms)
        )
        self._synthetic_scan_timing_sum_train_pf += train_per_frame
        self._synthetic_scan_timing_sum_infer_pf += infer_per_frame
        self._synthetic_scan_timing_count += 1
        self._synthetic_scan_timing_frozen_avg_train_pf = (
            self._synthetic_scan_timing_sum_train_pf / self._synthetic_scan_timing_count
        )
        self._synthetic_scan_timing_frozen_avg_infer_pf = (
            self._synthetic_scan_timing_sum_infer_pf / self._synthetic_scan_timing_count
        )

    def _synthetic_scan_setting(self, name, default):
        return getattr(self, "_gui_synthetic_scan_config", {}).get(name, default)

    def _start_synthetic_noise_scan(self, channel_config=None, scan_settings=None) -> None:
        """Start synthetic-noise effective-SNR scan."""
        if self._ai_bridge is None:
            log.warning("Cannot start synthetic noise scan: AI bridge not initialized")
            return
        if self._ber_scan_thread is not None and self._ber_scan_thread.is_alive():
            log.info("Another scan is already running")
            return
        if channel_config is not None:
            from backend.synthetic_scan_settings import gui_scan_settings
            self._gui_synthetic_scan_config = gui_scan_settings(
                channel_config, scan_settings or {},
            )
        else:
            self._gui_synthetic_scan_config = {}
        self._reset_synthetic_scan_timing_state()
        with self._packet_decode_timing_lock:
            self._packet_service_samples_ms.clear()
            self._packet_latency_samples_ms.clear()
            for samples in self._packet_branch_samples_ms.values():
                samples.clear()
            self._packet_last_airtime_us = None
        self._ai_packets_dropped = 0
        self._ls_fec_parallel_count = 0
        self._ls_fec_local_fallback_count = 0
        self._active_scan_type = "synthetic_noise"
        self._ber_scan_stop_event.clear()
        self._ber_scan_thread = threading.Thread(
            target=self._perform_synthetic_noise_scan,
            daemon=True,
            name="synthetic-noise-scan",
        )
        self._ber_scan_thread.start()

    def _stop_ber_scan(self) -> None:
        """Request the BER scan thread to stop."""
        self._ber_scan_stop_event.set()
        if self._ber_scan_results is not None:
            self._ber_scan_results["status"] = "stopped"
        log.info("BER scan stop requested")

    def _perform_ber_scan(self) -> None:
        """Sweep measured RF SNR on the same target grid as synthetic noise."""
        log.info("Starting BER vs SNR scan")

        scan_bridge = getattr(self, "_ai_bridge", None)
        fallback_sgd = bool(getattr(
            getattr(self, "_cfg", None), "cnn_pilot_sgd_enabled", False,
        ))
        cnn_comparison_mode = getattr(
            scan_bridge, "cnn_comparison_mode",
            "pilot_sgd" if fallback_sgd else "frozen_full",
        )
        cnn_comparison_label = getattr(
            scan_bridge, "cnn_comparison_label",
            "CNN-SGD" if fallback_sgd else "CNN-SGD",
        )

        baseline_tx_atten = self._live_tx_atten_db or (
            -self._cfg.tx_gain_db if self._cfg is not None else 60.0
        )
        # Zero is a valid GUI RX gain, so do not use a truthiness fallback.
        baseline_rx_gain = float(self._live_rx_gain_db)
        ltf_threshold = (
            self._cfg.sync_short_threshold if self._cfg is not None else 0.56
        )

        self._ber_scan_results = {
            "status": "running",
            "scan_type": "rf",
            "cnn_comparison_mode": cnn_comparison_mode,
            "cnn_comparison_label": cnn_comparison_label,
            "target_snr_db": [],
            "measured_snr_db": [],
            "classical": [],
            "ai": [],
            "original_cnn": [],
            "ltf_only_ber": [],
            "ltf_only_bler": [],
            "ltf_only_bit_plane_errors": [],
            "ltf_only_bit_plane_totals": [],
            "ltf_only_ber_by_bit_plane": [],
            "pilot_phase_shadow_ber": [],
            "pilot_phase_shadow_best_strength": [],
            "pilot_phase_shadow_ber_by_bit_plane": [],
            "pilot_phase_shadow_bit_plane_errors": [],
            "pilot_phase_shadow_bit_plane_totals": [],
            "pilot_phase_live_strength_mean": [],
            "pilot_phase_confidence_mean": [],
            "pilot_residual_target_norm_mean": [],
            "pilot_residual_target_norm_max": [],
            "pilot_optimizer_learning": [],
            "bong_sgd_pre_slicer_rms_delta": [],
            "bong_sgd_pre_slicer_max_delta": [],
            "bong_sgd_hard_bit_disagreements": [],
            "bong_sgd_hard_bits_compared": [],
            "bong_sgd_hard_bit_disagreement_rate": [],
            "ltf_inverse_residual_strength_mean": [],
            "ltf_inverse_residual_proposed_strength_mean": [],
            "ltf_inverse_residual_acceptance_rate": [],
            "ltf_inverse_validation_loss_mean": [],
            "classical_bler": [],
            "ai_bler": [],
            "original_cnn_bler": [],
            "start_target_snr_db": self._synthetic_scan_start_snr_db(),
            "step_db": _RF_SCAN_STEP_DB,
            "step_duration_s": _RF_SCAN_STEP_SECONDS,
            "rx_gain_db": baseline_rx_gain,
            "stop_reason": None,
        }

        tx_atten = float(baseline_tx_atten)
        rx_gain = baseline_rx_gain
        target_snr = self._synthetic_scan_start_snr_db()
        consecutive_saturated_bler_points = 0
        try:
            while target_snr >= -1.0 and not self._ber_scan_stop_event.is_set():
                tx_atten, rx_gain, tuned_snr = self._tune_gains_for_target_snr(
                    target_snr=target_snr,
                    tx_atten=tx_atten,
                    rx_gain=rx_gain,
                    ltf_threshold=ltf_threshold,
                )
                if self._ber_scan_stop_event.is_set():
                    break

                ber_data = self._measure_ber(
                    duration_s=_RF_SCAN_STEP_SECONDS,
                    sample_count=20,
                )

                measured_snr = ber_data.get("measured_snr_db")
                if measured_snr is None:
                    measured_snr = tuned_snr
                if measured_snr is None:
                    measured_snr = self._snapshot_scan_snr(self.metrics_snapshot())
                if measured_snr is None:
                    measured_snr = target_snr

                if int(ber_data.get("samples_used", 0)) >= 20:
                    self._ber_scan_results["target_snr_db"].append(float(target_snr))
                    self._ber_scan_results["measured_snr_db"].append(float(measured_snr))
                    self._record_preamble_snr_point(ber_data)
                    self._ber_scan_results["classical"].append(
                        ber_data.get("classical_ber", 0.0)
                    )
                    self._ber_scan_results["ai"].append(ber_data.get("ai_ber", 0.0))
                    self._ber_scan_results["original_cnn"].append(
                        ber_data.get("original_cnn_ber", 0.0)
                    )
                    self._ber_scan_results["ltf_only_ber"].append(
                        ber_data.get("ltf_only_ber")
                    )
                    self._ber_scan_results["ltf_only_bler"].append(
                        ber_data.get("ltf_only_bler")
                    )
                    self._ber_scan_results["ltf_only_bit_plane_errors"].append(
                        ber_data.get("ltf_only_bit_plane_errors", [])
                    )
                    self._ber_scan_results["ltf_only_bit_plane_totals"].append(
                        ber_data.get("ltf_only_bit_plane_totals", [])
                    )
                    self._ber_scan_results["ltf_only_ber_by_bit_plane"].append(
                        ber_data.get("ltf_only_ber_by_bit_plane", [])
                    )
                    for key in (
                        "pilot_phase_shadow_ber",
                        "pilot_phase_shadow_ber_by_bit_plane",
                        "pilot_phase_shadow_bit_plane_errors",
                        "pilot_phase_shadow_bit_plane_totals",
                    ):
                        self._ber_scan_results[key].append(
                            ber_data.get(key, {})
                        )
                    self._ber_scan_results[
                        "pilot_phase_shadow_best_strength"
                    ].append(ber_data.get("pilot_phase_shadow_best_strength"))
                    for key in (
                        "pilot_phase_live_strength_mean",
                        "pilot_phase_confidence_mean",
                        "pilot_residual_target_norm_mean",
                        "pilot_residual_target_norm_max",
                        "pilot_optimizer_learning",
                        "bong_sgd_pre_slicer_rms_delta",
                        "bong_sgd_pre_slicer_max_delta",
                        "bong_sgd_hard_bit_disagreements",
                        "bong_sgd_hard_bits_compared",
                        "bong_sgd_hard_bit_disagreement_rate",
                        "ltf_inverse_residual_strength_mean",
                        "ltf_inverse_validation_loss_mean",
                    ):
                        self._ber_scan_results[key].append(ber_data.get(key))
                    self._ber_scan_results["classical_bler"].append(
                        ber_data.get("classical_bler", 0.0)
                    )
                    self._ber_scan_results["ai_bler"].append(
                        ber_data.get("ai_bler", 0.0)
                    )
                    self._ber_scan_results["original_cnn_bler"].append(
                        ber_data.get("original_cnn_bler", 0.0)
                    )
                    if self._synthetic_scan_bler_saturated(ber_data):
                        consecutive_saturated_bler_points += 1
                    else:
                        consecutive_saturated_bler_points = 0
                    log.info(
                        "BER scan target=%.2f measured=%.2f tx_atten=%.2f rx_gain=%.2f "
                        "samples=%d classical=%.6f ai=%.6f classical_bler=%.3f ai_bler=%.3f",
                        target_snr,
                        measured_snr,
                        tx_atten,
                        rx_gain,
                        ber_data.get("samples_used", 0),
                        self._ber_scan_results["classical"][-1],
                        self._ber_scan_results["ai"][-1],
                        self._ber_scan_results["classical_bler"][-1],
                        self._ber_scan_results["ai_bler"][-1],
                    )
                    if consecutive_saturated_bler_points >= 2:
                        self._ber_scan_results["stop_reason"] = (
                            "two_consecutive_bler_one_points"
                        )
                        break
                else:
                    self._ber_scan_results["stop_reason"] = "insufficient_samples"
                    log.info(
                        "BER scan stopping at target=%.2f: only %d/20 samples",
                        target_snr,
                        ber_data.get("samples_used", 0),
                    )
                    break
                target_snr -= _RF_SCAN_STEP_DB
            if (
                self._ber_scan_results["stop_reason"] is None
                and not self._ber_scan_stop_event.is_set()
                and target_snr < self._synthetic_scan_setting("end_snr_db", -1.0)
            ):
                self._ber_scan_results["stop_reason"] = (
                    "requested_snr_range" if getattr(self, "_gui_synthetic_scan_config", {})
                    else "target_floor_reached"
                )
        finally:
            self._apply_gains(
                float(baseline_tx_atten), float(baseline_rx_gain), ltf_threshold
            )
            final_status = "stopped" if self._ber_scan_stop_event.is_set() else "completed"
            if self._ber_scan_stop_event.is_set():
                previous_reason = self._ber_scan_results.get("stop_reason")
                if previous_reason not in (None, "user_stopped"):
                    self._ber_scan_results["interrupted_detail"] = previous_reason
                self._ber_scan_results["stop_reason"] = "user_stopped"
            self._ber_scan_results["status"] = final_status
            self._active_scan_type = None
            log.info("BER scan %s", final_status)

    def _perform_synthetic_noise_scan(self) -> None:
        """Run the standardized low-SNR evidence scan and restore the GUI channel."""
        original_overlay = list(self._prev_overlay_cfg or ())
        overlay_defaults = [
            0, 4, None, 0.0, "off", 80211, None, "static",
            DEFAULT_CHANNEL_HOLD_PACKETS,
            False, 0.0, 0.0, 0, DEFAULT_CHANNEL_EVOLUTION_ALPHA,
            None, 7.25,
        ]
        original_overlay.extend(overlay_defaults[len(original_overlay):])
        original_overlay = original_overlay[:16]
        # A GUI edit and the Start command can arrive on the same tick. Restore
        # the selected GUI channel, even if its separate overlay file had not
        # yet been consumed, rather than reverting to an older acknowledged one.
        gui_channel = getattr(self, "_gui_synthetic_scan_config", {})
        for index, key in enumerate((
            "alpha_pct", "tau", "noise_snr_db", "cfo", "channel_profile",
            "channel_seed", "target_snr_db", "fading_mode", "coherence_packets",
            "waveform_emulator_enabled", "nonlinear_evm_pct", "nonlinear_ampm_deg",
            "nonlinear_memory_depth", "channel_evolution_alpha", "interference_sir_db",
            "interference_tone_offset_subcarriers",
        )):
            if key in gui_channel:
                original_overlay[index] = gui_channel[key]
        scan_alpha_pct = self._synthetic_scan_setting("alpha_pct", _SYNTHETIC_SCAN_ALPHA_PCT)
        scan_tau = self._synthetic_scan_setting("tau", _SYNTHETIC_SCAN_REFLECTION_DELAY)
        scan_cfo = self._synthetic_scan_setting("cfo", _SYNTHETIC_SCAN_CFO)
        start_target_snr = self._synthetic_scan_start_snr_db()
        configured_modulation = getattr(getattr(self, "_cfg", None), "modulation", "")
        scan_modulation = getattr(
            configured_modulation, "value", configured_modulation
        )
        scan_coherence_packets = self._synthetic_scan_coherence_packets()
        scan_evolution_alpha = self._synthetic_scan_evolution_alpha()
        self._synthetic_scan_runtime_evolution_alpha = scan_evolution_alpha
        scan_sample_count = self._synthetic_scan_setting("sample_count", _SYNTHETIC_SCAN_SAMPLE_COUNT)
        scan_size_quotas = self._synthetic_scan_packet_size_quotas(
            scan_sample_count
        )
        scan_packet_id_quotas = self._synthetic_scan_packet_id_quotas(
            scan_sample_count
        )
        scan_sequence = getattr(self, "_synthetic_scan_sequence", 0) + 1
        self._synthetic_scan_sequence = scan_sequence
        session_id = str(getattr(self, "_session_id", None) or "session")
        scan_id = f"{session_id}-synthetic-{scan_sequence:03d}"
        scan_bridge = getattr(self, "_ai_bridge", None)
        fallback_sgd = bool(getattr(
            getattr(self, "_cfg", None), "cnn_pilot_sgd_enabled", False,
        ))
        cnn_comparison_mode = getattr(
            scan_bridge, "cnn_comparison_mode",
            "pilot_sgd" if fallback_sgd else "frozen_full",
        )
        cnn_comparison_label = getattr(
            scan_bridge, "cnn_comparison_label",
            "CNN-SGD" if fallback_sgd else "CNN-SGD",
        )
        log.info(
            "Starting standardized synthetic-noise evidence scan: "
            "profile=%s fading=%s coherence=%d alpha=%d%% tau=%d cfo=%.3f",
            self._synthetic_scan_setting("channel_profile", _SYNTHETIC_SCAN_CHANNEL_PROFILE),
            self._synthetic_scan_setting("fading_mode", _SYNTHETIC_SCAN_FADING_MODE),
            scan_coherence_packets,
            scan_alpha_pct,
            scan_tau,
            scan_cfo,
        )

        self._ber_scan_results = {
            "status": "running",
            "scan_type": "synthetic_noise",
            "scan_id": scan_id,
            "modulation": str(scan_modulation or ""),
            "cnn_comparison_mode": cnn_comparison_mode,
            "cnn_comparison_label": cnn_comparison_label,
            "target_snr_db": [],
            "measured_snr_db": [],
            "snr_error_db": [],
            "snr_limited_by_clean_link": [],
            "classical": [],
            "ai": [],
            "original_cnn": [],
            "ltf_only_ber": [],
            "ltf_only_bler": [],
            "ltf_only_bit_plane_errors": [],
            "ltf_only_bit_plane_totals": [],
            "ltf_only_ber_by_bit_plane": [],
            "pilot_phase_shadow_ber": [],
            "pilot_phase_shadow_best_strength": [],
            "pilot_phase_shadow_ber_by_bit_plane": [],
            "pilot_phase_shadow_bit_plane_errors": [],
            "pilot_phase_shadow_bit_plane_totals": [],
            "pilot_phase_live_strength_mean": [],
            "pilot_phase_confidence_mean": [],
            "pilot_residual_target_norm_mean": [],
            "pilot_residual_target_norm_max": [],
            "pilot_optimizer_learning": [],
            "bong_sgd_pre_slicer_rms_delta": [],
            "bong_sgd_pre_slicer_max_delta": [],
            "bong_sgd_hard_bit_disagreements": [],
            "bong_sgd_hard_bits_compared": [],
            "bong_sgd_hard_bit_disagreement_rate": [],
            "ltf_inverse_residual_strength_mean": [],
            "ltf_inverse_residual_proposed_strength_mean": [],
            "ltf_inverse_residual_acceptance_rate": [],
            "ltf_inverse_validation_loss_mean": [],
            "classical_bler": [],
            "ai_bler": [],
            "original_cnn_bler": [],
            "pilot_bong_avg_learning_per_symbol_ms": [],
            "pilot_bong_avg_inference_per_symbol_ms": [],
            "cnn_comparison_avg_learning_per_symbol_ms": [],
            "cnn_comparison_avg_inference_per_symbol_ms": [],
            "packet_size_breakdown": [],
            "packet_id_breakdown": [],
            "samples_used": [],
            "bler_samples_used": [],
            "ai_bler_upper_95": [],
            "ai_minus_classical_ber_ci_low": [],
            "ai_minus_classical_ber_ci_high": [],
            "ai_minus_original_cnn_ber_ci_low": [],
            "ai_minus_original_cnn_ber_ci_high": [],
            "high_ber_condition": [],
            "reliable_bler_condition": [],
            "bong_supersedes": [],
            "noise_snr_db": [],
            "noise_sequence": [],
            "matched_block_samples": [],
            "channel_block_ids": [],
            "channel_blocks_observed": [],
            "channel_packet_index_min": [],
            "channel_packet_index_max": [],
            "unmatched_telemetry_dropped": [],
            "duplicate_matched_telemetry_dropped": [],
            "invalid_measured_evm_dropped": [],
            "waveform_packet_opportunities": [],
            "receiver_packet_misses": [],
            "receiver_packet_miss_rate": [],
            "edge_acquisition_misses": [],
            "paired_sample_gaps": [],
            "waveform_opportunity_source": [],
            "tx_slot_measurement": [],
            "waveform_candidate_records_in_span": [],
            "waveform_candidate_gaps_in_span": [],
            "waveform_candidate_records_outside_span": [],
            "backend_rejections_during_measurement": [],
            "l_sig_rejections_during_measurement": [],
            "classical_end_to_end_bler": [],
            "ai_end_to_end_bler": [],
            "original_cnn_end_to_end_bler": [],
            "coherence_packets_by_point": [],
            "channel_evolution_alpha_by_point": [],
            "start_target_snr_db": start_target_snr,
            "step_db": _SYNTHETIC_SCAN_STEP_DB,
            "coarse_step_db": _SYNTHETIC_SCAN_COARSE_STEP_DB,
            "coarse_bler_limit": _SYNTHETIC_SCAN_COARSE_BLER_LIMIT,
            "step_bler_metric": "maximum_LS_BONG_SGD_including_RF_slot_BLER_when_available",
            "endpoint_step_db": _SYNTHETIC_SCAN_ENDPOINT_STEP_DB,
            "end_bler_target": _SYNTHETIC_SCAN_END_BLER,
            "end_bler_metric": (
                "all_methods_bracket_10_15_20_percent_bler"
                if _SYNTHETIC_SCAN_REQUIRE_THRESHOLD_BRACKETS
                else "classical_bler_and_each_payload_method_bler"
                if _SYNTHETIC_SCAN_REQUIRE_PAYLOAD_CROSSINGS
                else "classical_bler"
            ),
            "min_trigger_rate_fraction": _SYNTHETIC_SCAN_MIN_TRIGGER_RATE_FRACTION,
            "end_bler_tolerance": _SYNTHETIC_SCAN_END_BLER_TOLERANCE,
            "sample_count_per_point": scan_sample_count,
            "max_points": self._synthetic_scan_setting("max_points", _SYNTHETIC_SCAN_MAX_POINTS),
            "drop_count_per_point": _SYNTHETIC_SCAN_DROP_COUNT,
            "packets_per_channel_block": scan_coherence_packets,
            "channel_blocks_per_point": int(math.ceil(
                scan_sample_count / scan_coherence_packets
            )),
            "high_ber_threshold": _SCAN_HIGH_BER_THRESHOLD,
            "bler_limit": _SCAN_BLER_LIMIT,
            "confidence_level": 0.95,
            "ber_definition": "pre_viterbi_coded_bits",
            "snr_point_tolerance_db": _SYNTHETIC_SNR_POINT_TOLERANCE_DB,
            "channel_profile": self._synthetic_scan_setting("channel_profile", _SYNTHETIC_SCAN_CHANNEL_PROFILE),
            "channel_seed": self._synthetic_scan_setting("channel_seed", _SYNTHETIC_SCAN_CHANNEL_SEED),
            "fading_mode": self._synthetic_scan_setting("fading_mode", _SYNTHETIC_SCAN_FADING_MODE),
            "coherence_packets": scan_coherence_packets,
            "channel_evolution_alpha": scan_evolution_alpha,
            "adaptation_warmup_packets": (
                0 if getattr(scan_bridge, "pilot_bong_enabled", False)
                else _SYNTHETIC_SCAN_ADAPTATION_PACKETS
            ),
            "adaptation_mode": (
                "same_frame_ltf_and_pilot_bong"
                if getattr(scan_bridge, "pilot_bong_enabled", False)
                else "legacy_warmup_then_frozen"
            ),
            "packet_size_quotas": scan_size_quotas,
            "packet_id_quotas": scan_packet_id_quotas,
            "channel_preset": self._synthetic_scan_setting("channel_preset", "hard_nonlinear_interference"),
            "settings_origin": "gui_channel" if getattr(self, "_gui_synthetic_scan_config", {}) else "automatic_sweep",
            "requested_end_snr_db": self._synthetic_scan_setting("end_snr_db", -1.0),
            "waveform_emulator_enabled": self._synthetic_scan_setting("waveform_emulator_enabled", True),
            "nonlinear_evm_pct": self._synthetic_scan_setting("nonlinear_evm_pct", _SYNTHETIC_SCAN_NONLINEAR_EVM_PCT),
            "nonlinear_ampm_deg": self._synthetic_scan_setting("nonlinear_ampm_deg", _SYNTHETIC_SCAN_NONLINEAR_AMPM_DEG),
            "nonlinear_memory_depth": self._synthetic_scan_setting("nonlinear_memory_depth", _SYNTHETIC_SCAN_NONLINEAR_MEMORY_DEPTH),
            "interference_sir_db": self._synthetic_scan_setting("interference_sir_db", _SYNTHETIC_SCAN_INTERFERENCE_SIR_DB),
            "interference_tone_offset_subcarriers": (
                self._synthetic_scan_setting("interference_tone_offset_subcarriers", _SYNTHETIC_SCAN_INTERFERENCE_TONE_OFFSET)
            ),
            "channel_application_order": [
                "waveform_tdl", "waveform_memory_polynomial",
                "waveform_narrowband_interference", "fft",
                "post_fft_awgn", "ls_and_frozen_cnn_y_over_h_branch",
                (
                    "shared_ls_ltf_inverse_pilot_branch"
                    if os.environ.get("WIFI_PILOT_LTF_FRONTEND", "lean") == "ls" else
                    "standalone_bong_lean_ltf_inverse_branch"
                    if os.environ.get("WIFI_LTF_BONG_MODE", "cnn") == "lean"
                    else "standalone_bong_ltf_cnn_inverse_branch"
                ),
                "per_symbol_pilot_phase_correction",
            ],
            "pilot_ltf_frontend": os.environ.get("WIFI_PILOT_LTF_FRONTEND", "lean"),
            "lsig_packet_policy": scoring_policy(),
            "noise_seed_strategy": "fixed_channel_decorrelated_awgn_per_point",
            "fixed_channel_across_points": True,
            "isolation_sample_count": _SYNTHETIC_ISOLATION_SAMPLE_COUNT,
            "channel_isolation_baselines": [],
            "channel_only_baseline": None,
            "partial_point": None,
            "stop_reason": None,
            "multipath_alpha_pct": scan_alpha_pct,
            "reflection_delay": scan_tau,
            "cfo": scan_cfo,
        }
        previous_training_suppressed = getattr(
            self, "_ai_training_suppressed", False
        )
        previous_inference_suppressed = getattr(
            self, "_ai_inference_suppressed", False
        )
        self._ai_training_suppressed = True
        self._ai_training_packet_budget = None
        self._ai_inference_suppressed = True
        scan_bridge = getattr(self, "_ai_bridge", None)
        if hasattr(self, "_ai_queue"):
            self._discard_pending_ai_jobs("synthetic scan checkpoint reset")
        if (
            scan_bridge is not None
            and hasattr(scan_bridge, "reset_adaptation_to_checkpoint")
        ):
            scan_bridge.reset_adaptation_to_checkpoint(
                f"start of {scan_id}"
            )
            self._ai_training_updates = 0
            self._ai_training_dropped = 0
        # Lightweight scan tests construct the controller without runtime
        # workers; production sessions always have the pairing lock/state.
        if hasattr(self, "_ai_lock"):
            self._reset_ber_accumulators("synthetic noise scan start")
        try:
            isolation_size_quotas = self._synthetic_scan_packet_size_quotas(
                _SYNTHETIC_ISOLATION_SAMPLE_COUNT
            )
            isolation_packet_id_quotas = self._synthetic_scan_packet_id_quotas(
                _SYNTHETIC_ISOLATION_SAMPLE_COUNT
            )
            isolation_scenarios = (
                {
                    "scenario": "bypass",
                    "channel_profile": "off",
                    "fading_mode": "static",
                    "waveform_emulator_enabled": False,
                    "nonlinear_evm_pct": 0.0,
                    "nonlinear_ampm_deg": 0.0,
                    "nonlinear_memory_depth": 0,
                },
                {
                    "scenario": "linear_nlos50",
                    "channel_profile": self._synthetic_scan_setting("channel_profile", _SYNTHETIC_SCAN_CHANNEL_PROFILE),
                    "fading_mode": self._synthetic_scan_setting("fading_mode", _SYNTHETIC_SCAN_FADING_MODE),
                    "waveform_emulator_enabled": True,
                    "nonlinear_evm_pct": 0.0,
                    "nonlinear_ampm_deg": 0.0,
                    "nonlinear_memory_depth": 0,
                },
                {
                    "scenario": "nonlinear_flat",
                    "channel_profile": "off",
                    "fading_mode": "static",
                    "waveform_emulator_enabled": True,
                    "nonlinear_evm_pct": self._synthetic_scan_setting("nonlinear_evm_pct", _SYNTHETIC_SCAN_NONLINEAR_EVM_PCT),
                    "nonlinear_ampm_deg": self._synthetic_scan_setting("nonlinear_ampm_deg", _SYNTHETIC_SCAN_NONLINEAR_AMPM_DEG),
                    "nonlinear_memory_depth": self._synthetic_scan_setting("nonlinear_memory_depth", _SYNTHETIC_SCAN_NONLINEAR_MEMORY_DEPTH),
                },
            )
            for scenario in isolation_scenarios:
                if self._ber_scan_stop_event.is_set():
                    break
                scan_evolution_alpha = min(1.0, max(0.0, float(getattr(
                    self, "_synthetic_scan_runtime_evolution_alpha",
                    scan_evolution_alpha,
                ))))
                self._ber_scan_results["coherence_packets"] = scan_coherence_packets
                self._ber_scan_results["channel_evolution_alpha"] = (
                    scan_evolution_alpha
                )
                self._ber_scan_results["packets_per_channel_block"] = (
                    scan_coherence_packets
                )
                self._ber_scan_results["channel_blocks_per_point"] = int(
                    math.ceil(scan_sample_count / scan_coherence_packets)
                )
                result = self._measure_synthetic_channel_only_baseline(
                    scan_id=scan_id,
                    context_snr_db=start_target_snr,
                    alpha_pct=scan_alpha_pct,
                    tau=scan_tau,
                    cfo=scan_cfo,
                    coherence_packets=scan_coherence_packets,
                    channel_evolution_alpha=scan_evolution_alpha,
                    sample_count=_SYNTHETIC_ISOLATION_SAMPLE_COUNT,
                    packet_size_quotas=isolation_size_quotas,
                    packet_id_quotas=isolation_packet_id_quotas,
                    **scenario,
                )
                if result is not None:
                    self._ber_scan_results["channel_isolation_baselines"].append(
                        result
                    )
                self._write_synthetic_scan_report()
                if result and result.get("status") == "waveform_channel_ack_failed":
                    self._ber_scan_results["stop_reason"] = (
                        "waveform_channel_ack_failed"
                    )
                    break
            if self._ber_scan_stop_event.is_set() or self._ber_scan_results.get(
                "stop_reason"
            ):
                return
            scan_evolution_alpha = min(1.0, max(0.0, float(getattr(
                self, "_synthetic_scan_runtime_evolution_alpha",
                scan_evolution_alpha,
            ))))
            self._ber_scan_results["coherence_packets"] = scan_coherence_packets
            self._ber_scan_results["channel_evolution_alpha"] = scan_evolution_alpha
            self._ber_scan_results["packets_per_channel_block"] = (
                scan_coherence_packets
            )
            self._ber_scan_results["channel_blocks_per_point"] = int(
                math.ceil(scan_sample_count / scan_coherence_packets)
            )
            self._ber_scan_results["channel_only_baseline"] = (
                self._measure_synthetic_channel_only_baseline(
                    scan_id=scan_id,
                    context_snr_db=start_target_snr,
                    alpha_pct=scan_alpha_pct,
                    tau=scan_tau,
                    cfo=scan_cfo,
                    coherence_packets=scan_coherence_packets,
                    channel_evolution_alpha=scan_evolution_alpha,
                    sample_count=scan_sample_count,
                    packet_size_quotas=scan_size_quotas,
                    packet_id_quotas=scan_packet_id_quotas,
                    interference_sir_db=self._synthetic_scan_setting("interference_sir_db", _SYNTHETIC_SCAN_INTERFERENCE_SIR_DB),
                    interference_tone_offset_subcarriers=(
                        self._synthetic_scan_setting("interference_tone_offset_subcarriers", _SYNTHETIC_SCAN_INTERFERENCE_TONE_OFFSET)
                    ),
                )
            )
            self._write_synthetic_scan_report()
            if _SYNTHETIC_SCAN_MIN_TRIGGER_RATE_FRACTION > 0.0:
                gate_rate = None
                expected_rate = None
                diag_path = (
                    self._run_folder / "txrx_diag.json"
                    if self._run_folder is not None else None
                )
                for _ in range(3):
                    try:
                        diag = json.loads(diag_path.read_text(encoding="utf-8"))
                        gate = diag.get("gate_diag") or {}
                        gate_rate = float(gate["trigger_rate_hz"])
                        expected_rate = float(
                            gate.get("expected_pps", diag["tx_rate_pps"])
                        )
                        if (math.isfinite(gate_rate) and gate_rate >= 0.0
                                and math.isfinite(expected_rate)
                                and expected_rate > 0.0):
                            break
                    except (AttributeError, OSError, ValueError, KeyError, TypeError):
                        pass
                    gate_rate = expected_rate = None
                    time.sleep(0.1)
                self._ber_scan_results["observed_gate_trigger_rate_hz"] = gate_rate
                self._ber_scan_results["expected_tx_rate_pps"] = expected_rate
                if gate_rate is None or expected_rate is None:
                    self._ber_scan_results["stop_reason"] = (
                        "observed_trigger_rate_unavailable"
                    )
                elif gate_rate < (
                    _SYNTHETIC_SCAN_MIN_TRIGGER_RATE_FRACTION * expected_rate
                ):
                    self._ber_scan_results["stop_reason"] = (
                        "observed_trigger_rate_below_threshold"
                    )
                if self._ber_scan_results.get("stop_reason"):
                    log.warning(
                        "Synthetic scan rate preflight failed: observed=%s Hz "
                        "expected=%s pps required_fraction=%.2f",
                        gate_rate, expected_rate,
                        _SYNTHETIC_SCAN_MIN_TRIGGER_RATE_FRACTION,
                    )
                    self._write_synthetic_scan_report()
                    return
            target_snr = start_target_snr
            previous_point_noise_snr = None
            previous_point_measured_snr = None
            noise_sequence = 0
            while target_snr >= self._synthetic_scan_setting("end_snr_db", -1.0) and not self._ber_scan_stop_event.is_set():
                self._ber_scan_results["coherence_packets"] = (
                    scan_coherence_packets
                )
                scan_evolution_alpha = float(getattr(
                    self, "_synthetic_scan_runtime_evolution_alpha",
                    scan_evolution_alpha,
                ))
                self._ber_scan_results["channel_evolution_alpha"] = (
                    scan_evolution_alpha
                )
                self._ber_scan_results["packets_per_channel_block"] = (
                    scan_coherence_packets
                )
                self._ber_scan_results["channel_blocks_per_point"] = int(
                    math.ceil(scan_sample_count / scan_coherence_packets)
                )
                self._ai_inference_suppressed = True
                noise_snr_db, tuned_snr = self._tune_noise_for_target_effective_snr(
                    target_snr,
                    initial_noise_snr_db=(
                        previous_point_noise_snr
                        + target_snr - previous_point_measured_snr
                        if previous_point_noise_snr is not None
                        and previous_point_measured_snr is not None
                        else None
                    ),
                    alpha_pct=scan_alpha_pct,
                    tau=scan_tau,
                    cfo=scan_cfo,
                    channel_profile=self._synthetic_scan_setting("channel_profile", _SYNTHETIC_SCAN_CHANNEL_PROFILE),
                    channel_seed=self._synthetic_scan_setting("channel_seed", _SYNTHETIC_SCAN_CHANNEL_SEED),
                    fading_mode=self._synthetic_scan_setting("fading_mode", _SYNTHETIC_SCAN_FADING_MODE),
                    coherence_packets=scan_coherence_packets,
                    channel_evolution_alpha=scan_evolution_alpha,
                    waveform_emulator_enabled=self._synthetic_scan_setting("waveform_emulator_enabled", True),
                    nonlinear_evm_pct=self._synthetic_scan_setting("nonlinear_evm_pct", _SYNTHETIC_SCAN_NONLINEAR_EVM_PCT),
                    nonlinear_ampm_deg=self._synthetic_scan_setting("nonlinear_ampm_deg", _SYNTHETIC_SCAN_NONLINEAR_AMPM_DEG),
                    nonlinear_memory_depth=self._synthetic_scan_setting("nonlinear_memory_depth", _SYNTHETIC_SCAN_NONLINEAR_MEMORY_DEPTH),
                    interference_sir_db=self._synthetic_scan_setting("interference_sir_db", _SYNTHETIC_SCAN_INTERFERENCE_SIR_DB),
                    interference_tone_offset_subcarriers=(
                        self._synthetic_scan_setting("interference_tone_offset_subcarriers", _SYNTHETIC_SCAN_INTERFERENCE_TONE_OFFSET)
                    ),
                )
                if self._ber_scan_stop_event.is_set():
                    break

                scan_bridge = getattr(self, "_ai_bridge", None)
                if scan_bridge is not None:
                    # Tuner packets belong to changing SNRs and must never hold
                    # up or contaminate the next averaged scan point.
                    if hasattr(self, "_ai_queue"):
                        self._discard_pending_ai_jobs(
                            "synthetic scan tuner boundary"
                        )
                    # Rewriting the configuration restarts the waveform-side
                    # seeded trajectory after tuner/backlog packets.
                    channel_acknowledged = self._set_channel_overlay_config_with_ack(
                        alpha_pct=scan_alpha_pct,
                        tau=scan_tau,
                        noise_snr_db=noise_snr_db,
                        cfo=scan_cfo,
                        reset_reason="synthetic scan waveform trajectory restart",
                        channel_profile=self._synthetic_scan_setting("channel_profile", _SYNTHETIC_SCAN_CHANNEL_PROFILE),
                        channel_seed=self._synthetic_scan_setting("channel_seed", _SYNTHETIC_SCAN_CHANNEL_SEED),
                        fading_mode=self._synthetic_scan_setting("fading_mode", _SYNTHETIC_SCAN_FADING_MODE),
                        coherence_packets=scan_coherence_packets,
                        channel_evolution_alpha=scan_evolution_alpha,
                        waveform_emulator_enabled=self._synthetic_scan_setting("waveform_emulator_enabled", True),
                        nonlinear_evm_pct=self._synthetic_scan_setting("nonlinear_evm_pct", _SYNTHETIC_SCAN_NONLINEAR_EVM_PCT),
                        nonlinear_ampm_deg=self._synthetic_scan_setting("nonlinear_ampm_deg", _SYNTHETIC_SCAN_NONLINEAR_AMPM_DEG),
                        nonlinear_memory_depth=self._synthetic_scan_setting("nonlinear_memory_depth", _SYNTHETIC_SCAN_NONLINEAR_MEMORY_DEPTH),
                        interference_sir_db=self._synthetic_scan_setting("interference_sir_db", _SYNTHETIC_SCAN_INTERFERENCE_SIR_DB),
                        interference_tone_offset_subcarriers=(
                            self._synthetic_scan_setting("interference_tone_offset_subcarriers", _SYNTHETIC_SCAN_INTERFERENCE_TONE_OFFSET)
                        ),
                    )
                    if not channel_acknowledged:
                        self._ber_scan_results["stop_reason"] = (
                            "waveform_channel_ack_failed"
                        )
                        self._ber_scan_results["partial_point"] = {
                            "target_snr_db": float(target_snr),
                            "noise_snr_db": noise_snr_db,
                            "reason": "waveform_channel_ack_failed",
                        }
                        self._write_synthetic_scan_report()
                        break
                    if hasattr(self, "_ai_queue"):
                        self._discard_pending_ai_jobs(
                            "synthetic scan waveform restart boundary"
                        )
                    scan_bridge.restart_channel_trajectory()
                    noise_sequence += 1
                    if hasattr(scan_bridge, "restart_noise_trajectory"):
                        scan_bridge.restart_noise_trajectory(noise_sequence)
                    if hasattr(scan_bridge, "reset_adaptation_to_checkpoint"):
                        scan_bridge.reset_adaptation_to_checkpoint(
                            f"synthetic point target={target_snr:.2f} dB"
                        )
                    scan_bridge.set_adaptation_context(
                        target_snr, scan_id=scan_id
                    )
                    self._reset_ber_accumulators(
                        "synthetic scan seeded trajectory restart"
                    )
                    self._prepare_synthetic_bong_for_measurement()
                    self._reset_ber_accumulators(
                        "synthetic scan post-adaptation measurement start"
                    )
                    self._ai_desync_suppressed_until_pid = getattr(
                        self, "_max_classical_pid", 0
                    )
                    self._ai_inference_suppressed = False

                ber_data = self._measure_synthetic_scan_point(
                    target_snr,
                    sample_count=scan_sample_count,
                    packet_size_quotas=scan_size_quotas,
                    packet_id_quotas=scan_packet_id_quotas,
                )
                self._ber_scan_results["partial_point"] = {
                    "target_snr_db": float(target_snr),
                    "noise_snr_db": noise_snr_db,
                    "coherence_packets": scan_coherence_packets,
                    "channel_evolution_alpha": scan_evolution_alpha,
                    **ber_data,
                }
                self._write_synthetic_scan_report()
                # A full fading window is scored once at its measured SNR.
                # Do not cherry-pick a remeasurement by BER or SNR-target error.
                from backend.measurement_policy import accept_measured_window
                try:
                    ber_data=accept_measured_window(ber_data,target_snr,scan_sample_count,
                        _SYNTHETIC_SNR_POINT_TOLERANCE_DB)
                except ValueError as exc:
                    self._ber_scan_results['stop_reason']='invalid_complete_measurement_window'
                    self._ber_scan_results['partial_point']=dict(ber_data,validation_error=str(exc))
                    self._write_synthetic_scan_report()
                    break
                measured_snr=float(ber_data['measured_snr_db'])
                snr_error_db=ber_data['snr_error_db']
                clean_link_ceiling=self._synthetic_scan_at_clean_link_ceiling(
                    target_snr,measured_snr,noise_snr_db)
                ber_data['snr_limited_by_clean_link']=clean_link_ceiling

                if int(ber_data.get("samples_used", 0)) >= scan_sample_count:
                    slot_check = ber_data.get("tx_slot_measurement") or {}
                    if ((os.environ.get("WIFI_REQUIRE_RF_SLOT_CLOCK", "0") == "1"
                            or (getattr(self, "_gui_synthetic_scan_config", {})
                                and getattr(getattr(self, "_cfg", None), "rx_transport", "") == "edge_udp"))
                            and not slot_check.get("valid")):
                        self._ber_scan_results["status"] = "measurement_invalid"
                        stop_reason = clock_check_stop_reason(slot_check)
                        self._ber_scan_results["stop_reason"] = stop_reason
                        self._ber_scan_results["partial_point"] = {
                            "target_snr_db": target_snr,
                            "reason": stop_reason,
                            "tx_slot_measurement": slot_check,
                            "measurement": ber_data,
                        }
                        log.error("Synthetic scan stopped: invalid RF slot clock: %s", slot_check)
                        self._write_synthetic_scan_report()
                        break
                    timing_snapshot = (
                        self.metrics_snapshot()
                        if hasattr(self, "_snapshot_seq") else {}
                    )
                    for key in (
                        "pilot_bong_avg_learning_per_symbol_ms",
                        "pilot_bong_avg_inference_per_symbol_ms",
                        "cnn_comparison_avg_learning_per_symbol_ms",
                        "cnn_comparison_avg_inference_per_symbol_ms",
                    ):
                        ber_data[key] = timing_snapshot.get(key)
                    self._ber_scan_results["target_snr_db"].append(float(target_snr))
                    self._ber_scan_results["measured_snr_db"].append(float(measured_snr))
                    self._record_preamble_snr_point(ber_data)
                    self._ber_scan_results["classical"].append(
                        ber_data.get("classical_ber", 0.0)
                    )
                    self._ber_scan_results["ai"].append(ber_data.get("ai_ber", 0.0))
                    self._ber_scan_results["original_cnn"].append(
                        ber_data.get("original_cnn_ber", 0.0)
                    )
                    self._ber_scan_results["ltf_only_ber"].append(
                        ber_data.get("ltf_only_ber")
                    )
                    self._ber_scan_results["ltf_only_bler"].append(
                        ber_data.get("ltf_only_bler")
                    )
                    self._ber_scan_results["ltf_only_bit_plane_errors"].append(
                        ber_data.get("ltf_only_bit_plane_errors", [])
                    )
                    self._ber_scan_results["ltf_only_bit_plane_totals"].append(
                        ber_data.get("ltf_only_bit_plane_totals", [])
                    )
                    self._ber_scan_results["ltf_only_ber_by_bit_plane"].append(
                        ber_data.get("ltf_only_ber_by_bit_plane", [])
                    )
                    for key in (
                        "pilot_phase_shadow_ber",
                        "pilot_phase_shadow_ber_by_bit_plane",
                        "pilot_phase_shadow_bit_plane_errors",
                        "pilot_phase_shadow_bit_plane_totals",
                    ):
                        self._ber_scan_results[key].append(
                            ber_data.get(key, {})
                        )
                    self._ber_scan_results[
                        "pilot_phase_shadow_best_strength"
                    ].append(ber_data.get("pilot_phase_shadow_best_strength"))
                    for key in (
                        "pilot_phase_live_strength_mean",
                        "pilot_phase_confidence_mean",
                        "pilot_residual_target_norm_mean",
                        "pilot_residual_target_norm_max",
                        "pilot_optimizer_learning",
                        "bong_sgd_pre_slicer_rms_delta",
                        "bong_sgd_pre_slicer_max_delta",
                        "bong_sgd_hard_bit_disagreements",
                        "bong_sgd_hard_bits_compared",
                        "bong_sgd_hard_bit_disagreement_rate",
                        "ltf_inverse_residual_strength_mean",
                        "ltf_inverse_residual_proposed_strength_mean",
                        "ltf_inverse_residual_acceptance_rate",
                        "ltf_inverse_validation_loss_mean",
                    ):
                        self._ber_scan_results[key].append(ber_data.get(key))
                    self._ber_scan_results["classical_bler"].append(
                        ber_data.get("classical_bler", 0.0)
                    )
                    self._ber_scan_results["ai_bler"].append(
                        ber_data.get("ai_bler", 0.0)
                    )
                    self._ber_scan_results["original_cnn_bler"].append(
                        ber_data.get("original_cnn_bler", 0.0)
                    )
                    for key in (
                        "pilot_bong_avg_learning_per_symbol_ms",
                        "pilot_bong_avg_inference_per_symbol_ms",
                        "cnn_comparison_avg_learning_per_symbol_ms",
                        "cnn_comparison_avg_inference_per_symbol_ms",
                    ):
                        self._ber_scan_results[key].append(ber_data.get(key))
                    self._ber_scan_results["packet_size_breakdown"].append(
                        ber_data.get("packet_size_breakdown", {})
                    )
                    self._ber_scan_results["packet_id_breakdown"].append(
                        ber_data.get("packet_id_breakdown", {})
                    )
                    for key in (
                        "samples_used",
                        "bler_samples_used",
                        "ai_bler_upper_95",
                        "ai_minus_classical_ber_ci_low",
                        "ai_minus_classical_ber_ci_high",
                        "ai_minus_original_cnn_ber_ci_low",
                        "ai_minus_original_cnn_ber_ci_high",
                        "high_ber_condition",
                        "reliable_bler_condition",
                        "bong_supersedes",
                        "matched_block_samples",
                        "channel_block_ids",
                        "channel_blocks_observed",
                        "channel_packet_index_min",
                        "channel_packet_index_max",
                        "unmatched_telemetry_dropped",
                        "duplicate_matched_telemetry_dropped",
                        "invalid_measured_evm_dropped",
                        "waveform_packet_opportunities",
                        "receiver_packet_misses",
                        "receiver_packet_miss_rate",
                        "edge_acquisition_misses",
                        "paired_sample_gaps",
                        "waveform_opportunity_source",
                        "tx_slot_measurement",
                        "waveform_candidate_records_in_span",
                        "waveform_candidate_gaps_in_span",
                        "waveform_candidate_records_outside_span",
                        "backend_rejections_during_measurement",
                        "l_sig_rejections_during_measurement",
                        "classical_end_to_end_bler",
                        "ai_end_to_end_bler",
                        "original_cnn_end_to_end_bler",
                        "snr_error_db",
                        "snr_limited_by_clean_link",
                    ):
                        self._ber_scan_results[key].append(ber_data.get(key))
                    self._ber_scan_results["noise_snr_db"].append(noise_snr_db)
                    self._ber_scan_results["noise_sequence"].append(
                        noise_sequence
                    )
                    self._ber_scan_results["coherence_packets_by_point"].append(
                        scan_coherence_packets
                    )
                    self._ber_scan_results[
                        "channel_evolution_alpha_by_point"
                    ].append(scan_evolution_alpha)
                    self._ber_scan_results["partial_point"] = None
                    self._write_synthetic_scan_report()
                    log.info(
                        "Synthetic scan target=%.2f measured=%.2f noise_snr=%s "
                        "samples=%d blocks=%d dropped=%d classical=%.6f ai=%.6f "
                        "original_cnn=%.6f classical_bler=%.3f "
                        "ai_bler=%.3f original_cnn_bler=%.3f",
                        target_snr,
                        measured_snr,
                        "off" if noise_snr_db is None else f"{noise_snr_db:.2f}",
                        ber_data.get("samples_used", 0),
                        int(ber_data.get("channel_blocks_observed", 0) or 0),
                        ber_data.get("samples_dropped", 0),
                        self._ber_scan_results["classical"][-1],
                        self._ber_scan_results["ai"][-1],
                        self._ber_scan_results["original_cnn"][-1],
                        self._ber_scan_results["classical_bler"][-1],
                        self._ber_scan_results["ai_bler"][-1],
                        self._ber_scan_results["original_cnn_bler"][-1],
                    )
                    if (
                        self._synthetic_scan_setting("max_points", _SYNTHETIC_SCAN_MAX_POINTS) > 0
                        and len(self._ber_scan_results["target_snr_db"])
                        >= self._synthetic_scan_setting("max_points", _SYNTHETIC_SCAN_MAX_POINTS)
                    ):
                        self._ber_scan_results["stop_reason"] = (
                            "requested_point_limit"
                        )
                        break
                    thresholds_bracketed = (
                        _SYNTHETIC_SCAN_REQUIRE_THRESHOLD_BRACKETS
                        and self._synthetic_scan_thresholds_bracketed(
                            self._ber_scan_results
                        )
                    )
                    if (thresholds_bracketed
                            or self._synthetic_scan_endpoint_reached(ber_data)):
                        if _SYNTHETIC_SCAN_REQUIRE_THRESHOLD_BRACKETS:
                            self._ber_scan_results["stop_reason"] = (
                                "all_methods_bracket_10_15_20_percent_bler"
                                if thresholds_bracketed
                                else "thresholds_unresolved_at_endpoint"
                            )
                        else:
                            self._ber_scan_results["stop_reason"] = (
                                "payload_methods_reached_20_percent_bler"
                                if _SYNTHETIC_SCAN_REQUIRE_PAYLOAD_CROSSINGS
                                else "adaptive_targets_and_any_method_bler_boundary_reached"
                            )
                        log.info(
                            "Synthetic scan stopping at BLER endpoints (%s): "
                            "classical=%.1f%% BONG=%.1f%% CNN=%.1f%%",
                            self._ber_scan_results["stop_reason"],
                            100.0 * float(ber_data.get("classical_bler", 0.0)),
                            100.0 * float(ber_data.get("ai_bler", 0.0)),
                            100.0 * float(ber_data.get("original_cnn_bler", 0.0)),
                        )
                        break
                    if noise_snr_db is not None and measured_snr is not None:
                        previous_point_noise_snr = float(noise_snr_db)
                        previous_point_measured_snr = float(measured_snr)
                else:
                    log.info(
                        "Synthetic scan incomplete at target=%.2f after retries "
                        "(%d samples after dropping %d)",
                        target_snr,
                        ber_data.get("samples_used", 0),
                        ber_data.get("samples_dropped", 0),
                    )
                    self._ber_scan_results["stop_reason"] = (
                        "insufficient_samples_after_retries"
                    )
                    break
                learned_bler = self._synthetic_scan_step_bler(ber_data)
                target_snr = self._next_synthetic_scan_target_snr(
                    target_snr, learned_bler, measured_snr,
                    bool(ber_data.get("snr_limited_by_clean_link")),
                )
            if (
                self._ber_scan_results["stop_reason"] is None
                and not self._ber_scan_stop_event.is_set()
                and target_snr < -1.0
            ):
                self._ber_scan_results["stop_reason"] = "target_floor_reached"
        finally:
            self._ai_training_suppressed = previous_training_suppressed
            self._ai_training_packet_budget = None
            self._ai_inference_suppressed = previous_inference_suppressed
            scan_bridge = getattr(self, "_ai_bridge", None)
            if scan_bridge is not None:
                scan_bridge.set_adaptation_context(None, scan_id=None)
            # Runtime fading always advances once per packet.
            original_overlay[8] = 1
            original_overlay[13] = min(1.0, max(0.0, float(getattr(
                self, "_synthetic_scan_runtime_evolution_alpha",
                original_overlay[13],
            ))))
            self._ber_scan_results["coherence_packets"] = original_overlay[8]
            self._ber_scan_results["channel_evolution_alpha"] = original_overlay[13]
            self._ber_scan_results["packets_per_channel_block"] = original_overlay[8]
            self._ber_scan_results["channel_blocks_per_point"] = int(math.ceil(
                scan_sample_count / original_overlay[8]
            ))
            self._set_channel_overlay_config(
                alpha_pct=int(original_overlay[0]),
                tau=int(original_overlay[1]),
                noise_snr_db=original_overlay[2],
                cfo=float(original_overlay[3]),
                reset_reason="synthetic noise scan restore",
                channel_profile=str(original_overlay[4]),
                channel_seed=int(original_overlay[5]),
                target_snr_db=original_overlay[6],
                fading_mode=str(original_overlay[7]),
                coherence_packets=int(original_overlay[8]),
                channel_evolution_alpha=float(original_overlay[13]),
                waveform_emulator_enabled=bool(original_overlay[9]),
                nonlinear_evm_pct=float(original_overlay[10]),
                nonlinear_ampm_deg=float(original_overlay[11]),
                nonlinear_memory_depth=int(original_overlay[12]),
                interference_sir_db=original_overlay[14],
                interference_tone_offset_subcarriers=float(original_overlay[15]),
            )
            if self._parallel_pilot_failure is not None:
                final_status = "incomplete"
            elif self._ber_scan_stop_event.is_set():
                final_status = "stopped"
            elif self._ber_scan_results.get("stop_reason") in {
                "adaptive_targets_and_any_method_bler_boundary_reached",
                "any_method_reached_configured_bler_endpoint",
                "payload_methods_reached_20_percent_bler",
                "all_methods_bracket_10_15_20_percent_bler",
            }:
                final_status = "completed"
            elif self._ber_scan_results.get("stop_reason") == "requested_point_limit":
                final_status = (
                    "incomplete" if _SYNTHETIC_SCAN_REQUIRE_THRESHOLD_BRACKETS
                    else "completed"
                )
            elif (self._ber_scan_results.get("stop_reason") == "target_floor_reached"
                  and not _SYNTHETIC_SCAN_REQUIRE_PAYLOAD_CROSSINGS):
                final_status = "completed"
            else:
                final_status = "incomplete"
            if (self._ber_scan_stop_event.is_set()
                    and self._parallel_pilot_failure is None):
                previous_reason = self._ber_scan_results.get("stop_reason")
                if previous_reason not in (None, "user_stopped"):
                    self._ber_scan_results["interrupted_detail"] = previous_reason
                self._ber_scan_results["stop_reason"] = "user_stopped"
            self._ber_scan_results["status"] = final_status
            self._write_synthetic_scan_report()
            if self._synthetic_scan_timing_count > 0:
                self._synthetic_scan_timing_frozen_avg_infer_pf = (
                    self._synthetic_scan_timing_sum_infer_pf / self._synthetic_scan_timing_count
                )
                self._synthetic_scan_timing_frozen_avg_train_pf = (
                    self._synthetic_scan_timing_sum_train_pf / self._synthetic_scan_timing_count
                )
            self._active_scan_type = None
            log.info("Synthetic noise scan %s", final_status)
            if final_status == "completed":
                event = getattr(self, "_auto_stop_requested", None)
                if event is None:
                    event = threading.Event()
                    self._auto_stop_requested = event
                event.set()
                log.info("Synthetic run complete; requested safe SDR shutdown")

    def _measure_synthetic_scan_point(
        self, target_snr: float, sample_count: int = _SYNTHETIC_SCAN_SAMPLE_COUNT,
        packet_size_quotas: Optional[Dict[int, int]] = None,
        packet_id_quotas: Optional[Dict[str, int]] = None,
    ) -> dict:
        """Retry only when transport stalls prevent a complete packet window."""
        best_data: dict = {}
        best_snr_error = float("inf")
        for attempt in range(1, _SYNTHETIC_SCAN_MAX_POINT_ATTEMPTS + 1):
            if self._ber_scan_stop_event.is_set():
                break
            if self._ber_scan_results is not None:
                self._ber_scan_results["partial_point"] = {
                    "target_snr_db": float(target_snr),
                    "samples_used": 0,
                    "samples_required": int(sample_count),
                    "attempt": int(attempt),
                }
            duration_s = _SYNTHETIC_SCAN_DURATION_S * (1.0 + 0.5 * (attempt - 1))
            measured = self._measure_ber(
                duration_s=duration_s,
                sample_count=sample_count,
                drop_count=_SYNTHETIC_SCAN_DROP_COUNT,
                packet_size_quotas=packet_size_quotas,
                packet_id_quotas=packet_id_quotas,
            )
            samples_used = int(measured.get("samples_used", 0))
            opportunities = measured.get("waveform_packet_opportunities")
            matched_samples = measured.get("matched_block_samples")
            if (
                samples_used >= sample_count
                and opportunities is not None
                and matched_samples is not None
                and (
                    int(opportunities) < samples_used
                    or len({
                        sample.get("channel_config_revision_ns")
                        for sample in matched_samples
                    }) != 1
                )
            ):
                log.warning(
                    "Synthetic scan target=%.2f attempt=%d/%d has "
                    "inconsistent waveform provenance: accepted=%d "
                    "opportunities=%s revisions=%s; retrying",
                    target_snr, attempt, _SYNTHETIC_SCAN_MAX_POINT_ATTEMPTS,
                    samples_used, opportunities,
                    sorted({
                        sample.get("channel_config_revision_ns")
                        for sample in matched_samples
                    }, key=str),
                )
                if attempt < _SYNTHETIC_SCAN_MAX_POINT_ATTEMPTS:
                    time.sleep(2.0)
                continue
            measured_snr = measured.get("measured_snr_db")
            snr_error = (
                abs(float(measured_snr) - float(target_snr))
                if measured_snr is not None else float("inf")
            )
            if (
                samples_used > int(best_data.get("samples_used", 0))
                or (
                    samples_used == int(best_data.get("samples_used", 0))
                    and snr_error < best_snr_error
                )
            ):
                best_data = measured
                best_snr_error = snr_error
            if samples_used >= sample_count:
                measured["snr_error_db"] = snr_error
                measured["snr_within_tolerance"] = (
                    snr_error <= _SYNTHETIC_SNR_POINT_TOLERANCE_DB
                )
                return measured
            log.warning(
                "Synthetic scan target=%.2f attempt=%d/%d collected=%d/%d "
                "invalid_evm=%d unmatched=%d duplicate=%d; retrying",
                target_snr,
                attempt,
                _SYNTHETIC_SCAN_MAX_POINT_ATTEMPTS,
                measured.get("samples_used", 0),
                sample_count,
                measured.get("invalid_measured_evm_dropped", 0),
                measured.get("unmatched_telemetry_dropped", 0),
                measured.get("duplicate_matched_telemetry_dropped", 0),
            )
            if attempt < _SYNTHETIC_SCAN_MAX_POINT_ATTEMPTS:
                time.sleep(2.0)
        if best_data:
            best_data["snr_error_db"] = best_snr_error
            best_data["snr_within_tolerance"] = False
        return best_data


    def _measure_synthetic_channel_only_baseline(
        self,
        *,
        scan_id: str,
        context_snr_db: float,
        alpha_pct: int,
        tau: int,
        cfo: float,
        coherence_packets: int,
        sample_count: int,
        packet_size_quotas: Optional[Dict[int, int]],
        packet_id_quotas: Optional[Dict[str, int]],
        channel_evolution_alpha: float = DEFAULT_CHANNEL_EVOLUTION_ALPHA,
        scenario: str = "combined_nlos50_nonlinear",
        channel_profile: str = _SYNTHETIC_SCAN_CHANNEL_PROFILE,
        fading_mode: str = _SYNTHETIC_SCAN_FADING_MODE,
        waveform_emulator_enabled: bool = True,
        nonlinear_evm_pct: float = _SYNTHETIC_SCAN_NONLINEAR_EVM_PCT,
        nonlinear_ampm_deg: float = _SYNTHETIC_SCAN_NONLINEAR_AMPM_DEG,
        nonlinear_memory_depth: int = _SYNTHETIC_SCAN_NONLINEAR_MEMORY_DEPTH,
        interference_sir_db: Optional[float] = None,
        interference_tone_offset_subcarriers: float = (
            _SYNTHETIC_SCAN_INTERFERENCE_TONE_OFFSET
        ),
    ) -> Optional[dict]:
        """Measure one channel-isolation scenario with synthetic AWGN disabled."""
        bridge = getattr(self, "_ai_bridge", None)
        if bridge is None or not hasattr(bridge, "restart_noise_trajectory"):
            return None
        self._ai_inference_suppressed = True
        acknowledged = self._set_channel_overlay_config_with_ack(
            alpha_pct=alpha_pct,
            tau=tau,
            noise_snr_db=None,
            cfo=cfo,
            reset_reason=f"synthetic isolation baseline: {scenario}",
            channel_profile=channel_profile,
            channel_seed=self._synthetic_scan_setting("channel_seed", _SYNTHETIC_SCAN_CHANNEL_SEED),
            fading_mode=fading_mode,
            coherence_packets=coherence_packets,
            channel_evolution_alpha=channel_evolution_alpha,
            waveform_emulator_enabled=waveform_emulator_enabled,
            nonlinear_evm_pct=nonlinear_evm_pct,
            nonlinear_ampm_deg=nonlinear_ampm_deg,
            nonlinear_memory_depth=nonlinear_memory_depth,
            interference_sir_db=interference_sir_db,
            interference_tone_offset_subcarriers=(
                interference_tone_offset_subcarriers
            ),
        )
        if not acknowledged:
            return {"status": "waveform_channel_ack_failed"}
        if hasattr(self, "_ai_queue"):
            self._discard_pending_ai_jobs(f"synthetic isolation baseline: {scenario}")
        bridge.restart_channel_trajectory()
        bridge.restart_noise_trajectory(sequence=0)
        bridge.set_adaptation_context(
            context_snr_db, scan_id=f"{scan_id}-{scenario}"
        )
        self._reset_ber_accumulators("synthetic channel-only baseline start")
        self._prepare_synthetic_bong_for_measurement()
        self._reset_ber_accumulators("synthetic channel-only measurement start")
        self._ai_inference_suppressed = False
        result = self._measure_ber(
            duration_s=_SYNTHETIC_SCAN_DURATION_S,
            sample_count=sample_count,
            drop_count=_SYNTHETIC_SCAN_DROP_COUNT,
            packet_size_quotas=packet_size_quotas,
            packet_id_quotas=packet_id_quotas,
            # The bypass isolation case disables the waveform emulator, so it
            # cannot publish channel telemetry. Exact provenance is required
            # for combined-channel SNR points, not diagnostic baselines.
            require_matched_telemetry=False,
        )
        self._ai_inference_suppressed = True
        result["status"] = (
            "completed"
            if int(result.get("samples_used", 0)) >= sample_count
            else "incomplete"
        )
        result["noise_snr_db"] = None
        result["noise_sequence"] = 0
        result.update({
            "scenario": scenario,
            "channel_profile": channel_profile,
            "fading_mode": fading_mode,
            "waveform_emulator_enabled": waveform_emulator_enabled,
            "nonlinear_evm_pct": nonlinear_evm_pct,
            "nonlinear_ampm_deg": nonlinear_ampm_deg,
            "nonlinear_memory_depth": nonlinear_memory_depth,
            "interference_sir_db": interference_sir_db,
            "interference_tone_offset_subcarriers": (
                interference_tone_offset_subcarriers
            ),
        })
        log.info(
            "Synthetic isolation baseline %s: samples=%d LS_BER=%.6f "
            "BONG_BER=%.6f LS_BLER=%.3f BONG_BLER=%.3f",
            scenario,
            result.get("samples_used", 0),
            result.get("classical_ber", 0.0),
            result.get("ai_ber", 0.0),
            result.get("classical_bler", 0.0),
            result.get("ai_bler", 0.0),
        )
        if hasattr(bridge, "reset_adaptation_to_checkpoint"):
            bridge.reset_adaptation_to_checkpoint(
                f"after synthetic isolation baseline: {scenario}"
            )
            self._ai_training_updates = 0
            self._ai_training_dropped = 0
        return result

    def _write_synthetic_scan_report(self) -> None:
        """Persist a machine-readable report and a compact evidence table."""
        if getattr(self, "_run_folder", None) is None or not self._ber_scan_results:
            return
        scan = self._ber_scan_results
        from backend.measurement_policy import report_metadata
        scan.update(report_metadata())
        snr_values = scan.get('measured_snr_db', [])
        rows = []
        columns = (
            "target_snr_db",
            "measured_snr_db",
            "primary_active_esn0_db",
            "preamble_snr",
            "snr_error_db",
            "snr_limited_by_clean_link",
            "noise_sequence",
            "classical",
            "ai",
            "original_cnn",
            "ltf_only_ber",
            "ltf_only_bler",
            "ltf_only_bit_plane_errors",
            "ltf_only_bit_plane_totals",
            "ltf_only_ber_by_bit_plane",
            "pilot_phase_shadow_ber",
            "pilot_phase_shadow_best_strength",
            "pilot_phase_shadow_ber_by_bit_plane",
            "pilot_phase_shadow_bit_plane_errors",
            "pilot_phase_shadow_bit_plane_totals",
            "pilot_phase_live_strength_mean",
            "pilot_phase_confidence_mean",
            "pilot_residual_target_norm_mean",
            "pilot_residual_target_norm_max",
            "pilot_optimizer_learning",
            "bong_sgd_pre_slicer_rms_delta",
            "bong_sgd_pre_slicer_max_delta",
            "bong_sgd_hard_bit_disagreements",
            "bong_sgd_hard_bits_compared",
            "bong_sgd_hard_bit_disagreement_rate",
            "ltf_inverse_residual_strength_mean",
            "ltf_inverse_residual_proposed_strength_mean",
            "ltf_inverse_residual_acceptance_rate",
            "ltf_inverse_validation_loss_mean",
            "classical_bler",
            "ai_bler",
            "original_cnn_bler",
            "pilot_bong_avg_learning_per_symbol_ms",
            "pilot_bong_avg_inference_per_symbol_ms",
            "cnn_comparison_avg_learning_per_symbol_ms",
            "cnn_comparison_avg_inference_per_symbol_ms",
            "samples_used",
            "ai_bler_upper_95",
            "ai_minus_classical_ber_ci_low",
            "ai_minus_classical_ber_ci_high",
            "ai_minus_original_cnn_ber_ci_low",
            "ai_minus_original_cnn_ber_ci_high",
            "high_ber_condition",
            "reliable_bler_condition",
            "bong_supersedes",
            "matched_block_samples",
            "channel_block_ids",
            "channel_blocks_observed",
            "channel_packet_index_min",
            "channel_packet_index_max",
            "unmatched_telemetry_dropped",
            "duplicate_matched_telemetry_dropped",
            "invalid_measured_evm_dropped",
            "waveform_packet_opportunities",
            "receiver_packet_misses",
            "receiver_packet_miss_rate",
            "edge_acquisition_misses",
            "paired_sample_gaps",
            "waveform_opportunity_source",
            "tx_slot_measurement",
            "waveform_candidate_records_in_span",
            "waveform_candidate_gaps_in_span",
            "waveform_candidate_records_outside_span",
            "backend_rejections_during_measurement",
            "l_sig_rejections_during_measurement",
            "classical_end_to_end_bler",
            "ai_end_to_end_bler",
            "original_cnn_end_to_end_bler",
            "coherence_packets_by_point",
            "channel_evolution_alpha_by_point",
        )
        report_rows = []
        for index in range(len(snr_values)):
            row = {
                key: (
                    scan.get(key, [])[index]
                    if index < len(scan.get(key, [])) else None
                )
                for key in columns
            }
            rows.append(row)
            report_row = dict(row)
            breakdowns = scan.get("packet_size_breakdown", [])
            report_row["packet_size_breakdown"] = (
                breakdowns[index] if index < len(breakdowns) else {}
            )
            payload_breakdowns = scan.get("packet_id_breakdown", [])
            report_row["packet_id_breakdown"] = (
                payload_breakdowns[index]
                if index < len(payload_breakdowns) else {}
            )
            report_rows.append(report_row)

        report = {
            "schema_version": "1.2",
            "criteria": {
                "high_ber": f"classical BER >= {_SCAN_HIGH_BER_THRESHOLD}",
                "reliable_link": (
                    f"BONG BLER 95% upper bound < {_SCAN_BLER_LIMIT}"
                ),
                "statistical_dominance": (
                    "paired bootstrap 95% upper bounds for BONG-minus-LS and "
                    "BONG-minus-CNN BER are both below zero"
                ),
            },
            "scan": {
                key: scan.get(key)
                for key in (
                    "status", "scan_id", "stop_reason", "interrupted_detail",
                    "worker_failure_detail",
                    "step_db",
                    "sample_count_per_point",
                    "isolation_sample_count",
                    "drop_count_per_point", "packets_per_channel_block",
                    "channel_blocks_per_point", "multipath_alpha_pct",
                    "reflection_delay", "cfo", "channel_profile",
                    "channel_seed", "fading_mode", "coherence_packets",
                    "channel_evolution_alpha",
                    "channel_preset",
                    "adaptation_warmup_packets",
                    "packet_size_quotas", "packet_id_quotas",
                    "waveform_emulator_enabled",
                    "ber_definition", "snr_point_tolerance_db",
                    "noise_seed_strategy",
                    "fixed_channel_across_points",
                    "nonlinear_evm_pct", "nonlinear_ampm_deg",
                    "nonlinear_memory_depth", "interference_sir_db",
                    "interference_tone_offset_subcarriers",
                    "channel_application_order",
                )
            },
            "partial_point": scan.get("partial_point"),
            "channel_only_baseline": scan.get("channel_only_baseline"),
            "channel_isolation_baselines": scan.get(
                "channel_isolation_baselines", []
            ),
            "dominance_point_count": sum(
                bool(row["bong_supersedes"]) for row in rows
            ),
            "points": report_rows,
            "performance": self._synthetic_scan_performance_snapshot(),
        }
        report['scan'].update(report_metadata())
        json_path = self._run_folder / 'synthetic_noise_evidence.json'
        json_temp = json_path.with_suffix(".json.tmp")
        json_temp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        _replace_synthetic_scan_artifact(json_temp, json_path)

        csv_path = self._run_folder / "synthetic_noise_evidence.csv"
        csv_temp = csv_path.with_suffix(".csv.tmp")
        with csv_temp.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        _replace_synthetic_scan_artifact(csv_temp, csv_path)

        baseline_columns = (
            "status", "measured_snr_db", "samples_used", "noise_snr_db",
            "classical_ber", "ai_ber", "original_cnn_ber",
            "classical_bler", "ai_bler", "original_cnn_bler",
        )
        baseline_path = (
            self._run_folder / "synthetic_noise_channel_only_evidence.csv"
        )
        baseline_temp = baseline_path.with_suffix(".csv.tmp")
        baseline = scan.get("channel_only_baseline") or {}
        with baseline_temp.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=baseline_columns)
            writer.writeheader()
            if baseline:
                writer.writerow({
                    key: baseline.get(key) for key in baseline_columns
                })
        _replace_synthetic_scan_artifact(baseline_temp, baseline_path)

        isolation_columns = (
            "scenario", "status", "channel_profile", "fading_mode",
            "waveform_emulator_enabled", "nonlinear_evm_pct",
            "nonlinear_ampm_deg", "nonlinear_memory_depth",
            "measured_snr_db", "samples_used", "classical_ber", "ai_ber",
            "original_cnn_ber", "classical_bler", "ai_bler",
            "original_cnn_bler",
        )
        isolation_path = (
            self._run_folder / "synthetic_noise_channel_isolation_evidence.csv"
        )
        isolation_temp = isolation_path.with_suffix(".csv.tmp")
        with isolation_temp.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=isolation_columns)
            writer.writeheader()
            for isolation in scan.get("channel_isolation_baselines", []):
                writer.writerow({
                    key: isolation.get(key) for key in isolation_columns
                })
        _replace_synthetic_scan_artifact(isolation_temp, isolation_path)

        size_columns = (
            "target_snr_db", "measured_snr_db", "frame_bytes", "samples_used",
            "classical_ber", "ai_ber", "original_cnn_ber", "classical_bler",
            "ai_bler", "original_cnn_bler",
            "classical_bit_errors", "classical_total_bits",
            "ai_bit_errors", "ai_total_bits", "original_cnn_bit_errors",
            "original_cnn_total_bits",
            "classical_viterbi_path_metric_sum",
            "classical_post_viterbi_bit_errors",
            "classical_post_viterbi_total_bits",
            "ai_viterbi_path_metric_sum",
            "ai_post_viterbi_bit_errors", "ai_post_viterbi_total_bits",
            "original_cnn_viterbi_path_metric_sum",
            "original_cnn_post_viterbi_bit_errors",
            "original_cnn_post_viterbi_total_bits",
        )
        size_path = self._run_folder / "synthetic_noise_packet_size_evidence.csv"
        size_temp = size_path.with_suffix(".csv.tmp")
        with size_temp.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=size_columns)
            writer.writeheader()
            for index, breakdown in enumerate(scan.get("packet_size_breakdown", [])):
                for values in (breakdown or {}).values():
                    writer.writerow({
                        "target_snr_db": (
                            scan.get("target_snr_db", [])[index]
                            if index < len(scan.get("target_snr_db", [])) else None
                        ),
                        "measured_snr_db": (
                            snr_values[index] if index < len(snr_values) else None
                        ),
                        **{key: values.get(key) for key in size_columns[2:]},
                    })
        _replace_synthetic_scan_artifact(size_temp, size_path)

        payload_columns = (
            "target_snr_db", "measured_snr_db", "tx_packet_id",
            "loop_index", "frame_bytes", "samples_used",
            "classical_ber", "ai_ber", "original_cnn_ber",
            "classical_bler", "ai_bler", "original_cnn_bler",
            "classical_l_sig_failures", "bong_l_sig_failures",
            "sgd_l_sig_failures", "ber_scoring_policy",
            "classical_bit_errors", "classical_total_bits",
            "ai_bit_errors", "ai_total_bits", "original_cnn_bit_errors",
            "original_cnn_total_bits",
            "classical_pre_viterbi_bit_errors",
            "classical_pre_viterbi_total_bits",
            "ai_pre_viterbi_bit_errors", "ai_pre_viterbi_total_bits",
            "original_cnn_pre_viterbi_bit_errors",
            "original_cnn_pre_viterbi_total_bits",
            "classical_post_viterbi_bit_errors",
            "classical_post_viterbi_total_bits",
            "ai_post_viterbi_bit_errors", "ai_post_viterbi_total_bits",
            "original_cnn_post_viterbi_bit_errors",
            "original_cnn_post_viterbi_total_bits",
        )
        payload_path = self._run_folder / "synthetic_noise_packet_id_evidence.csv"
        payload_temp = payload_path.with_suffix(".csv.tmp")
        with payload_temp.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=payload_columns)
            writer.writeheader()
            for index, breakdown in enumerate(scan.get("packet_id_breakdown", [])):
                for values in (breakdown or {}).values():
                    writer.writerow({
                        "target_snr_db": (
                            scan.get("target_snr_db", [])[index]
                            if index < len(scan.get("target_snr_db", [])) else None
                        ),
                        "measured_snr_db": (
                            snr_values[index] if index < len(snr_values) else None
                        ),
                        **{key: values.get(key) for key in payload_columns[2:]},
                    })
        _replace_synthetic_scan_artifact(payload_temp, payload_path)
        channel_path = self._run_folder / "synthetic_noise_channel_config.json"
        channel_temp = channel_path.with_suffix(".json.tmp")
        channel_temp.write_text(
            json.dumps(report["scan"], indent=2) + "\n", encoding="utf-8"
        )
        _replace_synthetic_scan_artifact(channel_temp, channel_path)
        log.info("Synthetic scan evidence report written to %s", json_path)

    def _synthetic_scan_performance_snapshot(self) -> Dict[str, Any]:
        """Return bounded runtime diagnostics needed to validate scan timing."""
        try:
            snap = self.metrics_snapshot()
        except (AttributeError, TypeError):
            return {"available": False}
        keys = (
            "timing_avg_inference_ms", "timing_avg_training_ms",
            "timing_packet_count", "timing_packet_last_airtime_us",
            "timing_packet_reference_budget_us",
            "timing_packet_last_service_ms", "timing_packet_avg_service_ms",
            "timing_packet_p95_service_ms", "timing_packet_max_service_ms",
            "timing_packet_last_latency_ms", "timing_packet_avg_latency_ms",
            "timing_packet_p95_latency_ms", "timing_packet_max_latency_ms",
            "timing_avg_inference_per_frame_ms",
            "timing_avg_training_per_frame_ms", "timing_percentiles",
            "timing_training_stages", "ai_queue_depth",
            "ai_packets_dropped", "ls_fec_parallel_count",
            "ls_fec_local_fallback_count", "ls_fec_worker_requested_cpu",
            "parallel_pilot_packet_count", "parallel_pilot_enabled",
            "parallel_pilot_failure", "parallel_pilot_avg_input_copy_ms",
            "parallel_pilot_avg_join_ms",
            "parallel_pilot_avg_bong_service_ms",
            "parallel_pilot_avg_sgd_service_ms",
            "ai_training_queue_depth", "ai_inference_queue_wait_avg_ms",
            "ai_inference_queue_wait_max_ms", "ai_training_queue_wait_avg_ms",
            "ai_training_queue_wait_max_ms", "ai_packets_processed",
            "ai_training_updates", "ai_training_dropped", "zmq_diag",
            "ai_training_updates_published",
            "successful_bong_adaptations", "ai_training_loss_series",
            "ai_training_updates_rejected",
            "ai_training_gate_evaluations",
            "ai_adaptation_gate_config", "ai_adaptation_gate_series",
            "cnn_comparison_mode", "cnn_comparison_label",
            "pilot_bong_last_learning_per_symbol_ms",
            "pilot_bong_avg_learning_per_symbol_ms",
            "pilot_bong_last_inference_per_symbol_ms",
            "pilot_bong_avg_inference_per_symbol_ms",
            "cnn_comparison_last_learning_per_symbol_ms",
            "cnn_comparison_avg_learning_per_symbol_ms",
            "cnn_comparison_last_inference_per_symbol_ms",
            "cnn_comparison_avg_inference_per_symbol_ms",
        )
        result = {key: snap.get(key) for key in keys}
        result.update({key: value for key, value in snap.items()
                       if key.startswith("timing_host_")})
        result["configured_tx_rate_pps"] = (
            float(self._cfg.tx_rate_pps)
            if getattr(self, "_cfg", None) is not None else None
        )
        result["timing_definition"] = (
            "Packet service is AI-worker start through completed FEC decode; "
            "it includes the comparison branches and bookkeeping. Packet "
            "latency additionally includes AI queue wait. These host times "
            "exclude RF capture and are measured per decoded packet. "
            "Pilot optimizer timing remains a per-symbol diagnostic."
        )
        if getattr(self, "_run_folder", None) is not None:
            try:
                txrx_diag = json.loads(
                    (self._run_folder / "txrx_diag.json").read_text(
                        encoding="utf-8"
                    )
                )
                edge = txrx_diag.get("edge_udp", {})
                result["edge_udp"] = {
                    key: edge.get(key)
                    for key in (
                        "candidates_reassembled", "candidates_completed",
                        "candidates_emitted", "samples_emitted", "queue_drops",
                        "stale_queue_drops", "queue_age_ms_average",
                        "queue_age_ms_maximum", "completed_queue_capacity",
                        "completed_queue_policy",
                        "candidate_sequence_gaps", "completed_queue_depth",
                        "partial_assemblies", "arm_ltf_passed", "arm_overruns",
                        "arm_udp_errors",
                    )
                }
                process = txrx_diag.get("performance", {})
                result["txrx_process"] = {
                    key: process.get(key)
                    for key in (
                        "elapsed_s", "process_cpu_percent",
                        "process_cpu_percent_average",
                        "process_cpu_percent_maximum",
                    )
                }
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                result["edge_udp"] = {"available": False}
        return result

    def _synthetic_scan_start_snr_db(self) -> float:
        """Return a high-SNR shoulder before descending through the waterfall."""
        gui_start = self._synthetic_scan_setting("start_snr_db", None)
        if gui_start is not None:
            return float(gui_start)
        configured_start = os.environ.get("WIFI_SYNTHETIC_SCAN_START_SNR_DB")
        if configured_start is not None:
            value = float(configured_start)
            if not math.isfinite(value) or not 0.0 <= value <= SCAN_MAX_SNR_DB:
                raise ValueError(
                    f"WIFI_SYNTHETIC_SCAN_START_SNR_DB must be finite and in [0, {SCAN_MAX_SNR_DB:g}]"
                )
            return value
        modulation = getattr(getattr(self, "_cfg", None), "modulation", None)
        from backend.synthetic_scan_settings import scan_defaults
        return scan_defaults(modulation)["start_snr_db"]

    @staticmethod
    def _synthetic_scan_step_bler(ber_data: dict) -> float:
        """Only skip ahead when every receiver is in the low-error region."""
        values = []
        for key in ("classical_bler", "ai_bler", "original_cnn_bler"):
            value = ber_data.get(key)
            if value is None:
                return math.inf
            values.append(float(value))
        for key in ("classical_end_to_end_bler", "ai_end_to_end_bler",
                    "original_cnn_end_to_end_bler"):
            if ber_data.get(key) is not None:
                values.append(float(ber_data[key]))
        if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in values):
            return math.inf
        return max(values)

    @staticmethod
    def _next_synthetic_scan_target_snr(
        target_snr: float, learned_bler: float,
        measured_snr: Optional[float], clean_link_ceiling: bool,
    ) -> float:
        if 0.0 <= learned_bler < _SYNTHETIC_SCAN_COARSE_BLER_LIMIT:
            step = _SYNTHETIC_SCAN_COARSE_STEP_DB
        elif learned_bler >= _SYNTHETIC_SCAN_ENDPOINT_REFINEMENT_BLER:
            step = _SYNTHETIC_SCAN_ENDPOINT_STEP_DB
        else:
            step = _SYNTHETIC_SCAN_STEP_DB
        next_target = float(target_snr) - step
        if clean_link_ceiling and measured_snr is not None:
            # Preserve one clean-link observation, then skip unattainable
            # requested SNRs that would repeat the same measured ceiling.
            ceiling_grid_target = (
                math.floor(float(measured_snr) / step) * step
            )
            next_target = min(next_target, ceiling_grid_target)
        return next_target

    def _synthetic_scan_packet_size_quotas(
        self, sample_count: int,
    ) -> Optional[Dict[int, int]]:
        """Split a point evenly across every transmitted PSDU size."""
        plan = getattr(self, "_tx_plan", None)
        if plan is None or not getattr(plan, "packet_loop", None):
            return None
        from metrics.codebook import MAC_OVERHEAD
        sizes = sorted({
            len(packet.payload_bytes) + MAC_OVERHEAD
            for packet in plan.packet_loop
        })
        if not sizes:
            return None
        base, remainder = divmod(int(sample_count), len(sizes))
        return {
            int(frame_bytes): base + (1 if index < remainder else 0)
            for index, frame_bytes in enumerate(sizes)
        }

    def _synthetic_scan_packet_id_quotas(
        self, sample_count: int,
    ) -> Optional[Dict[str, int]]:
        """Balance every scan point across the transmitted payload identities."""
        plan = getattr(self, "_tx_plan", None)
        if plan is None or not getattr(plan, "packet_loop", None):
            return None
        packet_ids = [
            str(packet.packet_id) for packet in plan.packet_loop
            if getattr(packet, "packet_id", None)
        ]
        if not packet_ids:
            return None
        base, remainder = divmod(int(sample_count), len(packet_ids))
        return {
            packet_id: base + (1 if index < remainder else 0)
            for index, packet_id in enumerate(packet_ids)
        }

    def _synthetic_scan_coherence_packets(self) -> int:
        """Advance the synthetic channel once per packet."""
        return _SYNTHETIC_SCAN_COHERENCE_PACKETS

    def _synthetic_scan_evolution_alpha(self) -> float:
        """Use an explicit scan override, otherwise the hard-profile default."""
        value = float(self._synthetic_scan_setting("channel_evolution_alpha", getattr(
            self, "_synthetic_scan_requested_evolution_alpha",
            _SYNTHETIC_SCAN_CHANNEL_EVOLUTION_ALPHA,
        )))
        if not 0.0 <= value <= 1.0:
            raise ValueError("Synthetic scan channel evolution alpha must be in [0, 1]")
        return value

    @staticmethod
    def _synthetic_scan_bler_saturated(ber_data: dict) -> bool:
        """Return True when every plotted receiver has BLER equal to one."""
        return all(
            float(ber_data.get(key, 0.0)) >= 1.0
            for key in (
                "classical_bler",
                "ai_bler",
                "original_cnn_bler",
            )
        )

    def _synthetic_scan_endpoint_reached(self, ber_data: dict) -> bool:
        """Use LS, CNN-SGD and CNN-BONG on one complete 100-packet block."""
        from cnn_live.scan_endpoint import endpoint_metrics,reached
        metrics=endpoint_metrics(ber_data)
        self._ber_scan_results['endpoint_last_bler']=metrics
        self._ber_scan_results['endpoint_reached_methods']=[m for m,v in metrics.items() if v>_SYNTHETIC_SCAN_END_BLER]
        self._ber_scan_results['endpoint_adaptive_10_percent']={m:metrics[m]>=.1 for m in ('CNN_SGD','CNN_BONG')}
        return reached(metrics,_SYNTHETIC_SCAN_END_BLER)

    @staticmethod
    def _synthetic_scan_thresholds_bracketed(scan: dict) -> bool:
        """Require a high-SNR low-BLER and low-SNR high-BLER observation.

        The sweep uses one fixed PSDU length.  An exact threshold observation
        alone is insufficient: it cannot establish the direction of a crossing.
        """
        snrs = scan.get("measured_snr_db", [])
        for field in ("classical_bler", "ai_bler", "original_cnn_bler"):
            values = scan.get(field, [])
            observations = [
                (float(snr), float(bler))
                for snr, bler in zip(snrs, values)
                if snr is not None and bler is not None
                and math.isfinite(float(snr)) and math.isfinite(float(bler))
            ]
            # Bracketing the lowest and highest targets also brackets 15%.
            if not any(
                high_snr > low_snr and high_bler < 0.10 and low_bler > 0.20
                for high_snr, high_bler in observations
                for low_snr, low_bler in observations
            ):
                return False
        return True

    @staticmethod
    def _synthetic_scan_at_clean_link_ceiling(
        target_snr: float,
        measured_snr: Optional[float],
        noise_snr_db: Optional[float],
    ) -> bool:
        """Accept the best physical SNR when no more synthetic noise can be removed."""
        if measured_snr is None or noise_snr_db is None:
            return False
        return (
            float(noise_snr_db) >= _SYNTHETIC_NOISE_MAX_DB
            and float(measured_snr) < float(target_snr)
        )


    def _tune_noise_for_target_effective_snr(
        self,
        target_snr: float,
        initial_noise_snr_db: Optional[float] = None,
        alpha_pct: int = 0,
        tau: int = 4,
        cfo: float = 0.0,
        channel_profile: str = "off",
        channel_seed: int = 80211,
        fading_mode: str = "static",
        coherence_packets: int = DEFAULT_CHANNEL_HOLD_PACKETS,
        channel_evolution_alpha: float = DEFAULT_CHANNEL_EVOLUTION_ALPHA,
        waveform_emulator_enabled: bool = False,
        nonlinear_evm_pct: float = 0.0,
        nonlinear_ampm_deg: float = 0.0,
        nonlinear_memory_depth: int = 0,
        interference_sir_db: Optional[float] = None,
        interference_tone_offset_subcarriers: float = 7.25,
    ) -> tuple[Optional[float], Optional[float]]:
        """Tune AWGN while keeping the selected GUI channel impairments fixed."""
        start_noise = max(
            _SYNTHETIC_NOISE_MIN_DB,
            min(
                _SYNTHETIC_NOISE_MAX_DB,
                round(float(
                    target_snr if initial_noise_snr_db is None
                    else initial_noise_snr_db
                ) * 2.0) / 2.0,
            ),
        )
        noise_snr_db = float(start_noise)
        tuned_snr: Optional[float] = None
        active_noise_snr_db = noise_snr_db
        best_noise_snr_db: Optional[float] = None
        best_measured_snr: Optional[float] = None
        best_error_db = float("inf")

        tried_noise_levels = set()
        while not self._ber_scan_stop_event.is_set():
            if noise_snr_db in tried_noise_levels:
                break
            tried_noise_levels.add(noise_snr_db)
            self._set_channel_overlay_config(
                alpha_pct=int(alpha_pct),
                tau=int(tau),
                noise_snr_db=noise_snr_db,
                cfo=float(cfo),
                reset_reason="synthetic noise scan step",
                channel_profile=channel_profile,
                channel_seed=channel_seed,
                fading_mode=fading_mode,
                coherence_packets=coherence_packets,
                channel_evolution_alpha=channel_evolution_alpha,
                waveform_emulator_enabled=waveform_emulator_enabled,
                nonlinear_evm_pct=nonlinear_evm_pct,
                nonlinear_ampm_deg=nonlinear_ampm_deg,
                nonlinear_memory_depth=nonlinear_memory_depth,
                interference_sir_db=interference_sir_db,
                interference_tone_offset_subcarriers=(
                    interference_tone_offset_subcarriers
                ),
                reset_ber_metrics=False,
            )
            active_noise_snr_db = noise_snr_db
            before_classical_count = getattr(
                self, "_classical_computed_count", None
            )
            time.sleep(1.5)
            snapshot = self.metrics_snapshot()
            if before_classical_count is not None:
                freshness_deadline = time.monotonic() + 3.0
                while (
                    int(snapshot.get("classical_computed_count", 0))
                    <= int(before_classical_count)
                    and not self._ber_scan_stop_event.is_set()
                    and time.monotonic() < freshness_deadline
                ):
                    time.sleep(0.1)
                    snapshot = self.metrics_snapshot()
                if (
                    int(snapshot.get("classical_computed_count", 0))
                    <= int(before_classical_count)
                ):
                    log.error(
                        "Synthetic noise retune aborted: no fresh receiver packet "
                        "after noise_snr=%.2f (classical_count=%s)",
                        noise_snr_db,
                        before_classical_count,
                    )
                    results = getattr(self, "_ber_scan_results", None)
                    if isinstance(results, dict) and results.get("stop_reason") is None:
                        results["stop_reason"] = "receiver_stalled_during_tuning"
                    return active_noise_snr_db, None
            tuned_snr = self._snapshot_scan_snr(snapshot)
            log.info(
                "Synthetic noise retune: target=%.2f noise_snr=%.2f "
                "measured=%.2f alpha=%d%% tau=%d cfo=%.3f",
                target_snr,
                noise_snr_db,
                tuned_snr if tuned_snr is not None else float("nan"),
                int(alpha_pct), int(tau), float(cfo),
            )
            if tuned_snr is None:
                next_noise_snr_db = noise_snr_db - 0.5
            else:
                error_db = float(tuned_snr) - float(target_snr)
                if abs(error_db) < best_error_db:
                    best_error_db = abs(error_db)
                    best_noise_snr_db = noise_snr_db
                    best_measured_snr = tuned_snr
                if abs(error_db) <= _SYNTHETIC_SNR_TUNE_TOLERANCE_DB:
                    return noise_snr_db, tuned_snr
                # A larger configured AWGN SNR adds less noise and raises the
                # measured effective SNR; a smaller value does the opposite.
                next_noise_snr_db = noise_snr_db + (-0.5 if error_db > 0.0 else 0.5)

            noise_snr_db = max(
                _SYNTHETIC_NOISE_MIN_DB,
                min(_SYNTHETIC_NOISE_MAX_DB, next_noise_snr_db),
            )
            if noise_snr_db in tried_noise_levels:
                break

        if self._ber_scan_stop_event.is_set() or best_noise_snr_db is None:
            return active_noise_snr_db, tuned_snr

        if best_noise_snr_db != active_noise_snr_db:
            self._set_channel_overlay_config(
                alpha_pct=int(alpha_pct),
                tau=int(tau),
                noise_snr_db=best_noise_snr_db,
                cfo=float(cfo),
                reset_reason="synthetic noise scan best candidate",
                channel_profile=channel_profile,
                channel_seed=channel_seed,
                fading_mode=fading_mode,
                coherence_packets=coherence_packets,
                channel_evolution_alpha=channel_evolution_alpha,
                waveform_emulator_enabled=waveform_emulator_enabled,
                nonlinear_evm_pct=nonlinear_evm_pct,
                nonlinear_ampm_deg=nonlinear_ampm_deg,
                nonlinear_memory_depth=nonlinear_memory_depth,
                interference_sir_db=interference_sir_db,
                interference_tone_offset_subcarriers=(
                    interference_tone_offset_subcarriers
                ),
                reset_ber_metrics=False,
            )
            active_noise_snr_db = best_noise_snr_db
            time.sleep(1.5)
            best_measured_snr = self._snapshot_scan_snr(self.metrics_snapshot())
            log.info(
                "Synthetic noise retune selected best candidate: target=%.2f "
                "noise_snr=%.2f measured=%.2f",
                target_snr,
                active_noise_snr_db,
                (
                    best_measured_snr
                    if best_measured_snr is not None
                    else float("nan")
                ),
            )

        return active_noise_snr_db, best_measured_snr

    def _apply_gains(self, tx_atten: float, rx_gain: float, ltf_threshold: float) -> None:
        """Apply TX attenuation and RX gain via control file."""
        if self._run_folder is None:
            return
        control_file = self._run_folder / "tx_control.json"
        self._live_tx_atten_db = float(tx_atten)
        self._live_rx_gain_db = float(rx_gain)
        print(
            f"[BER-SCAN] Applying gains: TX atten={tx_atten:.2f} dB  "
            f"TX power={-tx_atten:.2f} dB  RX gain={rx_gain:.2f} dB  "
            f"LTF threshold={ltf_threshold:.2f}",
            flush=True,
        )
        log.info(
            "BER scan retune: tx_atten=%.2f dB tx_power=%.2f dB rx_gain=%.2f dB "
            "ltf_threshold=%.2f",
            tx_atten,
            -tx_atten,
            rx_gain,
            ltf_threshold,
        )
        payload = {
            "seq": int(time.time() * 1000),
            "tx_atten_db": tx_atten,
            "rx_gain_db": rx_gain,
            "ltf_threshold": ltf_threshold,
        }
        try:
            temp_path = control_file.with_suffix(".tmp.json")
            temp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            temp_path.replace(control_file)
        except Exception as exc:
            log.warning("Failed to write tx control file during BER scan: %s", exc)

    @staticmethod
    def _step_gain_toward_target(
        tx_atten: float,
        rx_gain: float,
        strengthen_signal: bool,
        step_db: float = _RF_SCAN_STEP_DB,
    ) -> tuple[float, float]:
        """Move TX attenuation by one scan step while holding RX gain fixed."""
        new_tx = float(tx_atten)
        new_rx = float(rx_gain)

        if strengthen_signal:
            tx_delta = min(float(step_db), new_tx - PLUTO_TX_ATTENUATION_MIN_DB)
            new_tx -= tx_delta
        else:
            tx_delta = min(
                float(step_db), PLUTO_TX_ATTENUATION_MAX_DB - new_tx
            )
            new_tx += tx_delta

        return new_tx, new_rx

    def _tune_gains_for_target_snr(
        self,
        target_snr: float,
        tx_atten: float,
        rx_gain: float,
        ltf_threshold: float,
    ) -> tuple[float, float, Optional[float]]:
        """Retune RF gain by 1 dB every 5 seconds toward the target SNR."""
        measured_snr: Optional[float] = None

        for _ in range(40):
            self._apply_gains(tx_atten, rx_gain, ltf_threshold)
            time.sleep(_RF_SCAN_STEP_SECONDS)
            measured_snr = self._snapshot_scan_snr(self.metrics_snapshot())
            if measured_snr is None:
                continue
            if abs(measured_snr - target_snr) <= 0.75:
                break
            next_tx_atten, next_rx_gain = self._step_gain_toward_target(
                tx_atten=tx_atten,
                rx_gain=rx_gain,
                strengthen_signal=(measured_snr < target_snr),
                step_db=_RF_SCAN_STEP_DB,
            )
            if next_tx_atten == tx_atten and next_rx_gain == rx_gain:
                break
            tx_atten, rx_gain = next_tx_atten, next_rx_gain

        return tx_atten, rx_gain, measured_snr


    @staticmethod
    def _snapshot_scan_snr(snap: Dict[str, Any]) -> Optional[float]:
        """Corrected two-LTF SNR for control, never a legacy-scale fallback."""
        if 'preamble_snr' in snap:
            record = snap['preamble_snr'] or {}
            value = record.get('smoothed_active_esn0_db', record.get('active_esn0_db'))
            return float(value) if value is not None else None
        if 'snr_measurements' in snap:
            record = snap['snr_measurements'] or {}
            value = record.get('active_esn0_db') if record.get('valid') else None
            return float(value) if value is not None else None
        # Current branch SNR estimators also use the shared corrected measure.
        effective_snr = snap.get("effective_snr_db")
        if effective_snr is not None:
            return float(effective_snr)
        current_snr = snap.get("current_snr_db")
        if current_snr is not None:
            return float(current_snr)
        return None

    def _measure_ber(
        self,
        duration_s: float,
        sample_count: int = 20,
        drop_count: int = 0,
        packet_size_quotas: Optional[Dict[int, int]] = None,
        packet_id_quotas: Optional[Dict[str, int]] = None,
        require_matched_telemetry: Optional[bool] = None,
    ) -> dict:
        """Measure BER and BLER from the same fresh paired packet window."""
        if require_matched_telemetry is None:
            require_matched_telemetry = (
                _SYNTHETIC_SCAN_REQUIRE_MATCHED_TELEMETRY
            )
        expected_evm_pct = float(self._synthetic_scan_setting(
            "nonlinear_evm_pct", _SYNTHETIC_SCAN_NONLINEAR_EVM_PCT,
        ))
        start_time = time.time()
        ai_lock = getattr(self, "_ai_lock", None)
        if ai_lock is not None:
            with ai_lock:
                rejection_counts_start = dict(self._backend_rejections)
        else:
            rejection_counts_start = dict(
                getattr(self, "_backend_rejections", {})
            )
        run_folder = getattr(self, "_run_folder", None)
        telemetry_path = (
            run_folder / "waveform_channel_overlay.calibration.jsonl"
            if run_folder is not None else None
        )
        telemetry_start_offset = (
            telemetry_path.stat().st_size
            if telemetry_path is not None and telemetry_path.exists() else 0
        )
        # A retune may leave decoded packets from the preceding waveform
        # revision in the asynchronous AI pipeline.  Those packets must not
        # enter the new point even when their PPDU timestamps are valid.
        expected_channel_revision = (
            getattr(self, "_last_waveform_config_revision", None)
            if require_matched_telemetry else None
        )
        count = 0
        dropped = 0
        last_seen_len = len(self.metrics_snapshot().get("paired_ber_series", []))
        measured_snr_samples: List[float] = []
        classical_samples: List[float] = []
        ai_samples: List[float] = []
        original_cnn_samples: List[float] = []
        ltf_only_samples: List[float] = []
        ltf_only_plane_errors: List[int] = []
        ltf_only_plane_totals: List[int] = []
        pilot_shadow_errors: Dict[str, int] = {}
        pilot_shadow_totals: Dict[str, int] = {}
        pilot_shadow_plane_errors: Dict[str, List[int]] = {}
        pilot_shadow_plane_totals: Dict[str, List[int]] = {}
        pilot_phase_strengths: List[float] = []
        pilot_phase_confidences: List[float] = []
        pilot_residual_target_norms: List[float] = []
        pilot_optimizer_learning_samples: Dict[str, List[float]] = {}
        bong_sgd_rms_deltas: List[float] = []
        bong_sgd_max_deltas: List[float] = []
        bong_sgd_hard_disagreements = 0
        bong_sgd_hard_bits_compared = 0
        ltf_inverse_residual_strengths: List[float] = []
        ltf_inverse_residual_proposed_strengths: List[float] = []
        ltf_inverse_residual_acceptances: List[bool] = []
        ltf_inverse_validation_losses: List[float] = []
        classical_block_samples: List[int] = []
        ai_block_samples: List[int] = []
        original_cnn_block_samples: List[int] = []
        ltf_only_block_samples: List[int] = []
        packet_size_samples: Dict[int, Dict[str, list]] = {}
        accepted_packet_samples: List[Dict[str, Any]] = []
        channel_block_ids = set()
        accepted_channel_blocks = set()
        channel_packet_indices = []
        unmatched_telemetry_dropped = 0
        duplicate_matched_telemetry_dropped = 0
        missing_direct_source_identity_dropped = 0
        invalid_measured_evm_dropped = 0

        while time.time() - start_time < duration_s and count < sample_count:
            snap = self.metrics_snapshot()
            paired = snap.get("paired_ber_series", [])
            if len(paired) > last_seen_len:
                bler_by_packet = {
                    int(point[3]): point
                    for point in snap.get("paired_bler_series", [])
                    if len(point) > 3
                }
                metadata_by_packet = snap.get("paired_scan_metadata", {})
                recent = paired[last_seen_len:]
                if require_matched_telemetry:
                    # The waveform branch closes telemetry at a later packet
                    # boundary.  Edge capture plus reassembly can put that
                    # record more than 0.5 s behind the STF, so retain the
                    # fresh tail for a bounded grace period before declaring
                    # its exact timestamp provenance unavailable.
                    ready_count = 0
                    wall_now = time.time()
                    for pending in recent:
                        if len(pending) <= 3:
                            ready_count += 1
                            continue
                        pending_metadata = metadata_by_packet.get(
                            int(pending[3]),
                            metadata_by_packet.get(str(int(pending[3])), {}),
                        )
                        pending_stf = pending_metadata.get("stf_timestamp_s")
                        if (
                            pending_metadata.get("channel_packet_index") is None
                            and pending_stf is not None
                            and wall_now - float(pending_stf)
                            < _SYNTHETIC_TELEMETRY_JOIN_GRACE_S
                        ):
                            break
                        ready_count += 1
                    recent = recent[:ready_count]
                for p in recent:
                    if len(p) > 2:
                        if dropped < drop_count:
                            dropped += 1
                            continue
                        if len(p) <= 3:
                            continue
                        block_point = bler_by_packet.get(int(p[3]))
                        if block_point is None:
                            continue
                        packet_metadata = metadata_by_packet.get(
                            int(p[3]), metadata_by_packet.get(str(int(p[3])), {})
                        )
                        if (
                            require_matched_telemetry
                            and packet_metadata.get("channel_packet_index") is None
                            and packet_metadata.get("stf_timestamp_s") is not None
                        ):
                            self._attach_waveform_channel_telemetry(
                                packet_metadata
                            )
                        if require_matched_telemetry and (
                            packet_metadata.get("channel_index_basis")
                            != "waveform_ppdu_timestamp"
                            or packet_metadata.get("channel_block_index") is None
                            or packet_metadata.get("channel_packet_index") is None
                            or packet_metadata.get("channel_config_revision_ns") is None
                        ):
                            unmatched_telemetry_dropped += 1
                            continue
                        if (
                            expected_channel_revision is not None
                            and packet_metadata.get("channel_config_revision_ns")
                            != expected_channel_revision
                        ):
                            unmatched_telemetry_dropped += 1
                            continue
                        if (
                            require_matched_telemetry
                            and getattr(getattr(self, "_cfg", None),
                                        "rx_transport", None) == "edge_udp"
                            and (
                                packet_metadata.get("edge_candidate_ordinal") is None
                                or packet_metadata.get("edge_adc_sample_index") is None
                            )
                        ):
                            # An unmarked short-sync detection cannot be
                            # assigned to a physical TX slot. Keep collecting
                            # until the point has 100 identified packets.
                            missing_direct_source_identity_dropped += 1
                            continue
                        if require_matched_telemetry:
                            measured_evm = packet_metadata.get(
                                "channel_measured_evm_pct"
                            )
                            requested_evm = packet_metadata.get(
                                "channel_requested_evm_pct"
                            )
                            has_requested_evm = requested_evm is not None
                            evm_rms_ratio = packet_metadata.get(
                                "channel_ppdu_output_rms_ratio"
                            )
                            try:
                                measured_evm = float(measured_evm)
                            except (TypeError, ValueError):
                                measured_evm = float("nan")
                            try:
                                requested_evm = float(requested_evm)
                            except (TypeError, ValueError):
                                requested_evm = float("nan")
                            try:
                                evm_rms_ratio = float(evm_rms_ratio)
                            except (TypeError, ValueError):
                                evm_rms_ratio = float("nan")
                            if (
                                packet_metadata.get("channel_measured_evm_pct") is None
                                or packet_metadata.get(
                                    "channel_ppdu_output_rms_ratio"
                                ) is None
                                or (
                                    not np.isfinite(measured_evm)
                                    or measured_evm < 0.0
                                    or measured_evm > 100.0
                                    or (
                                        has_requested_evm
                                        and (
                                            not np.isfinite(requested_evm)
                                            or abs(
                                                requested_evm
                                                - expected_evm_pct
                                            ) > 1e-6
                                        )
                                    )
                                    # A configured nonzero impairment with a
                                    # zero/near-zero measured waveform error
                                    # indicates that the emulator did not
                                    # actually apply it to this PPDU.
                                    or (
                                        has_requested_evm
                                        and requested_evm > 0.0
                                        and measured_evm < 0.25 * requested_evm
                                    )
                                    or not np.isfinite(evm_rms_ratio)
                                    or evm_rms_ratio
                                    < _SYNTHETIC_EVM_RMS_RATIO_MIN
                                    or evm_rms_ratio
                                    > _SYNTHETIC_EVM_RMS_RATIO_MAX
                                )
                            ):
                                invalid_measured_evm_dropped += 1
                                continue
                        tx_packet_id = packet_metadata.get("tx_packet_id")
                        if packet_id_quotas is not None:
                            if tx_packet_id is None:
                                continue
                            tx_packet_id = str(tx_packet_id)
                            quota = packet_id_quotas.get(tx_packet_id)
                            if quota is None:
                                continue
                            accepted_for_packet = sum(
                                sample.get("tx_packet_id") == tx_packet_id
                                for sample in accepted_packet_samples
                            )
                            if accepted_for_packet >= quota:
                                continue
                        frame_bytes = None
                        if len(p) > 5:
                            frame_bytes = int(p[5])
                        elif len(block_point) > 5:
                            frame_bytes = int(block_point[5])
                        if packet_size_quotas is not None:
                            if frame_bytes is None or frame_bytes not in packet_size_quotas:
                                continue
                            quota = packet_size_quotas.get(frame_bytes)
                            accepted_for_size = len(
                                packet_size_samples.get(frame_bytes, {}).get(
                                    "classical", []
                                )
                            )
                            if quota is not None and accepted_for_size >= quota:
                                continue
                        if require_matched_telemetry:
                            channel_block_key = (
                                packet_metadata.get(
                                    "channel_config_revision_ns"
                                ),
                                packet_metadata.get("channel_block_index"),
                            )
                            if channel_block_key in accepted_channel_blocks:
                                duplicate_matched_telemetry_dropped += 1
                                continue
                            accepted_channel_blocks.add(channel_block_key)
                        def pre_viterbi_value(prefix: str, fallback: float) -> float:
                            errors = packet_metadata.get(
                                f"{prefix}_pre_viterbi_bit_errors"
                            )
                            total = packet_metadata.get(
                                f"{prefix}_pre_viterbi_total_bits"
                            )
                            if errors is not None and total is not None and int(total) > 0:
                                return int(errors) / int(total)
                            return float(fallback)

                        classical_value = pre_viterbi_value("classical", p[1])
                        ai_value = pre_viterbi_value("ai", p[2])
                        original_fallback = float(p[4]) if len(p) > 4 else ai_value
                        original_value = pre_viterbi_value(
                            "original_cnn", original_fallback
                        )
                        ltf_only_value = packet_metadata.get(
                            "ltf_only_pre_viterbi_ber"
                        )
                        classical_block = int(block_point[1])
                        ai_block = int(block_point[2])
                        original_block = (
                            int(block_point[4])
                            if len(block_point) > 4 else int(block_point[2])
                        )
                        ltf_only_block = packet_metadata.get(
                            "ltf_only_block_error"
                        )
                        classical_samples.append(classical_value)
                        ai_samples.append(ai_value)
                        original_cnn_samples.append(original_value)
                        if ltf_only_value is not None:
                            ltf_only_samples.append(float(ltf_only_value))
                        packet_ltf_plane_errors = packet_metadata.get(
                            "ltf_only_bit_plane_errors"
                        )
                        packet_ltf_plane_totals = packet_metadata.get(
                            "ltf_only_bit_plane_totals"
                        )
                        if (packet_ltf_plane_errors is not None
                                and packet_ltf_plane_totals is not None):
                            if not ltf_only_plane_errors:
                                ltf_only_plane_errors = [
                                    0 for _ in packet_ltf_plane_errors
                                ]
                                ltf_only_plane_totals = [
                                    0 for _ in packet_ltf_plane_totals
                                ]
                            if (len(packet_ltf_plane_errors)
                                    == len(ltf_only_plane_errors)
                                    == len(packet_ltf_plane_totals)):
                                ltf_only_plane_errors = [
                                    total + int(packet)
                                    for total, packet in zip(
                                        ltf_only_plane_errors,
                                        packet_ltf_plane_errors,
                                    )
                                ]
                                ltf_only_plane_totals = [
                                    total + int(packet)
                                    for total, packet in zip(
                                        ltf_only_plane_totals,
                                        packet_ltf_plane_totals,
                                    )
                                ]
                        for strength, shadow in (
                            packet_metadata.get("pilot_phase_shadow") or {}
                        ).items():
                            strength = str(strength)
                            pilot_shadow_errors[strength] = (
                                pilot_shadow_errors.get(strength, 0)
                                + int(shadow.get("n_errors", 0))
                            )
                            pilot_shadow_totals[strength] = (
                                pilot_shadow_totals.get(strength, 0)
                                + int(shadow.get("n_total", 0))
                            )
                            shadow_errors = shadow.get("bit_plane_errors") or []
                            shadow_totals = shadow.get("bit_plane_totals") or []
                            if strength not in pilot_shadow_plane_errors:
                                pilot_shadow_plane_errors[strength] = [
                                    0 for _ in shadow_errors
                                ]
                                pilot_shadow_plane_totals[strength] = [
                                    0 for _ in shadow_totals
                                ]
                            if (len(shadow_errors)
                                    == len(pilot_shadow_plane_errors[strength])
                                    == len(shadow_totals)):
                                pilot_shadow_plane_errors[strength] = [
                                    total + int(packet)
                                    for total, packet in zip(
                                        pilot_shadow_plane_errors[strength],
                                        shadow_errors,
                                    )
                                ]
                                pilot_shadow_plane_totals[strength] = [
                                    total + int(packet)
                                    for total, packet in zip(
                                        pilot_shadow_plane_totals[strength],
                                        shadow_totals,
                                    )
                                ]
                        pilot_phase_strengths.extend(
                            float(value) for value in
                            (packet_metadata.get("pilot_phase_strengths") or [])
                        )
                        pilot_phase_confidences.extend(
                            float(value) for value in
                            (packet_metadata.get("pilot_phase_confidences") or [])
                        )
                        pilot_residual_target_norms.extend(
                            float(value) for value in packet_metadata.get(
                                "pilot_residual_target_norms", []
                            )
                        )
                        for key, values in packet_metadata.get(
                            "pilot_optimizer_learning", {}
                        ).items():
                            pilot_optimizer_learning_samples.setdefault(
                                key, []
                            ).extend(float(value) for value in values)
                        bong_sgd_rms_deltas.extend(
                            float(value) for value in packet_metadata.get(
                                "bong_sgd_pre_slicer_rms_delta_per_symbol", []
                            )
                        )
                        bong_sgd_max_deltas.extend(
                            float(value) for value in packet_metadata.get(
                                "bong_sgd_pre_slicer_max_delta_per_symbol", []
                            )
                        )
                        bong_sgd_hard_disagreements += sum(
                            int(value) for value in packet_metadata.get(
                                "bong_sgd_hard_bit_disagreements_per_symbol", []
                            )
                        )
                        bong_sgd_hard_bits_compared += sum(
                            int(value) for value in packet_metadata.get(
                                "bong_sgd_hard_bits_compared_per_symbol", []
                            )
                        )
                        if packet_metadata.get(
                            "ltf_inverse_residual_strength"
                        ) is not None:
                            ltf_inverse_residual_strengths.append(float(
                                packet_metadata["ltf_inverse_residual_strength"]
                            ))
                        if packet_metadata.get(
                            "ltf_inverse_residual_proposed_strength"
                        ) is not None:
                            ltf_inverse_residual_proposed_strengths.append(float(
                                packet_metadata[
                                    "ltf_inverse_residual_proposed_strength"
                                ]
                            ))
                        if packet_metadata.get(
                            "ltf_inverse_residual_accepted"
                        ) is not None:
                            ltf_inverse_residual_acceptances.append(bool(
                                packet_metadata[
                                    "ltf_inverse_residual_accepted"
                                ]
                            ))
                        if packet_metadata.get(
                            "ltf_inverse_validation_loss"
                        ) is not None:
                            ltf_inverse_validation_losses.append(float(
                                packet_metadata["ltf_inverse_validation_loss"]
                            ))
                        classical_block_samples.append(classical_block)
                        ai_block_samples.append(ai_block)
                        original_cnn_block_samples.append(original_block)
                        if ltf_only_block is not None:
                            ltf_only_block_samples.append(int(ltf_only_block))

                        accepted_sample = {
                            **packet_metadata,
                            "receiver_packet_id": int(p[3]),
                            "tx_packet_id": packet_metadata.get("tx_packet_id"),
                            "loop_index": packet_metadata.get("loop_index"),
                            "frame_bytes": frame_bytes,
                            "classical_ber": classical_value,
                            "ai_ber": ai_value,
                            "original_cnn_ber": original_value,
                            "classical_bler": classical_block,
                            "ai_bler": ai_block,
                            "original_cnn_bler": original_block,
                            "ltf_only_bler": (
                                int(ltf_only_block)
                                if ltf_only_block is not None else None
                            ),
                            "classical_bit_errors": packet_metadata.get(
                                "classical_pre_viterbi_bit_errors",
                                packet_metadata.get("classical_bit_errors"),
                            ),
                            "classical_total_bits": packet_metadata.get(
                                "classical_pre_viterbi_total_bits",
                                packet_metadata.get("classical_total_bits"),
                            ),
                            "ai_bit_errors": packet_metadata.get(
                                "ai_pre_viterbi_bit_errors",
                                packet_metadata.get("ai_bit_errors"),
                            ),
                            "ai_total_bits": packet_metadata.get(
                                "ai_pre_viterbi_total_bits",
                                packet_metadata.get("ai_total_bits"),
                            ),
                            "original_cnn_bit_errors": packet_metadata.get(
                                "original_cnn_pre_viterbi_bit_errors",
                                packet_metadata.get("original_cnn_bit_errors"),
                            ),
                            "original_cnn_total_bits": packet_metadata.get(
                                "original_cnn_pre_viterbi_total_bits",
                                packet_metadata.get("original_cnn_total_bits"),
                            ),
                        }
                        accepted_packet_samples.append(accepted_sample)

                        if frame_bytes is not None:
                            bucket = packet_size_samples.setdefault(
                                frame_bytes,
                                {
                                    "classical": [], "ai": [], "original_cnn": [],
                                    "classical_block": [], "ai_block": [],
                                    "original_cnn_block": [],
                                    "classical_errors": [], "classical_bits": [],
                                    "ai_errors": [], "ai_bits": [],
                                    "original_cnn_errors": [],
                                    "original_cnn_bits": [],
                                    "classical_viterbi_metrics": [],
                                    "classical_post_errors": [],
                                    "classical_post_bits": [],
                                    "ai_viterbi_metrics": [],
                                    "ai_post_errors": [],
                                    "ai_post_bits": [],
                                    "original_cnn_viterbi_metrics": [],
                                    "original_cnn_post_errors": [],
                                    "original_cnn_post_bits": [],
                                },
                            )
                            bucket["classical"].append(classical_value)
                            bucket["ai"].append(ai_value)
                            bucket["original_cnn"].append(original_value)
                            bucket["classical_block"].append(classical_block)
                            bucket["ai_block"].append(ai_block)
                            bucket["original_cnn_block"].append(original_block)
                            for source, destination in (
                                ("classical_bit_errors", "classical_errors"),
                                ("classical_total_bits", "classical_bits"),
                                ("ai_bit_errors", "ai_errors"),
                                ("ai_total_bits", "ai_bits"),
                                ("original_cnn_bit_errors", "original_cnn_errors"),
                                ("original_cnn_total_bits", "original_cnn_bits"),
                                (
                                    "classical_viterbi_path_metric",
                                    "classical_viterbi_metrics",
                                ),
                                (
                                    "classical_post_viterbi_bit_errors",
                                    "classical_post_errors",
                                ),
                                (
                                    "classical_post_viterbi_total_bits",
                                    "classical_post_bits",
                                ),
                                ("ai_viterbi_path_metric", "ai_viterbi_metrics"),
                                (
                                    "ai_post_viterbi_bit_errors",
                                    "ai_post_errors",
                                ),
                                ("ai_post_viterbi_total_bits", "ai_post_bits"),
                                (
                                    "original_cnn_viterbi_path_metric",
                                    "original_cnn_viterbi_metrics",
                                ),
                                (
                                    "original_cnn_post_viterbi_bit_errors",
                                    "original_cnn_post_errors",
                                ),
                                (
                                    "original_cnn_post_viterbi_total_bits",
                                    "original_cnn_post_bits",
                                ),
                            ):
                                if accepted_sample.get(source) is not None:
                                    bucket[destination].append(
                                        int(accepted_sample[source])
                                    )
                        block_id = packet_metadata.get("channel_block_index")
                        packet_index = packet_metadata.get("channel_packet_index")
                        if block_id is not None:
                            channel_block_ids.add(int(block_id))
                        if packet_index is not None:
                            channel_packet_indices.append(int(packet_index))
                        count += 1
                        scan = getattr(self, "_ber_scan_results", None)
                        if (
                            isinstance(scan, dict)
                            and scan.get("status") == "running"
                            and scan.get("scan_type") == "synthetic_noise"
                            and isinstance(scan.get("partial_point"), dict)
                        ):
                            scan["partial_point"]["samples_used"] = int(count)
                            scan["partial_point"]["samples_required"] = int(
                                sample_count
                            )
                        # Match SNR to the same accepted packet as BER. The GUI
                        # snapshot is a rolling window of newer packets and can
                        # include packets excluded by quotas or provenance.
                        scan_snr = self._snapshot_scan_snr(packet_metadata)
                        if scan_snr is None and not any(
                            key in packet_metadata
                            for key in ("effective_snr_db", "current_snr_db")
                        ):
                            # Compatibility with older recorded metadata.
                            scan_snr = self._snapshot_scan_snr(snap)
                        if scan_snr is not None:
                            measured_snr_samples.append(scan_snr)
                        if count >= sample_count:
                            break
                last_seen_len += len(recent)
            time.sleep(0.5)

        if count == 0:
            return {
                "classical_ber": 0,
                "ai_ber": 0,
                "original_cnn_ber": 0,
                "classical_bler": 0,
                "ai_bler": 0,
                "original_cnn_bler": 0,
                "bler_samples_used": 0,
                "samples_used": 0,
                "samples_dropped": dropped,
                "invalid_measured_evm_dropped": invalid_measured_evm_dropped,
                "unmatched_telemetry_dropped": unmatched_telemetry_dropped,
                "duplicate_matched_telemetry_dropped": (
                    duplicate_matched_telemetry_dropped
                ),
                "missing_direct_source_identity_dropped": (
                    missing_direct_source_identity_dropped
                ),
            }

        if not classical_samples or not ai_samples:
            return {
                "classical_ber": 0,
                "ai_ber": 0,
                "original_cnn_ber": 0,
                "classical_bler": 0,
                "ai_bler": 0,
                "original_cnn_bler": 0,
                "bler_samples_used": 0,
                "samples_used": 0,
                "samples_dropped": dropped,
                "invalid_measured_evm_dropped": invalid_measured_evm_dropped,
                "unmatched_telemetry_dropped": unmatched_telemetry_dropped,
                "duplicate_matched_telemetry_dropped": (
                    duplicate_matched_telemetry_dropped
                ),
                "missing_direct_source_identity_dropped": (
                    missing_direct_source_identity_dropped
                ),
            }

        classical_ber = sum(classical_samples) / len(classical_samples)
        ai_ber = sum(ai_samples) / len(ai_samples)
        original_cnn_ber = sum(original_cnn_samples) / len(original_cnn_samples)
        ai_bler = sum(ai_block_samples) / len(ai_block_samples)
        ls_ci = _paired_bootstrap_mean_ci(ai_samples, classical_samples)
        cnn_ci = _paired_bootstrap_mean_ci(ai_samples, original_cnn_samples)
        ai_bler_upper = _wilson_upper_bound(
            sum(ai_block_samples), len(ai_block_samples)
        )
        high_ber = classical_ber >= _SCAN_HIGH_BER_THRESHOLD
        reliable_bler = ai_bler_upper < _SCAN_BLER_LIMIT
        statistically_better = ls_ci[1] < 0.0 and cnn_ci[1] < 0.0
        packet_size_breakdown = {}
        for frame_bytes, bucket in sorted(packet_size_samples.items()):
            bucket_count = len(bucket["classical"])
            if bucket_count == 0:
                continue
            size_result = {
                "frame_bytes": frame_bytes,
                "samples_used": bucket_count,
                "classical_ber": sum(bucket["classical"]) / bucket_count,
                "ai_ber": sum(bucket["ai"]) / bucket_count,
                "original_cnn_ber": sum(bucket["original_cnn"]) / bucket_count,
                "classical_bler": sum(bucket["classical_block"]) / bucket_count,
                "ai_bler": sum(bucket["ai_block"]) / bucket_count,
                "original_cnn_bler": (
                    sum(bucket["original_cnn_block"]) / bucket_count
                ),
            }
            if bucket["classical_bits"]:
                size_result.update({
                    "classical_bit_errors": sum(bucket["classical_errors"]),
                    "classical_total_bits": sum(bucket["classical_bits"]),
                    "ai_bit_errors": sum(bucket["ai_errors"]),
                    "ai_total_bits": sum(bucket["ai_bits"]),
                    "original_cnn_bit_errors": sum(
                        bucket["original_cnn_errors"]
                    ),
                    "original_cnn_total_bits": sum(bucket["original_cnn_bits"]),
                })
            if bucket["classical_viterbi_metrics"]:
                size_result.update({
                    "classical_viterbi_path_metric_sum": sum(
                        bucket["classical_viterbi_metrics"]
                    ),
                    "classical_post_viterbi_bit_errors": sum(
                        bucket["classical_post_errors"]
                    ),
                    "classical_post_viterbi_total_bits": sum(
                        bucket["classical_post_bits"]
                    ),
                    "ai_viterbi_path_metric_sum": sum(
                        bucket["ai_viterbi_metrics"]
                    ),
                    "ai_post_viterbi_bit_errors": sum(
                        bucket["ai_post_errors"]
                    ),
                    "ai_post_viterbi_total_bits": sum(bucket["ai_post_bits"]),
                    "original_cnn_viterbi_path_metric_sum": sum(
                        bucket["original_cnn_viterbi_metrics"]
                    ),
                    "original_cnn_post_viterbi_bit_errors": sum(
                        bucket["original_cnn_post_errors"]
                    ),
                    "original_cnn_post_viterbi_total_bits": sum(
                        bucket["original_cnn_post_bits"]
                    ),
                })
            packet_size_breakdown[str(frame_bytes)] = size_result

        packet_id_breakdown: Dict[str, Dict[str, Any]] = {}
        payload_groups: Dict[str, List[Dict[str, Any]]] = {}
        for sample in accepted_packet_samples:
            tx_packet_id = sample.get("tx_packet_id")
            if tx_packet_id:
                payload_groups.setdefault(str(tx_packet_id), []).append(sample)
        count_fields = (
            "classical_bit_errors", "classical_total_bits",
            "ai_bit_errors", "ai_total_bits",
            "original_cnn_bit_errors", "original_cnn_total_bits",
            "classical_pre_viterbi_bit_errors",
            "classical_pre_viterbi_total_bits",
            "ai_pre_viterbi_bit_errors", "ai_pre_viterbi_total_bits",
            "original_cnn_pre_viterbi_bit_errors",
            "original_cnn_pre_viterbi_total_bits",
            "classical_post_viterbi_bit_errors",
            "classical_post_viterbi_total_bits",
            "ai_post_viterbi_bit_errors", "ai_post_viterbi_total_bits",
            "original_cnn_post_viterbi_bit_errors",
            "original_cnn_post_viterbi_total_bits",
        )
        for tx_packet_id, samples in sorted(payload_groups.items()):
            payload_count = len(samples)
            first = samples[0]
            payload_result: Dict[str, Any] = {
                "tx_packet_id": tx_packet_id,
                "loop_index": first.get("loop_index"),
                "frame_bytes": first.get("frame_bytes"),
                "samples_used": payload_count,
            }
            for field in (
                "classical_ber", "ai_ber", "original_cnn_ber",
                "classical_bler", "ai_bler", "original_cnn_bler",
            ):
                payload_result[field] = sum(
                    float(sample[field]) for sample in samples
                ) / payload_count
            for field in count_fields:
                values = [
                    int(sample[field]) for sample in samples
                    if sample.get(field) is not None
                ]
                if values:
                    payload_result[field] = sum(values)
            for method, validity_key in (
                ("classical", "classical_l_sig_valid"),
                ("bong", "bong_l_sig_valid"),
                ("sgd", "sgd_l_sig_valid"),
            ):
                payload_result[f"{method}_l_sig_failures"] = sum(
                    sample.get(validity_key) is False for sample in samples
                )
            payload_result["ber_scoring_policy"] = first.get(
                "ber_scoring_policy", "lsig_packet_erasure"
            )
            packet_id_breakdown[tx_packet_id] = payload_result

        pilot_shadow_ber = {
            strength: (
                pilot_shadow_errors[strength] / pilot_shadow_totals[strength]
                if pilot_shadow_totals.get(strength, 0) > 0 else 0.0
            )
            for strength in sorted(pilot_shadow_errors, key=float)
        }
        pilot_shadow_best_strength = (
            min(
                pilot_shadow_ber,
                key=lambda strength: (
                    pilot_shadow_ber[strength], float(strength)
                ),
            )
            if pilot_shadow_ber else None
        )
        optimizer_learning_summary = {}
        for optimizer in ("bong", "sgd"):
            before = pilot_optimizer_learning_samples.get(
                f"{optimizer}_loss_before", []
            )
            after = pilot_optimizer_learning_samples.get(
                f"{optimizer}_loss_after", []
            )
            prediction_before = pilot_optimizer_learning_samples.get(
                f"{optimizer}_prediction_norm_before", []
            )
            prediction_after = pilot_optimizer_learning_samples.get(
                f"{optimizer}_prediction_norm_after", []
            )
            accepted = pilot_optimizer_learning_samples.get(
                f"{optimizer}_step_accepted", []
            )
            posterior_reliability = pilot_optimizer_learning_samples.get(
                f"{optimizer}_posterior_reliability", []
            )
            nonlinear_before = pilot_optimizer_learning_samples.get(
                f"{optimizer}_nonlinear_loss_before", []
            )
            nonlinear_after = pilot_optimizer_learning_samples.get(
                f"{optimizer}_nonlinear_loss_after", []
            )
            nonlinear_reliability = pilot_optimizer_learning_samples.get(
                f"{optimizer}_nonlinear_reliability", []
            )
            nonlinear_decisions = pilot_optimizer_learning_samples.get(
                f"{optimizer}_nonlinear_decisions_used", []
            )
            before_sum = sum(before)
            optimizer_learning_summary[optimizer] = {
                "loss_before_mean": (
                    before_sum / len(before) if before else None
                ),
                "loss_after_mean": (
                    sum(after) / len(after) if after else None
                ),
                "relative_loss_reduction": (
                    1.0 - sum(after) / before_sum
                    if before_sum > 0.0 and after else None
                ),
                "prediction_norm_before_mean": (
                    sum(prediction_before) / len(prediction_before)
                    if prediction_before else None
                ),
                "prediction_norm_after_mean": (
                    sum(prediction_after) / len(prediction_after)
                    if prediction_after else None
                ),
                "step_acceptance_rate": (
                    sum(accepted) / len(accepted) if accepted else None
                ),
                "posterior_reliability_mean": (
                    sum(posterior_reliability) / len(posterior_reliability)
                    if posterior_reliability else None
                ),
                "nonlinear_loss_reduction": (
                    1.0 - sum(nonlinear_after) / sum(nonlinear_before)
                    if sum(nonlinear_before) > 0.0 and nonlinear_after
                    else None
                ),
                "nonlinear_reliability_mean": (
                    sum(nonlinear_reliability) / len(nonlinear_reliability)
                    if nonlinear_reliability else None
                ),
                "nonlinear_decisions_used_mean": (
                    sum(nonlinear_decisions) / len(nonlinear_decisions)
                    if nonlinear_decisions else None
                ),
            }

        if ai_lock is not None:
            with ai_lock:
                rejection_counts_end = dict(self._backend_rejections)
        else:
            rejection_counts_end = dict(
                getattr(self, "_backend_rejections", {})
            )
        rejection_counts = {
            key: int(value) - int(rejection_counts_start.get(key, 0))
            for key, value in rejection_counts_end.items()
            if int(value) > int(rejection_counts_start.get(key, 0))
        }
        l_sig_rejections = sum(
            value for key, value in rejection_counts.items()
            if "l_sig" in key
        )
        waveform_packet_indices = set()
        accepted_revisions = {
            sample.get("channel_config_revision_ns")
            for sample in accepted_packet_samples
            if sample.get("channel_config_revision_ns") is not None
        }
        if telemetry_path is not None and telemetry_path.exists() and accepted_revisions:
            try:
                with telemetry_path.open("r", encoding="utf-8") as handle:
                    handle.seek(telemetry_start_offset)
                    for line in handle:
                        try:
                            record = json.loads(line)
                        except (TypeError, ValueError, json.JSONDecodeError):
                            continue
                        if record.get("config_revision_ns") not in accepted_revisions:
                            continue
                        packet_index = record.get("packet_index")
                        if packet_index is not None:
                            waveform_packet_indices.add(int(packet_index))
            except OSError:
                log.exception("Could not read waveform packet opportunities")
        accepted_candidate_indices = set(channel_packet_indices)
        candidate_indices_in_span = (
            {index for index in waveform_packet_indices
             if min(accepted_candidate_indices) <= index
             <= max(accepted_candidate_indices)}
            if accepted_candidate_indices else set()
        )
        candidate_gaps_in_span = sorted(
            candidate_indices_in_span - accepted_candidate_indices
        )
        # Count physical TX slots from the edge ADC clock and the one-packet
        # cyclic DMA schedule. The estimator rejects ambiguous joins, clock
        # drift and duplicate decodes instead of treating RX candidates as TX.
        tx_slot_measurement = (
            measure_cyclic_tx_slots(run_folder, accepted_packet_samples)
            if run_folder is not None else
            {"valid": False, "reason": "run_folder_unavailable"}
        )
        waveform_opportunities = (
            tx_slot_measurement["opportunities"]
            if tx_slot_measurement["valid"] else None
        )
        # The scan stops after its paired-sample quota. A missing member of
        # that selected set may have decoded outside the set, so it cannot be
        # counted as a receiver loss without a physical-slot decode ledger.
        receiver_packet_misses = None

        def end_to_end_bler(block_samples: List[int]) -> Optional[float]:
            return None

        from python_rx.snr_measurement import selected_packet_snr
        preamble_snr = selected_packet_snr(
            getattr(self, '_preamble_snr_records', {}),
            [int(s['receiver_packet_id']) for s in accepted_packet_samples])

        return {
            "classical_ber": classical_ber,
            "ai_ber": ai_ber,
            "original_cnn_ber": original_cnn_ber,
            "ltf_only_ber": (
                sum(ltf_only_samples) / len(ltf_only_samples)
                if ltf_only_samples else None
            ),
            "ltf_only_bit_plane_errors": ltf_only_plane_errors,
            "ltf_only_bit_plane_totals": ltf_only_plane_totals,
            "ltf_only_ber_by_bit_plane": [
                errors / total if total > 0 else 0.0
                for errors, total in zip(
                    ltf_only_plane_errors, ltf_only_plane_totals,
                )
            ],
            "pilot_phase_shadow_ber": pilot_shadow_ber,
            "pilot_phase_shadow_best_strength": pilot_shadow_best_strength,
            "pilot_phase_shadow_ber_by_bit_plane": {
                strength: [
                    errors / total if total > 0 else 0.0
                    for errors, total in zip(
                        pilot_shadow_plane_errors[strength],
                        pilot_shadow_plane_totals[strength],
                    )
                ]
                for strength in sorted(pilot_shadow_plane_errors, key=float)
            },
            "pilot_phase_shadow_bit_plane_errors": {
                strength: pilot_shadow_plane_errors[strength]
                for strength in sorted(pilot_shadow_plane_errors, key=float)
            },
            "pilot_phase_shadow_bit_plane_totals": {
                strength: pilot_shadow_plane_totals[strength]
                for strength in sorted(pilot_shadow_plane_totals, key=float)
            },
            "pilot_phase_live_strength_mean": (
                sum(pilot_phase_strengths) / len(pilot_phase_strengths)
                if pilot_phase_strengths else None
            ),
            "pilot_phase_confidence_mean": (
                sum(pilot_phase_confidences) / len(pilot_phase_confidences)
                if pilot_phase_confidences else None
            ),
            "pilot_residual_target_norm_mean": (
                sum(pilot_residual_target_norms)
                / len(pilot_residual_target_norms)
                if pilot_residual_target_norms else None
            ),
            "pilot_residual_target_norm_max": (
                max(pilot_residual_target_norms)
                if pilot_residual_target_norms else None
            ),
            "pilot_optimizer_learning": optimizer_learning_summary,
            "bong_sgd_pre_slicer_rms_delta": (
                math.sqrt(sum(value * value for value in bong_sgd_rms_deltas)
                          / len(bong_sgd_rms_deltas))
                if bong_sgd_rms_deltas else None
            ),
            "bong_sgd_pre_slicer_max_delta": (
                max(bong_sgd_max_deltas) if bong_sgd_max_deltas else None
            ),
            "bong_sgd_hard_bit_disagreements": bong_sgd_hard_disagreements,
            "bong_sgd_hard_bits_compared": bong_sgd_hard_bits_compared,
            "bong_sgd_hard_bit_disagreement_rate": (
                bong_sgd_hard_disagreements / bong_sgd_hard_bits_compared
                if bong_sgd_hard_bits_compared else None
            ),
            "ltf_inverse_residual_strength_mean": (
                sum(ltf_inverse_residual_strengths)
                / len(ltf_inverse_residual_strengths)
                if ltf_inverse_residual_strengths else None
            ),
            "ltf_inverse_residual_proposed_strength_mean": (
                sum(ltf_inverse_residual_proposed_strengths)
                / len(ltf_inverse_residual_proposed_strengths)
                if ltf_inverse_residual_proposed_strengths else None
            ),
            "ltf_inverse_residual_acceptance_rate": (
                sum(ltf_inverse_residual_acceptances)
                / len(ltf_inverse_residual_acceptances)
                if ltf_inverse_residual_acceptances else None
            ),
            "ltf_inverse_validation_loss_mean": (
                sum(ltf_inverse_validation_losses)
                / len(ltf_inverse_validation_losses)
                if ltf_inverse_validation_losses else None
            ),
            "classical_bler": sum(classical_block_samples) / len(classical_block_samples),
            "ai_bler": ai_bler,
            "original_cnn_bler": (
                sum(original_cnn_block_samples)
                / len(original_cnn_block_samples)
            ),
            "ltf_only_bler": (
                sum(ltf_only_block_samples) / len(ltf_only_block_samples)
                if ltf_only_block_samples else None
            ),
            "bler_samples_used": len(classical_block_samples),
            "samples_used": len(classical_samples),
            "samples_dropped": dropped,
            "unmatched_telemetry_dropped": unmatched_telemetry_dropped,
            "duplicate_matched_telemetry_dropped": (
                duplicate_matched_telemetry_dropped
            ),
            "missing_direct_source_identity_dropped": (
                missing_direct_source_identity_dropped
            ),
            "invalid_measured_evm_dropped": invalid_measured_evm_dropped,
            "waveform_packet_opportunities": waveform_opportunities,
            "receiver_packet_misses": receiver_packet_misses,
            "receiver_packet_miss_rate": None,
            "edge_acquisition_misses": (
                tx_slot_measurement["slots_without_edge_candidate"]
                if tx_slot_measurement["valid"] else None
            ),
            "paired_sample_gaps": (
                tx_slot_measurement["paired_sample_gaps"]
                if tx_slot_measurement["valid"] else None
            ),
            "waveform_opportunity_source": (
                tx_slot_measurement.get("source") if tx_slot_measurement["valid"]
                else "rf_tx_clock_measurement_unavailable"
            ),
            "tx_slot_measurement": tx_slot_measurement,
            "waveform_candidate_records_in_span": len(
                candidate_indices_in_span
            ),
            "waveform_candidate_gaps_in_span": candidate_gaps_in_span,
            "waveform_candidate_records_outside_span": (
                len(waveform_packet_indices) - len(candidate_indices_in_span)
            ),
            "backend_rejections_during_measurement": rejection_counts,
            "l_sig_rejections_during_measurement": l_sig_rejections,
            "classical_end_to_end_bler": end_to_end_bler(
                classical_block_samples
            ),
            "ai_end_to_end_bler": end_to_end_bler(ai_block_samples),
            "original_cnn_end_to_end_bler": end_to_end_bler(
                original_cnn_block_samples
            ),
            "ai_bler_upper_95": ai_bler_upper,
            "ai_minus_classical_ber_ci_low": ls_ci[0],
            "ai_minus_classical_ber_ci_high": ls_ci[1],
            "ai_minus_original_cnn_ber_ci_low": cnn_ci[0],
            "ai_minus_original_cnn_ber_ci_high": cnn_ci[1],
            "high_ber_condition": high_ber,
            "reliable_bler_condition": reliable_bler,
            "bong_supersedes": high_ber and reliable_bler and statistically_better,
            "packet_size_breakdown": packet_size_breakdown,
            "packet_id_breakdown": packet_id_breakdown,
            "matched_block_samples": [
                {
                    "receiver_packet_id": sample.get("receiver_packet_id"),
                    "tx_packet_id": sample.get("tx_packet_id"),
                    "rx_start_seq": sample.get("rx_start_seq"),
                    "edge_stream_id": sample.get("edge_stream_id"),
                    "edge_packet_seq": sample.get("edge_packet_seq"),
                    "edge_candidate_ordinal": sample.get("edge_candidate_ordinal"),
                    "edge_adc_sample_index": sample.get("edge_adc_sample_index"),
                    "edge_stf_offset": sample.get("edge_stf_offset"),
                    "frame_bytes": sample.get("frame_bytes"),
                    "channel_packet_index": sample.get("channel_packet_index"),
                    "channel_block_index": sample.get("channel_block_index"),
                    "channel_packet_in_block": sample.get("channel_packet_in_block"),
                    "channel_index_basis": sample.get("channel_index_basis"),
                    "channel_config_revision_ns": sample.get(
                        "channel_config_revision_ns"
                    ),
                    "current_snr_db": sample.get("current_snr_db"),
                    "effective_snr_db": sample.get("effective_snr_db"),
                    "requested_evm_pct": sample.get(
                        "channel_requested_evm_pct"
                    ),
                    "measured_evm_pct": sample.get(
                        "channel_measured_evm_pct"
                    ),
                    "ppdu_output_rms_ratio": sample.get(
                        "channel_ppdu_output_rms_ratio"
                    ),
                    "classical_bler": sample.get("classical_bler"),
                    "ai_bler": sample.get("ai_bler"),
                    "original_cnn_bler": sample.get("original_cnn_bler"),
                    "classical_l_sig_valid": sample.get("classical_l_sig_valid"),
                    "bong_l_sig_valid": sample.get("bong_l_sig_valid"),
                    "sgd_l_sig_valid": sample.get("sgd_l_sig_valid"),
                }
                for sample in accepted_packet_samples
            ],
            "channel_block_ids": sorted(channel_block_ids),
            "channel_blocks_observed": len(channel_block_ids),
            "channel_packet_index_min": (
                min(channel_packet_indices) if channel_packet_indices else None
            ),
            "channel_packet_index_max": (
                max(channel_packet_indices) if channel_packet_indices else None
            ),
            "measured_snr_db": preamble_snr['active_esn0_db'],
            "preamble_snr": preamble_snr,
            "snr_measurement_scale": "active_carrier_Es_N0_dB",
        }

    def _record_preamble_snr_point(self, ber_data):
        from python_rx.snr_measurement import selected_packet_snr
        records = getattr(self, '_preamble_snr_records', {})
        ids = [int(s['receiver_packet_id']) for s in ber_data.get('matched_block_samples', [])]
        summary = selected_packet_snr(records, ids)
        ber_data['preamble_snr'] = summary
        corrected = (summary['active_esn0_db'] if ids and
                     len(ids) == ber_data.get('samples_used') and
                     summary['invalid_packets'] == 0 else None)
        self._ber_scan_results.setdefault('primary_active_esn0_db', []).append(corrected)
        self._ber_scan_results.setdefault('preamble_snr', []).append(summary)

    def _ingest_decode_result(self, result: Dict[str, Any]) -> None:
        """
        Process a decode-result event from the RX decode path.

        Persists to decode_results.jsonl.  Attempts truth resolution
        against the TruthLedger.  Does NOT join to a PacketBundle.
        """
        self._decodes_received += 1

        packet_id_int = None
        rx_frame_seq = result.get("rx_frame_seq")
        try:
            canonical_packet_id = result.get("canonical_packet_id")
            if canonical_packet_id is not None:
                packet_id_int = int(canonical_packet_id)
            elif rx_frame_seq is not None:
                packet_id_int = self._recent_packet_id_by_seq.get(int(rx_frame_seq))
        except (TypeError, ValueError):
            packet_id_int = None
        self._update_packet_timing(
            packet_id_int,
            rx_frame_seq=rx_frame_seq,
            mac_decode_timestamp_s=result.get(
                "mac_decode_timestamp_s",
                result.get("decode_timestamp_s"),
            ),
            mac_decode_perf_s=result.get("mac_decode_perf_s"),
            mac_input_timestamp_s=result.get("mac_input_timestamp_s"),
            mac_input_perf_s=result.get("mac_input_perf_s"),
            backend_update_timestamp_s=time.time(),
            backend_update_perf_s=time.perf_counter(),
        )

        self._annotate_decode_with_pre_viterbi_errors(result)

        # DecodeExport already sends the complete decoded payload over ZMQ.
        # Do not depend on sparse console logging to populate the FEC panel.
        if result.get("decode_success", False):
            self._latest_decoded_packet_id = result.get("packet_id_decoded")
            self._latest_decoded_payload_text = _decoded_payload_display(result)
            log.info(
                "CLASSICAL-DECODE pkt=%s success=True message=%s",
                self._latest_decoded_packet_id,
                self._latest_decoded_payload_text.replace("\n", " | "),
            )

        # Persist
        if self._run_folder is not None:
            append_decode_result(self._run_folder, result)

        # Attempt truth resolution
        resolved = False
        if self._truth_ledger is not None:
            entry = resolve_decode_result(result, self._truth_ledger)
            if entry is not None:
                self._decodes_resolved += 1
                resolved = True
                log.info("Decode resolved: %s -> %s (loop_index=%d)",
                         result.get("decode_handle"),
                         entry.packet_id, entry.loop_index)
            else:
                log.debug("Decode unresolved: %s -> %s",
                          result.get("decode_handle"),
                          result.get("packet_id_decoded"))

        # QA: track recent decode events for windowed decode rate (HG-12)
        self._recent_decode_events.append((time.time(), resolved))
        if len(self._recent_decode_events) > self._RECENT_WINDOW:
            self._recent_decode_events = self._recent_decode_events[-self._RECENT_WINDOW:]

    def _annotate_decode_with_pre_viterbi_errors(self, result: Dict[str, Any]) -> None:
        """Attach/log pre-Viterbi error count for a successfully decoded frame.

        This is not an internal `decode_mac` metric. It is derived by matching
        the decode result's `rx_frame_seq` to the cached compare-boundary
        bundle and comparing that bundle's pre-decode hard decisions against
        truth for the same decoded packet.
        """
        from metrics.ber import compute_ber
        from metrics.demapper import encoding_to_n_bpsc

        if self._truth_ledger is None:
            return

        rx_frame_seq = result.get("rx_frame_seq")
        packet_id = result.get("packet_id_decoded")
        if rx_frame_seq is None or not packet_id:
            return

        try:
            bundle = self._recent_bundles_by_seq.get(int(rx_frame_seq))
        except (TypeError, ValueError):
            bundle = None
        if bundle is None or not bundle.hard_decision_bytes:
            return

        truth_entry = None
        for entry in self._truth_ledger.entries:
            if entry.packet_id == packet_id:
                truth_entry = entry
                break
        if truth_entry is None:
            return

        encoding = bundle.encoding if bundle.encoding is not None else result.get("encoding")
        if encoding is None:
            return

        try:
            n_bpsc = encoding_to_n_bpsc(int(encoding))
            _ber, n_errors, n_total = compute_ber(
                bundle.hard_decision_bytes,
                truth_entry.coded_bit_truth,
                n_bpsc,
            )
        except Exception:
            return

        result["pre_viterbi_bit_errors"] = int(n_errors)
        result["pre_viterbi_total_bits"] = int(n_total)
        result["pre_viterbi_ber"] = float(n_errors / n_total) if n_total > 0 else None
        self._latest_decoded_pre_viterbi_errors = int(n_errors)
        self._latest_decoded_pre_viterbi_total_bits = int(n_total)
        log.debug(
            "Decoded frame pre-Viterbi errors: seq=%s pkt=%s errors=%d/%d",
            rx_frame_seq,
            packet_id,
            n_errors,
            n_total,
        )

    def _ingest_bundle_from_zmq(self, data: Dict[str, Any]) -> None:
        """Construct a PacketBundle from ZMQ JSON and ingest it."""
        from recorded.reader import _flat_to_complex

        # Extract provisional metadata before constructing bundle
        extra = {}
        for key in ("symbol_count", "boundary_method", "flush_gap_s", "flush_reason",
                     "packet_id"):
            if key in data:
                extra[key] = data[key]

        bundle = PacketBundle(
            rx_packet_handle=data["rx_packet_handle"],
            session_id=data["session_id"],
            capture_timestamp_s=data["capture_timestamp_s"],
            rx_gain_db=data["rx_gain_db"],
            freq_offset_est_hz=data.get("freq_offset_est_hz", 0.0),
            snr_estimate_db=data.get("snr_estimate_db", 0.0),
            ltf_symbols=_flat_to_complex(data.get("ltf_symbols", [])),
            data_symbols=_flat_to_complex(data.get("data_symbols", [])),
            signal_header_symbols=None,
            packet_id_decoded=data.get("packet_id_decoded"),
            decode_success=data.get("decode_success", False),
            # Stage 5 fields from FrameSequencer
            rx_frame_seq=data.get("rx_frame_seq"),
            hard_decision_bytes=data.get("hard_decision_bytes"),
            loop_index=data.get("loop_index"),
            encoding=data.get("encoding"),
            frame_bytes=data.get("frame_bytes"),
            signal_valid=data.get("signal_valid", False),
            frame_complete=data.get("frame_complete", True),
        )
        packet_id = data.get("packet_id")
        try:
            packet_id_int = int(packet_id) if packet_id is not None else None
        except (TypeError, ValueError):
            packet_id_int = None
        if bundle.rx_frame_seq is not None:
            self._recent_bundles_by_seq[int(bundle.rx_frame_seq)] = bundle
            self._recent_bundle_seq_order.append(int(bundle.rx_frame_seq))
            if packet_id_int is not None:
                self._recent_packet_id_by_seq[int(bundle.rx_frame_seq)] = packet_id_int
            if len(self._recent_bundle_seq_order) > self._recent_bundle_seq_limit:
                stale_seq = self._recent_bundle_seq_order.pop(0)
                self._recent_bundles_by_seq.pop(stale_seq, None)
                self._recent_packet_id_by_seq.pop(stale_seq, None)
        self._update_packet_timing(
            packet_id_int,
            rx_frame_seq=bundle.rx_frame_seq,
        )
        # Track FrameSequencer diagnostic counters (cumulative, take latest max)
        fi = data.get("diag_foreign_ignored", 0)
        se = data.get("diag_same_enc_flushed", 0)
        ss = data.get("diag_symbols_skipped", 0)
        if fi > self._diag_foreign_ignored:
            self._diag_foreign_ignored = fi
        if se > self._diag_same_enc_flushed:
            self._diag_same_enc_flushed = se
        if ss > self._diag_symbols_skipped:
            self._diag_symbols_skipped = ss
        le = data.get("diag_lock_entered", 0)
        li = data.get("diag_lock_starts_ignored", 0)
        lc = data.get("diag_lock_completed", 0)
        lf = data.get("diag_lock_failed", 0)
        if le > self._diag_lock_entered:
            self._diag_lock_entered = le
        if li > self._diag_lock_starts_ignored:
            self._diag_lock_starts_ignored = li
        if lc > self._diag_lock_completed:
            self._diag_lock_completed = lc
        if lf > self._diag_lock_failed:
            self._diag_lock_failed = lf

        # Bundle still flows through metrics_engine (header stats, identity
        # accounting, persistence) but the classical BER path used for the
        # paired chart now lives entirely on the ai_raw tap so both BERs
        # come from the same post-FFT symbols.  See _ingest_ai_raw_packet.
        self._ingest_bundle(bundle, extra=extra)

    # ------------------------------------------------------------------
    # ZMQ listener
    # ------------------------------------------------------------------

    def _start_zmq_listener(self) -> None:
        """Start background thread to receive bundle/decode events from RX."""
        try:
            import zmq
        except ImportError:
            log.warning("ZMQ not available â€” live bundle ingestion disabled")
            return

        endpoint = f"tcp://127.0.0.1:{self._zmq_port}"
        ai_endpoint = f"tcp://127.0.0.1:{self._zmq_port + 1}"
        decode_endpoint = f"tcp://127.0.0.1:{self._zmq_port + 2}"
        self._zmq_running = True
        self._zmq_bundle_count = 0
        self._zmq_ai_count = 0
        self._zmq_decode_count = 0
        self._zmq_bundle_last_ts = None
        self._zmq_ai_last_ts = None
        self._zmq_decode_last_ts = None
        self._zmq_bundle_last_id = None
        self._zmq_ai_last_id = None
        self._zmq_decode_last_id = None

        def _listener():
            ctx = zmq.Context()
            sub = ctx.socket(zmq.SUB)
            sub.connect(endpoint)
            sub.subscribe(b"bundle")
            sub.setsockopt(zmq.RCVTIMEO, 500)  # 500ms poll timeout

            # Separate SUB for AI raw packets (AiFrameExtractor binds on port+1)
            ai_sub = ctx.socket(zmq.SUB)
            ai_sub.connect(ai_endpoint)
            ai_sub.subscribe(b"ai_raw")
            ai_sub.setsockopt(zmq.RCVTIMEO, 500)

            decode_sub = ctx.socket(zmq.SUB)
            decode_sub.connect(decode_endpoint)
            decode_sub.subscribe(b"decode")
            decode_sub.setsockopt(zmq.RCVTIMEO, 500)

            log.info("ZMQ SUB connected: %s + %s + %s", endpoint, ai_endpoint, decode_endpoint)

            poller = zmq.Poller()
            poller.register(sub, zmq.POLLIN)
            poller.register(ai_sub, zmq.POLLIN)
            poller.register(decode_sub, zmq.POLLIN)

            while self._zmq_running:
                try:
                    socks = dict(poller.poll(500))
                except zmq.ZMQError:
                    continue

                if sub in socks:
                    try:
                        parts = sub.recv_multipart(zmq.NOBLOCK)
                        if len(parts) == 2:
                            topic, payload = parts[0], parts[1]
                            data = json.loads(payload.decode("utf-8"))
                            if topic == b"bundle":
                                self._zmq_bundle_count += 1
                                self._zmq_bundle_last_ts = time.time()
                                self._zmq_bundle_last_id = str(
                                    data.get("rx_packet_handle") or data.get("rx_frame_seq") or ""
                                )
                                if self._zmq_bundle_count <= 3 or self._zmq_bundle_count % 100 == 0:
                                    log.info(
                                        "ZMQ bundle recv #%d id=%s",
                                        self._zmq_bundle_count,
                                        self._zmq_bundle_last_id,
                                    )
                                self._ingest_bundle_from_zmq(data)
                    except Exception as exc:
                        log.error("ZMQ listener error (main): %s", exc)

                if ai_sub in socks:
                    try:
                        parts = ai_sub.recv_multipart(zmq.NOBLOCK)
                        if len(parts) != 3:
                            raise RuntimeError("Live CNN packet is missing its binary IQ window part")
                        if len(parts) == 3:
                            received_wall = time.time()
                            parse_started = time.perf_counter()
                            data = json.loads(parts[1].decode("utf-8"))
                            from cnn_live.transport import decode_iq_part
                            data["_iq_windows"] = decode_iq_part(parts[2],data)
                            from cnn_live.transport import decode_iq_part
                            data["_iq_windows"] = decode_iq_part(parts[2],data)
                            self._record_ingest_timings({"json_parse": (time.perf_counter() - parse_started) * 1000})
                            data["_listener_received_wall_s"] = received_wall
                            self._zmq_ai_count += 1
                            self._zmq_ai_last_ts = time.time()
                            try:
                                self._zmq_ai_last_id = int(data.get("packet_id"))
                            except (TypeError, ValueError):
                                self._zmq_ai_last_id = None
                            if self._zmq_ai_count <= 3 or self._zmq_ai_count % 100 == 0:
                                log.info(
                                    "ZMQ ai_raw recv #%d packet_id=%s",
                                    self._zmq_ai_count,
                                    self._zmq_ai_last_id,
                                )
                            self._ingest_ai_raw_packet(data)
                    except Exception as exc:
                        log.error("ZMQ listener error (ai): %s", exc)

                if decode_sub in socks:
                    try:
                        parts = decode_sub.recv_multipart(zmq.NOBLOCK)
                        if len(parts) == 2:
                            data = json.loads(parts[1].decode("utf-8"))
                            self._zmq_decode_count += 1
                            self._zmq_decode_last_ts = time.time()
                            self._zmq_decode_last_id = str(
                                data.get("packet_id_decoded")
                                or data.get("rx_frame_seq")
                                or data.get("decode_handle")
                                or ""
                            )
                            if self._zmq_decode_count <= 3 or self._zmq_decode_count % 100 == 0:
                                log.info(
                                    "ZMQ decode recv #%d id=%s",
                                    self._zmq_decode_count,
                                    self._zmq_decode_last_id,
                                )
                            self._ingest_decode_result(data)
                    except Exception as exc:
                        log.error("ZMQ listener error (decode): %s", exc)

            sub.close()
            ai_sub.close()
            decode_sub.close()
            ctx.term()
            log.info("ZMQ listener stopped")

        self._zmq_thread = threading.Thread(target=_listener, daemon=True)
        self._zmq_thread.start()

    def _stop_zmq_listener(self) -> None:
        """Stop the ZMQ listener thread."""
        self._zmq_running = False
        if self._zmq_thread is not None:
            self._zmq_thread.join(timeout=2.0)
            self._zmq_thread = None

    def _launch_tx_rx(self, cfg: SessionConfig) -> None:
        """Validate and launch the coordinated Python TX/ARM RX session."""
        self._validate_tx_cyclic_buffer_config(cfg)
        self._launch_tx_rx_combined(cfg)

    @staticmethod
    def _validate_tx_cyclic_buffer_config(cfg: SessionConfig) -> None:
        """Validate TX timing before touching ARM/SDR state."""
        if float(cfg.tx_rate_pps) <= 0:
            raise ValueError("TX packet rate must be greater than zero")

    @staticmethod
    def _restart_iiod(host: str = PLUTO_HOST, timeout: float = 5.0) -> bool:
        """Restart iiod on PlutoSDR to release stale cyclic DMA buffers.

        The PlutoSDR's iiod daemon doesn't release cyclic DMA buffers on
        client disconnect.  Without this restart, consecutive sessions hit
        EBUSY (-16) and silently transmit stale data from the previous
        session's DMA buffer.

        Returns True if iiod was successfully restarted, False on error.
        """
        try:
            import paramiko
        except ImportError:
            log.warning("paramiko not installed â€” skipping iiod restart")
            return False

        ssh = None
        try:
            ssh = paramiko.SSHClient()
            ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            ssh.connect(host, username="root", password="analog", timeout=5)
            channel = ssh.get_transport().open_session(timeout=timeout)
            channel.exec_command(
                "killall -9 iiod 2>/dev/null || true; "
                "sleep 1; /usr/sbin/iiod -D"
            )
            # iiod intentionally keeps this channel open.  Never wait for an
            # exit status; close SSH after launch and verify the daemon port.
            time.sleep(2)
        except Exception as exc:
            log.warning("iiod restart failed (SSH): %s", exc)
            return False
        finally:
            if ssh is not None:
                ssh.close()

        # Wait for iiod to come back (probe port 30431 â€” default iiod port)
        import socket
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                s = socket.create_connection((host, 30431), timeout=2)
                s.close()
                log.info("iiod restarted; daemon reachable on %s:30431", host)
                return True
            except (OSError, socket.timeout):
                time.sleep(1)

        log.warning("iiod restart: daemon not reachable after %.0fs", timeout)
        return False

    @staticmethod
    def _txrx_log_has_ebusy(path: Path) -> bool:
        """Return whether TXRX failed because Pluto's IIO buffer was busy."""
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return False
        return (
            "Unable to create buffer: -16" in text
            or "Open unlocked: -16" in text
            or "Device or resource busy" in text
        )

    @staticmethod
    def _restart_edge_rx(cfg: SessionConfig, timeout: float = 8.0) -> bool:
        """Restart the Pluto ARM receiver after iiod resets the IIO state."""
        try:
            import paramiko
            import shlex
        except ImportError:
            log.warning("paramiko not installed; cannot restart ARM edge receiver")
            return False

        values = [
            "/tmp/host_iq_soft_20261117/edge_rx_daemon",
            "--dest", EDGE_RX_PC_HOST,
            "--port", EDGE_RX_DATA_PORT,
            "--control-port", EDGE_RX_CONTROL_PORT,
            "--freq", int(cfg.carrier_freq_hz),
            "--rate", int(cfg.sample_rate_hz),
            "--gain", int(cfg.rx_gain_db),
            "--channel", int(getattr(cfg, "rf_channel", 0)),
            "--buffer", 65536,
            "--candidate", 16384,
            "--stf-threshold", 0.65,
            "--stf-power-ratio", 8.0,
            "--stf-plateau", 12,
            "--ltf-threshold", 0.70,
            "--cooldown", 40000,
            "--reject-cooldown", 4000,
            "--wait-control", 1,
        ]
        daemon_command = " ".join(shlex.quote(str(value)) for value in values)
        from tools.build_host_iq import verify as verify_host_iq_build
        verify_host_iq_build()
        expected_binary = Path(__file__).resolve().parents[1] / "release/arm/pluto/edge_rx_daemon"
        expected_sha = hashlib.sha256(expected_binary.read_bytes()).hexdigest()
        remote_command = (
            f"actual=$(sha256sum /tmp/host_iq_soft_20261117/edge_rx_daemon); "
            f"test \"${{actual%% *}}\" = {shlex.quote(expected_sha)} || "
            "{ echo 'ARM receiver binary differs from the local verified release' >&2; exit 3; }; "
            "killall edge_rx_daemon 2>/dev/null || true; "
            "rm -f /tmp/edge_rx.pid; "
            f"nohup {daemon_command} >/tmp/edge_rx.log 2>&1 & "
            "echo $! >/tmp/edge_rx.pid; sleep 1; "
            "kill -0 $(cat /tmp/edge_rx.pid)"
        )

        ssh = None
        try:
            ssh = paramiko.SSHClient()
            ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            ssh.connect(
                PLUTO_HOST,
                username=os.environ.get("PLUTO_USER", "root"),
                password=os.environ.get("PLUTO_PASSWORD", "analog"),
                timeout=timeout,
            )
            from tools.edge_rx_pluto import run as remote_run, upload, REMOTE_BINARY
            remote_run(ssh,'mkdir -p /tmp/host_iq_soft_20261117')
            upload(ssh,expected_binary,REMOTE_BINARY)
            last_status = -1
            last_error = ""
            for attempt in range(2):
                _, stdout, stderr = ssh.exec_command(remote_command, timeout=timeout)
                last_status = stdout.channel.recv_exit_status()
                last_error = stderr.read().decode(
                    "utf-8", errors="replace").strip()
                if last_status == 0:
                    log.info(
                        "ARM edge receiver restarted: dest=%s:%d "
                        "freq=%.3fMHz rate=%.3fMsps gain=%ddB attempt=%d/2",
                        EDGE_RX_PC_HOST,
                        EDGE_RX_DATA_PORT,
                        cfg.carrier_freq_hz / 1e6,
                        cfg.sample_rate_hz / 1e6,
                        int(cfg.rx_gain_db),
                        attempt + 1,
                    )
                    return True
                if attempt == 0:
                    log.warning(
                        "ARM edge receiver exited during post-iiod startup; "
                        "retrying once: %s",
                        last_error,
                    )
                    time.sleep(1)
            log.error(
                "ARM edge receiver failed to restart (rc=%d): %s",
                last_status,
                last_error,
            )
            return False
        except Exception as exc:
            log.error("ARM edge receiver restart failed: %s", exc)
            return False
        finally:
            if ssh is not None:
                ssh.close()

    def _launch_tx_rx_combined(
        self, cfg: SessionConfig, ebusy_retry: bool = False,
    ) -> None:
        """Launch combined TX+RX in a single process (cyclic DMA, ISS-023)."""
        from tx.launcher import launch_txrx

        configured_transport = getattr(cfg, "rx_transport", None)
        selected_transport = (
            os.environ.get("PLUTO_RX_TRANSPORT")
            or configured_transport
            or "edge_udp"
        ).strip().lower()
        if selected_transport not in ("iio", "edge_udp"):
            raise ValueError(f"Unsupported RX transport: {selected_transport}")
        if configured_transport and configured_transport != selected_transport:
            log.info(
                "RX transport overridden by PLUTO_RX_TRANSPORT: %s -> %s",
                configured_transport,
                selected_transport,
            )

        # Restart iiod to release any stale cyclic DMA buffers from prior
        # sessions.  Without this, the TX sink hits EBUSY (-16) and the SDR
        # silently keeps transmitting the previous session's waveform.
        from python_radio.safety import RadioLease, application_owners, process_identity
        previous_lease = getattr(self, '_radio_lease', None)
        if previous_lease is not None:
            previous_lease.close()
        self._radio_lease = RadioLease(PLUTO_HOST,
            owners=application_owners()+[process_identity(os.getppid())],
            status_path=self._run_folder / 'backend_radio_guard.json').start()
        self._radio_lease.ensure_alive()
        self._restart_iiod()
        edge_ready = True
        if selected_transport == "edge_udp":
            edge_ready = self._restart_edge_rx(cfg)
            if not edge_ready and os.environ.get("PLUTO_REQUIRE_EDGE_UDP", "0") == "1":
                log.warning("Required ARM edge receiver restart failed; retrying once")
                time.sleep(2)
                edge_ready = self._restart_edge_rx(cfg, timeout=15.0)
        if selected_transport == "edge_udp" and not edge_ready:
            if os.environ.get("PLUTO_REQUIRE_EDGE_UDP", "0") == "1":
                raise RuntimeError(
                    "ARM edge receiver did not restart; edge_udp is required "
                    "for this SDR scan. Check SSH on Pluto port 22 and iiod "
                    "on port 30431, then retry."
                )
            log.warning(
                "Preferred ARM edge receiver did not restart; falling back to IIO"
            )
            selected_transport = "iio"
        cfg.rx_transport = selected_transport
        self._start_network_monitor()

        # Start ZMQ listener before launch so no messages are missed
        self._start_zmq_listener()

        (self._run_folder / "tx_ready").unlink(missing_ok=True)
        self._txrx_buffer_monitor_started_perf = time.perf_counter()
        self._radio_lease.ensure_alive()
        self._txrx_proc = launch_txrx(
            radio_lease_token=self._radio_lease.token,
            carrier_freq_hz=cfg.carrier_freq_hz,
            sample_rate_hz=cfg.sample_rate_hz,
            tx_gain_db=cfg.tx_gain_db,
            tx_rate_pps=cfg.tx_rate_pps,
            rx_gain_db=cfg.rx_gain_db,
            session_id=self._session_id or "",
            zmq_pub_port=self._zmq_port,
            encoding=self._session_encoding,
            frame_lock_mode=self._frame_lock_mode,
            tx_payload_path=str(self._tx_payload_path.resolve()),
            log_dir=self._run_folder,
            rx_gain_mode=getattr(cfg, 'rx_gain_mode', 'manual'),
            sync_short_threshold=getattr(cfg, 'sync_short_threshold', 0.74),
            sync_short_min_plateau=int(getattr(cfg, 'sync_short_min_plateau', 1)),
            rf_channel=int(getattr(cfg, 'rf_channel', 0)),
            bypass_hardware_pre_eq=bool(getattr(cfg, 'bypass_hardware_pre_eq', False)),
            viterbi_enabled=bool(getattr(cfg, 'viterbi_enabled', True)),
            rx_transport=selected_transport,
            control_file=str(self._run_folder / "tx_control.json"),
            channel_overlay_path=str(self._run_folder / "waveform_channel_overlay.json"),
        )
        self._health.register("txrx", self._txrx_proc)

        # Poll for TX ready marker (same protocol as separate mode)
        import time as _time
        ready_path = self._run_folder / "tx_ready"
        progress_path = self._run_folder / "startup_progress.json"
        timeout_s = 45
        avg_startup_s = self._load_avg_startup_time()
        log.info("Waiting for TXRX ready marker: %s (timeout %ds, avg %.1fs)",
                 ready_path, timeout_s, avg_startup_s)
        start_wait = _time.time()
        deadline = start_wait + timeout_s
        while _time.time() < deadline:
            elapsed = _time.time() - start_wait
            self._write_startup_progress(progress_path, elapsed, avg_startup_s)
            if ready_path.exists():
                log.info("TXRX ready marker found â€” flowgraph running")
                actual_wait = _time.time() - start_wait
                self._record_startup_time(actual_wait)
                self._write_startup_progress(progress_path, actual_wait, avg_startup_s, done=True)
                self._radio_start_time = _time.time()
                break
            if self._txrx_proc.poll() is not None:
                log.error("TXRX process exited during startup (rc=%d)",
                          self._txrx_proc.returncode)
                elapsed = _time.time() - start_wait
                return_code = self._txrx_proc.returncode
                txrx_log = self._run_folder / "txrx.log"
                is_ebusy = self._txrx_log_has_ebusy(txrx_log)
                self._health.unregister("txrx")
                self._txrx_proc = None
                if is_ebusy and not ebusy_retry:
                    try:
                        txrx_log.replace(
                            self._run_folder / "txrx_startup_attempt1.log")
                    except OSError as exc:
                        log.warning("Could not preserve first TXRX startup log: %s", exc)
                    log.warning(
                        "Pluto IIO buffer is busy; restarting iiod and retrying once")
                    self._stop_zmq_listener()
                    self._stop_network_monitor()
                    return self._launch_tx_rx_combined(cfg, ebusy_retry=True)
                self._write_startup_progress(
                    progress_path, elapsed, avg_startup_s, phase="error")
                reason = (
                    "Pluto IIO buffer remained busy"
                    if is_ebusy else "TXRX process exited"
                )
                raise RuntimeError(f"{reason} during startup (rc={return_code})")
            _time.sleep(0.5)
        else:
            log.error("TXRX ready marker not found within %ds; startup failed",
                        timeout_s)
            self._write_startup_progress(
                progress_path, timeout_s, avg_startup_s, phase="error")
            raise RuntimeError(
                f"TXRX ready marker not found within {timeout_s}s")



    # ------------------------------------------------------------------
    # Startup progress helpers
    # ------------------------------------------------------------------

    _STARTUP_HISTORY_FILE = "runs/.startup_times.json"
    _DEFAULT_AVG_STARTUP_S = 30.0
    _MAX_HISTORY = 10

    def _load_avg_startup_time(self) -> float:
        """Load average TX startup time from history file."""
        try:
            p = Path(self._STARTUP_HISTORY_FILE)
            if p.exists():
                times = json.loads(p.read_text(encoding="utf-8"))
                if times:
                    return sum(times) / len(times)
        except Exception:
            pass
        return self._DEFAULT_AVG_STARTUP_S

    def _record_startup_time(self, seconds: float) -> None:
        """Append a startup time to the history file (keep last N)."""
        try:
            p = Path(self._STARTUP_HISTORY_FILE)
            times = []
            if p.exists():
                times = json.loads(p.read_text(encoding="utf-8"))
            times.append(round(seconds, 1))
            times = times[-self._MAX_HISTORY:]
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(times), encoding="utf-8")
        except Exception as exc:
            log.debug("Could not save startup time: %s", exc)

    @staticmethod
    def _write_startup_progress(
        path: Path,
        elapsed_s: float,
        avg_s: float,
        done: bool = False,
        phase: Optional[str] = None,
    ) -> None:
        """Write startup_progress.json for GUI consumption."""
        try:
            data = {
                "phase": phase or ("ready" if done else "waiting_for_tx"),
                "elapsed_s": round(elapsed_s, 1),
                "avg_startup_s": round(avg_s, 1),
            }
            path.write_text(json.dumps(data), encoding="utf-8")
        except Exception:
            pass
