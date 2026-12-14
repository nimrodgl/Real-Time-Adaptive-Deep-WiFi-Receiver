"""
MetricsEngine — Stage 5 identity resolution, BER, and accounting.

Processes PacketBundles from the RX path:
  1. Identity resolution via SIGNAL length or separated known codewords
  2. Pre-decode BER computation against coded_bit_truth
  3. Symbol accuracy computation
  4. Suppression accounting with explicit reason tracking

Key design constraints (from DECISIONS.md amendments):
  - BER uses only pre-decode hard-decision bytes (decode-independent)
  - Normal identity comes from the SIGNAL field codebook
  - Controlled equal-length experiments use a strict nearest-codeword match
  - Identity is only used when signal_valid is True
  - Decode/CRC outcomes do not affect BER presence or value
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from contracts.enums import MatchType
from contracts.models import PacketBundle, TruthLedger
from metrics.ber import compute_ber
from metrics.demapper import encoding_to_n_bpsc
from metrics.symbol_accuracy import compute_symbol_accuracy
from metrics.truth_resolver import resolve_coded_truth

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Suppression reasons — tracked separately for observability
# ---------------------------------------------------------------------------

class SuppressionReason:
    SIGNAL_INVALID = "signal_invalid"           # signal_valid=False
    UNKNOWN_IDENTITY = "unknown_frame_identity"  # codebook lookup miss
    NO_HARD_BYTES = "no_hard_decision_bytes"     # hard_decision_bytes missing/empty
    FRAME_INCOMPLETE = "frame_incomplete"           # FrameSequencer flushed before n_sym
    TRUTH_LENGTH_MISMATCH = "truth_length_mismatch"  # hard bytes vs coded_bit_truth length (complete frames only)
    NO_TRUTH_ENTRY = "no_truth_entry"            # loop_index not in ledger


@dataclass
class SuppressionAccounting:
    """Tracks suppression counts by reason."""
    counts: Dict[str, int] = field(default_factory=dict)
    total_suppressed: int = 0
    total_processed: int = 0
    total_ber_computed: int = 0

    def record_suppression(self, reason: str) -> None:
        self.counts[reason] = self.counts.get(reason, 0) + 1
        self.total_suppressed += 1

    def record_success(self) -> None:
        self.total_ber_computed += 1

    def increment_processed(self) -> None:
        self.total_processed += 1

    def summary(self) -> Dict[str, object]:
        return {
            "total_processed": self.total_processed,
            "total_ber_computed": self.total_ber_computed,
            "total_suppressed": self.total_suppressed,
            "suppression_reasons": dict(self.counts),
        }


@dataclass
class BerResult:
    """Result of BER computation for a single bundle."""
    ber: float
    n_errors: int
    n_total_bits: int
    loop_index: int
    packet_id: str
    match_type: MatchType
    symbol_accuracy: Optional[float] = None


# ---------------------------------------------------------------------------
# MetricsEngine
# ---------------------------------------------------------------------------

class MetricsEngine:
    """
    Stateful engine that resolves identity and computes BER for PacketBundles.

    Initialized with a TruthLedger and session encoding. Processes bundles
    one at a time via process_bundle().
    """

    def __init__(
        self,
        truth_ledger: TruthLedger,
        encoding: int,
        codebook: List[int],
    ):
        self._truth = truth_ledger
        self._encoding = encoding
        self._n_bpsc = encoding_to_n_bpsc(encoding)
        self._codebook = list(codebook)  # raw PSDU sizes for diagnostics

        # Accounting
        self.accounting = SuppressionAccounting()

        # BER series for GUI
        self._ber_series: List[Tuple[int, float]] = []  # (frame_index, ber)

        # Weighted BER accumulators (total_errors / total_bits)
        self._total_bit_errors: int = 0
        self._total_bits_compared: int = 0

        # Latest SNR from any signal-valid frame (independent of BER success)
        self._latest_snr_db: Optional[float] = None

        # Header identity diagnostics
        self._header_hist: Dict[Tuple[int, int], int] = {}  # (encoding, frame_bytes) -> count
        self._signal_valid_count: int = 0
        self._signal_invalid_count: int = 0
        self._codebook_matched_count: int = 0
        self._ber_low_count: int = 0   # BER < 0.1
        self._ber_high_count: int = 0  # BER >= 0.1

    def reset_ber(self) -> None:
        """Clear BER series and accumulators, keeping codebook/truth intact."""
        self._ber_series.clear()
        self._total_bit_errors = 0
        self._total_bits_compared = 0
        self._ber_low_count = 0
        self._ber_high_count = 0

    def process_bundle(self, bundle: PacketBundle) -> Optional[BerResult]:
        """
        Process a single PacketBundle through identity → BER pipeline.

        Returns BerResult if BER was computed, None if suppressed.
        Suppression reason is always recorded in self.accounting.
        """
        self.accounting.increment_processed()

        # Track header identity diagnostics
        key_diag = (bundle.encoding, bundle.frame_bytes)
        self._header_hist[key_diag] = self._header_hist.get(key_diag, 0) + 1
        if bundle.signal_valid:
            self._signal_valid_count += 1
        else:
            self._signal_invalid_count += 1

        # Gate 1: SIGNAL field must be valid
        if not bundle.signal_valid:
            self.accounting.record_suppression(SuppressionReason.SIGNAL_INVALID)
            log.debug("Suppressed %s: signal_invalid", bundle.rx_packet_handle)
            return None

        # SNR: update from any signal-valid frame, independent of BER success.
        # The LTF-based LS SNR estimate is valid whenever the signal field is.
        if bundle.snr_estimate_db is not None:
            self._latest_snr_db = bundle.snr_estimate_db

        # Gate 2: hard-decision bytes must be present. Equal-length packet
        # identities require these decisions for coded-truth resolution.
        if not bundle.hard_decision_bytes:
            self.accounting.record_suppression(SuppressionReason.NO_HARD_BYTES)
            log.debug("Suppressed %s: no_hard_decision_bytes", bundle.rx_packet_handle)
            return None

        # Gate 2b: frame must be complete (all n_sym symbols captured)
        if not bundle.frame_complete:
            self.accounting.record_suppression(SuppressionReason.FRAME_INCOMPLETE)
            log.debug("Suppressed %s: frame_incomplete (have %d bytes)",
                      bundle.rx_packet_handle, len(bundle.hard_decision_bytes))
            return None

        # Gate 3: resolve by SIGNAL length when unique, otherwise require a
        # clearly separated nearest coded truth among same-length payloads.
        if bundle.encoding != self._encoding:
            resolution = None
        else:
            resolution = resolve_coded_truth(
                self._truth,
                bundle.encoding,
                bundle.frame_bytes,
                bundle.hard_decision_bytes,
                self._n_bpsc,
            )
        if resolution is None:
            self.accounting.record_suppression(SuppressionReason.UNKNOWN_IDENTITY)
            log.debug(
                "Suppressed %s: ambiguous/unknown frame identity "
                "(encoding=%s, frame_bytes=%s)",
                bundle.rx_packet_handle, bundle.encoding, bundle.frame_bytes,
            )
            return None
        truth_entry = resolution.entry
        loop_index = truth_entry.loop_index
        self._codebook_matched_count += 1

        # Gate 5: length match between hard bytes and coded_bit_truth
        if len(bundle.hard_decision_bytes) != len(truth_entry.coded_bit_truth):
            self.accounting.record_suppression(SuppressionReason.TRUTH_LENGTH_MISMATCH)
            log.debug("Suppressed %s: truth_length_mismatch (rx=%d, truth=%d)",
                      bundle.rx_packet_handle,
                      len(bundle.hard_decision_bytes),
                      len(truth_entry.coded_bit_truth))
            return None

        # Compute BER
        ber, n_errors, n_total = compute_ber(
            bundle.hard_decision_bytes,
            truth_entry.coded_bit_truth,
            self._n_bpsc,
        )

        # Compute symbol accuracy if symbol PDUs are available
        sym_acc = None
        if truth_entry.symbol_truth and bundle.data_symbols:
            try:
                sym_acc, _, _ = compute_symbol_accuracy(
                    bundle.data_symbols,
                    truth_entry.symbol_truth,
                    self._n_bpsc,
                )
            except ValueError:
                pass  # length mismatch — symbols are best-effort

        self.accounting.record_success()

        # Weighted BER accumulators
        self._total_bit_errors += n_errors
        self._total_bits_compared += n_total

        if ber < 0.1:
            self._ber_low_count += 1
        else:
            self._ber_high_count += 1

        result = BerResult(
            ber=ber,
            n_errors=n_errors,
            n_total_bits=n_total,
            loop_index=loop_index,
            packet_id=truth_entry.packet_id,
            match_type=resolution.match_type,
            symbol_accuracy=sym_acc,
        )

        self._ber_series.append((self.accounting.total_processed, ber))

        log.info("BER computed: %s -> %s (loop=%d) ber=%.6f (%d/%d bits)",
                 bundle.rx_packet_handle, truth_entry.packet_id,
                 loop_index, ber, n_errors, n_total)

        return result

    @property
    def header_stats(self) -> Dict[str, object]:
        """Header identity diagnostic summary."""
        # Top 10 observed (encoding, frame_bytes) pairs by count
        sorted_pairs = sorted(self._header_hist.items(), key=lambda x: -x[1])[:10]
        top_pairs = [
            {"encoding": e, "frame_bytes": fb, "count": c}
            for (e, fb), c in sorted_pairs
        ]
        return {
            "signal_valid_count": self._signal_valid_count,
            "signal_invalid_count": self._signal_invalid_count,
            "total": self._signal_valid_count + self._signal_invalid_count,
            "top_pairs": top_pairs,
            "codebook_entries": [
                {"encoding": self._encoding, "frame_bytes": psdu, "loop_index": i}
                for i, psdu in enumerate(self._codebook)
            ],
            "codebook_matched_count": self._codebook_matched_count,
            "ber_low_count": self._ber_low_count,
            "ber_high_count": self._ber_high_count,
        }

    @property
    def ber_series(self) -> List[Tuple[int, float]]:
        """BER time series as (frame_index, ber) pairs."""
        return list(self._ber_series)

    @property
    def average_ber(self) -> Optional[float]:
        """Weighted average BER = total_bit_errors / total_bits_compared."""
        if self._total_bits_compared == 0:
            return None
        return self._total_bit_errors / self._total_bits_compared

    @property
    def latest_snr_db(self) -> Optional[float]:
        """Most recent SNR (dB) from any signal-valid frame, or None."""
        return self._latest_snr_db
