"""
Enums for all typed fields used in canonical data objects.
See docs/CONTRACTS.md and docs/DECISIONS.md for rationale behind each value set.
"""

from enum import Enum


class SessionMode(str, Enum):
    """Operating mode for a session. Exactly two values — synthetic mode does not exist."""
    LIVE = "live"
    RECORDED = "recorded"


class SessionState(str, Enum):
    """Session lifecycle states managed by the backend state machine."""
    IDLE = "idle"
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"
    ERROR = "error"


class SystemLoadStatus(str, Enum):
    """Qualitative system load status derived from processing backlog depth."""
    NORMAL = "normal"
    HIGH = "high"
    OVERLOADED = "overloaded"


class MatchType(str, Enum):
    """How a received packet's identity was resolved against the TruthLedger."""
    DECODED = "decoded"               # packet_id recovered via successful decode
    LOOKUP = "lookup"                 # packet_id resolved via alternative lookup
    SIGNAL_IDENTITY = "signal_identity"  # Stage 5: identity from SIGNAL-field codebook
    UNMATCHED = "unmatched"           # could not resolve; excluded from BER


class ProcessState(str, Enum):
    """Health state of a subprocess (TX, RX, or backend)."""
    RUNNING = "running"
    STOPPED = "stopped"
    ERROR = "error"
    UNKNOWN = "unknown"


class ModulationMode(str, Enum):
    """
    Validated modulation modes for the demo.
    Only modes that are verified end-to-end in the TX/RX path are listed here.
    Do not add modes that have not been validated.
    See docs/DECISIONS.md — Modulation Policy.
    """
    BPSK_1_2 = "bpsk_1_2"
    QPSK_1_2 = "qpsk_1_2"
    QPSK_3_4 = "qpsk_3_4"
    QAM16_1_2 = "qam16_1_2"
    QAM64_2_3 = "qam64_2_3"  # Experimental in this isolated trial.
