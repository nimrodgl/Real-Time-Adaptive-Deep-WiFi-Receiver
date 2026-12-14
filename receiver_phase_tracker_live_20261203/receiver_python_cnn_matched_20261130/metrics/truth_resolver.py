"""Resolve controlled equal-length packets against known coded truths."""

from dataclasses import dataclass
from typing import Optional

from contracts.enums import MatchType
from contracts.models import LedgerEntry, TruthLedger
from metrics.ber import compute_ber


@dataclass(frozen=True)
class TruthResolution:
    entry: LedgerEntry
    match_type: MatchType
    ber: float
    margin: float


def resolve_coded_truth(
    truth_ledger: TruthLedger,
    encoding: int,
    frame_bytes: int,
    hard_decisions: list[int],
    n_bpsc: int,
    *,
    minimum_margin: float = 0.05,
    maximum_ber: float = 0.30,
) -> Optional[TruthResolution]:
    """Resolve a frame by length, or by a clearly separated coded truth.

    Equal-length candidates are accepted only when the best candidate is both
    plausible and separated from the runner-up. This avoids sequence-based
    identity errors when the edge receiver drops a physical transmission.
    """
    if not hard_decisions:
        return None
    candidates = [
        entry for entry in truth_ledger.entries
        if int(entry.psdu_size) == int(frame_bytes)
    ]
    if not candidates:
        return None

    scored = []
    for entry in candidates:
        if len(entry.coded_bit_truth) != len(hard_decisions):
            continue
        ber, _errors, _total = compute_ber(
            hard_decisions, entry.coded_bit_truth, n_bpsc
        )
        scored.append((ber, entry.loop_index, entry))
    if not scored:
        return None
    scored.sort(key=lambda item: (item[0], item[1]))
    best_ber, _index, best_entry = scored[0]
    if len(scored) == 1:
        return TruthResolution(
            best_entry, MatchType.SIGNAL_IDENTITY, best_ber, 1.0
        )

    margin = scored[1][0] - best_ber
    if best_ber > maximum_ber or margin < minimum_margin:
        return None
    return TruthResolution(best_entry, MatchType.LOOKUP, best_ber, margin)
