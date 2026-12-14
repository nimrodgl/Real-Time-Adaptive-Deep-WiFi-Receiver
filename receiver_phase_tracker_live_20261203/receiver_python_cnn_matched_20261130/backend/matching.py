"""Match decoded packet identities to transmitted packet records."""

import logging
from typing import Any, Dict, Optional

from contracts.models import LedgerEntry, TruthLedger

log = logging.getLogger(__name__)


def resolve_decode_result(
    result: Dict[str, Any],
    truth_ledger: TruthLedger,
) -> Optional[LedgerEntry]:
    """
    Attempt to resolve a decode result against the TruthLedger.

    Returns the matching LedgerEntry if packet_id_decoded is found,
    or None if decode failed or packet_id is not in the ledger.
    """
    packet_id = result.get("packet_id_decoded")
    if not packet_id:
        return None

    for entry in truth_ledger.entries:
        if entry.packet_id == packet_id:
            log.debug("Decode resolved: %s → truth entry %s (loop_index=%d)",
                      result.get("decode_handle"), packet_id, entry.loop_index)
            return entry

    log.debug("Decode unresolved: %s → packet_id %s not in ledger",
              result.get("decode_handle"), packet_id)
    return None
