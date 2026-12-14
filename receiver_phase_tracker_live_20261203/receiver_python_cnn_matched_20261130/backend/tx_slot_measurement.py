"""Count cyclic SDR packet opportunities from the receiver ADC sample clock.

The TX DMA loop contains exactly one packet.  TX and RX use the Pluto sample
clock, so successive packet starts differ by one loop period in ADC samples.
We use selected paired packets to anchor the phase and bound the observation
window. A gap in that selected set is not necessarily a lost decode: the scan
can exclude a successfully decoded packet after reaching its sample quota.
"""

import bisect
import json
import logging
import time
from pathlib import Path


log = logging.getLogger(__name__)


def _read_snapshot(path, parse, *, attempts=12, retry_delay_s=0.025):
    """Read a live atomic snapshot despite brief Windows sharing conflicts.

    Never substitute cached data. Persistent errors still fail certification.
    The default wait is bounded to 275 ms, outside packet processing.
    """
    for attempt in range(attempts):
        try:
            result = parse(path.read_text(encoding="utf-8"))
        except (PermissionError, FileNotFoundError, json.JSONDecodeError):
            if attempt + 1 == attempts:
                raise
            time.sleep(retry_delay_s)
        else:
            if attempt:
                log.info("RF-slot snapshot read recovered: %s after %d retries", path, attempt)
            return result


def _read_json_snapshot(path, **kwargs):
    return _read_snapshot(path, json.loads, **kwargs)


def clock_check_stop_reason(check):
    reason = str(check.get("reason", ""))
    unavailable = reason.startswith(("tx_configuration_unavailable:",
                                     "edge_clock_ledger_unavailable:"))
    return "rf_slot_evidence_unavailable" if unavailable else "rf_slot_clock_invalid"


def measure_cyclic_tx_slots(run_folder, accepted, *, max_join_ms=80.0,
                            max_phase_error_ms=3.0):
    """Return a packet count or a reason why it cannot be certified.

    Windows scheduler bursts delayed one live STF tag by 63 ms. The 80 ms
    join window is safe only with the required unique revision-wide ordinal
    offset and ADC-clock phase checks below.
    """
    folder = Path(run_folder)
    try:
        config = _read_json_snapshot(folder / "txrx_config.json")
        payload = _read_json_snapshot(folder / "tx_payload.json")
        diag = _read_json_snapshot(folder / "txrx_diag.json")
    except (OSError, ValueError) as exc:
        return {"valid": False, "reason": f"tx_configuration_unavailable:{exc}"}
    if (config.get("rx_transport") != "edge_udp"
            or diag.get("tx_mode") != "cyclic"
            or len(payload.get("packets", [])) != 1):
        return {"valid": False, "reason": "requires_one_packet_cyclic_edge_udp"}
    period = int(diag.get("tx_loop_period_samples") or 0)
    sample_rate = float(config.get("sample_rate_hz") or 0)
    if period <= 0 or sample_rate <= 0 or len(accepted) < 2:
        return {"valid": False, "reason": "insufficient_clock_or_packets"}
    ledger_path = folder / "edge_candidate_clock.jsonl"
    try:
        ledger = _read_snapshot(ledger_path, lambda value: [
            json.loads(line) for line in value.splitlines() if line.strip()
        ])
    except (OSError, ValueError) as exc:
        return {"valid": False, "reason": f"edge_clock_ledger_unavailable:{exc}"}
    if not ledger:
        return {"valid": False, "reason": "empty_edge_clock_ledger"}
    ledger.sort(key=lambda entry: float(entry["emitted_wall_s"]))
    times = [float(entry["emitted_wall_s"]) for entry in ledger]
    # Candidate arrivals can burst after RX queueing, so nearest timestamp
    # alone is ambiguous. The overlay index increments once per edge candidate
    # and resets on retune. Find one edge-ordinal offset for each revision,
    # then require every decoded packet to satisfy that same offset and time.
    by_revision = {}
    direct_count = sum(sample.get("edge_candidate_ordinal") is not None
                       for sample in accepted)
    if 0 < direct_count < len(accepted):
        return {"valid": False, "reason": "partial_direct_source_identity"}
    direct = direct_count == len(accepted)
    for sample in accepted:
        if direct:
            continue
        revision = sample.get("channel_config_revision_ns")
        index = sample.get("channel_packet_index")
        stamp = sample.get("stf_timestamp_s")
        if revision is None or index is None or stamp is None:
            return {"valid": False, "reason": "missing_decoded_candidate_identity"}
        by_revision.setdefault(revision, []).append(sample)
    by_ordinal = {int(entry["candidate_ordinal"]): entry for entry in ledger}
    matched = []
    if direct:
        for sample in accepted:
            entry = by_ordinal.get(int(sample["edge_candidate_ordinal"]))
            if (entry is None or
                    sample.get("edge_stream_id") != entry["stream_id"] or
                    sample.get("edge_adc_sample_index") != entry["adc_sample_index"] or
                    sample.get("edge_stf_offset") != entry["stf_offset"]):
                return {"valid": False, "reason": "direct_source_identity_mismatch"}
            # Identity travelled in-band with the exact samples; host delivery
            # latency is diagnostic, never the basis for the association.
            stamp = sample.get("stf_timestamp_s")
            error_ms = (abs(float(entry["emitted_wall_s"]) - float(stamp)) * 1000
                        if stamp is not None else 0.0)
            matched.append((sample, entry, error_ms))
    tolerance_s = max_join_ms / 1000.0
    for samples in by_revision.values():
        votes = {}
        for sample in samples:
            stamp = float(sample["stf_timestamp_s"])
            start = bisect.bisect_left(times, stamp - tolerance_s)
            stop = bisect.bisect_right(times, stamp + tolerance_s)
            for entry in ledger[start:stop]:
                offset = int(entry["candidate_ordinal"]) - int(
                    sample["channel_packet_index"])
                votes[offset] = votes.get(offset, 0) + 1
        if not votes:
            return {"valid": False, "reason": "edge_candidate_join_out_of_tolerance"}
        best = max(votes.values())
        offsets = [offset for offset, count in votes.items() if count == best]
        if len(offsets) != 1 or best != len(samples):
            return {"valid": False, "reason": "edge_overlay_sequence_mismatch"}
        offset = offsets[0]
        for sample in samples:
            entry = by_ordinal.get(int(sample["channel_packet_index"]) + offset)
            if entry is None:
                return {"valid": False, "reason": "edge_candidate_ordinal_missing"}
            error_ms = abs(float(entry["emitted_wall_s"])
                           - float(sample["stf_timestamp_s"])) * 1000
            if error_ms > max_join_ms:
                return {"valid": False, "reason": "edge_candidate_join_out_of_tolerance"}
            matched.append((sample, entry, error_ms))
    ordinals = [int(entry["candidate_ordinal"]) for _, entry, _ in matched]
    if len(set(ordinals)) != len(ordinals):
        return {"valid": False, "reason": "duplicate_edge_candidate_join"}
    stream_ids = {entry["stream_id"] for _, entry, _ in matched}
    if len(stream_ids) != 1:
        return {"valid": False, "reason": "edge_stream_restarted"}
    adc = [int(entry["adc_sample_index"]) + int(entry["stf_offset"])
           for _, entry, _ in matched]
    first = min(adc)
    slots = [round((index - first) / period) for index in adc]
    residuals = [abs(index - first - slot * period) for index, slot in zip(adc, slots)]
    max_residual_ms = max(residuals) / sample_rate * 1000
    if max_residual_ms > max_phase_error_ms:
        return {"valid": False, "reason": "tx_rx_sample_clocks_not_phase_locked",
                "max_phase_error_ms": max_residual_ms}
    unique_slots = set(slots)
    if len(unique_slots) != len(accepted):
        return {"valid": False, "reason": "multiple_decodes_of_one_tx_slot"}
    opportunities = max(slots) - min(slots) + 1
    candidate_slots = set()
    for entry in ledger:
        if entry["stream_id"] not in stream_ids:
            continue
        index = int(entry["adc_sample_index"]) + int(entry["stf_offset"])
        slot = round((index - first) / period)
        if not 0 <= slot < opportunities:
            continue
        if abs(index - first - slot * period) / sample_rate * 1000 <= max_phase_error_ms:
            candidate_slots.add(slot)
    if not unique_slots.issubset(candidate_slots):
        return {"valid": False, "reason": "decoded_slot_missing_from_edge_ledger"}
    return {
        "valid": True,
        "source": ("rf_tx_cyclic_adc_clock_in_band_identity" if direct
                   else "rf_tx_cyclic_adc_clock_edge_only"),
        "opportunities": opportunities,
        "paired_packets": len(accepted),
        "paired_sample_gaps": opportunities - len(accepted),
        "edge_candidate_slots": len(candidate_slots),
        "slots_without_edge_candidate": opportunities - len(candidate_slots),
        "edge_candidate_slots_outside_selected_pair_set": (
            len(candidate_slots) - len(accepted)
        ),
        "max_phase_error_ms": max_residual_ms,
        "max_join_error_ms": max(error for _, _, error in matched),
        "first_adc_sample": first,
        "last_adc_sample": max(adc),
        "tx_loop_period_samples": period,
        "window": "first_to_last_paired_packet_inclusive",
    }
