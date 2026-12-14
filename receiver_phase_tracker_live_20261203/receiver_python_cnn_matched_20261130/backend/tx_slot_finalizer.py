"""Finalize complete-run TX-slot and three-branch FEC accounting."""

import bisect
import json
from collections import Counter
from pathlib import Path
from backend.packet_scoring import BRANCH_POLICY, JOINT_POLICY, any_lsig_failure


METHODS = ("LS", "BONG", "one_step_SGD")


def _jsonl(path):
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _point(run, point, gate, edge, fec, period, sample_rate,
           max_join_ms=80.0, max_phase_ms=3.0):
    selected = point["matched_block_samples"]
    if len(selected) < 2 or any(s.get("rx_start_seq") is None for s in selected):
        return {"valid": False, "reason": "selected_packets_lack_rx_start_seq"}
    gate_by_seq = {int(row["rx_start_seq"]): row for row in gate}
    edge_by_ord = {int(row["candidate_ordinal"]): row for row in edge}
    edge_times = [float(row["emitted_wall_s"]) for row in edge]
    tolerance = max_join_ms / 1000
    direct_count = sum(s.get("edge_candidate_ordinal") is not None
                       for s in selected)
    if 0 < direct_count < len(selected):
        return {"valid": False, "reason": "partial_direct_source_identity"}
    direct = direct_count == len(selected)
    if direct:
        offset = None
        selected_edge = []
        for sample in selected:
            seq = int(sample["rx_start_seq"])
            gate_row = gate_by_seq.get(seq)
            ordinal = int(sample["edge_candidate_ordinal"])
            edge_row = edge_by_ord.get(ordinal)
            if (gate_row is None or edge_row is None or
                    not (gate_row.get('identity_status')=='in_band_stf_marker' or
                         (gate_row.get('identity_status')=='ARM_L_SIG_gate_passed_before_host_channel'
                          and gate_row.get('identity_method')=='IQ_gate_v2'
                          and all(gate_row.get(field)==sample.get(field) for field in
                              ('edge_stream_id','edge_adc_sample_index','edge_packet_seq','edge_stf_offset')))) or
                    int(gate_row.get("edge_candidate_ordinal", -1)) != ordinal or
                    int(sample.get("edge_stream_id", -1)) !=
                    int(edge_row["stream_id"]) or
                    int(sample.get("edge_adc_sample_index", -1)) !=
                    int(edge_row["adc_sample_index"])):
                return {"valid": False, "reason": "direct_source_identity_mismatch"}
            selected_edge.append(edge_row)
    else:
        votes = Counter()
        for sample in selected:
            seq = int(sample["rx_start_seq"])
            gate_row = gate_by_seq.get(seq)
            if gate_row is None:
                return {"valid": False, "reason": "rx_start_ledger_missing_sequence"}
            stamp = float(gate_row["stf_timestamp_s"])
            lo = bisect.bisect_left(edge_times, stamp - tolerance)
            hi = bisect.bisect_right(edge_times, stamp + tolerance)
            votes.update(int(row["candidate_ordinal"]) - seq
                         for row in edge[lo:hi])
        if not votes:
            return {"valid": False, "reason": "edge_start_join_unavailable"}
        best = max(votes.values())
        offsets = [offset for offset, count in votes.items() if count == best]
        if len(offsets) != 1 or best != len(selected):
            return {"valid": False, "reason": "edge_start_ordinal_ambiguous",
                    "best_votes": best, "selected": len(selected)}
        offset = offsets[0]

    def edge_for_seq(seq):
        gate_row = gate_by_seq.get(seq)
        edge_row = edge_by_ord.get(seq + offset)
        if gate_row is None or edge_row is None:
            return None
        if abs(float(gate_row["stf_timestamp_s"])
               - float(edge_row["emitted_wall_s"])) > tolerance:
            return None
        return edge_row

    if not direct:
        selected_edge = [edge_for_seq(int(s["rx_start_seq"]))
                         for s in selected]
    if any(row is None for row in selected_edge):
        return {"valid": False, "reason": "selected_edge_join_failed"}
    stream_ids = {row["stream_id"] for row in selected_edge}
    if len(stream_ids) != 1:
        return {"valid": False, "reason": "edge_stream_restart_in_point"}
    stream_id = next(iter(stream_ids))

    def adc_index(row):
        return int(row["adc_sample_index"]) + int(row["stf_offset"])

    first = min(adc_index(row) for row in selected_edge)
    selected_slots = [round((adc_index(row) - first) / period)
                      for row in selected_edge]
    n_slots = max(selected_slots) + 1
    if len(set(selected_slots)) != len(selected_slots):
        return {"valid": False, "reason": "selected_packets_share_rf_slot"}
    candidate_slots = set()
    for row in edge:
        if row["stream_id"] != stream_id:
            continue
        adc = adc_index(row)
        slot = round((adc - first) / period)
        if 0 <= slot < n_slots and abs(adc - first - slot * period) / sample_rate * 1000 <= max_phase_ms:
            candidate_slots.add(slot)
    if not set(selected_slots).issubset(candidate_slots):
        return {"valid": False, "reason": "selected_rf_slot_lacks_edge_candidate"}

    fec_by_slot = {}
    unidentified_fec_records = 0
    selected_seq_min = min(int(s["rx_start_seq"]) for s in selected)
    selected_seq_max = max(int(s["rx_start_seq"]) for s in selected)
    for record in fec:
        seq_value = record.get("rx_start_seq")
        if seq_value is None:
            continue
        seq = int(seq_value)
        if direct and record.get("edge_candidate_ordinal") is None:
            if selected_seq_min <= seq <= selected_seq_max:
                # A false or unmarked short-sync detection has no provable RF
                # slot. Do not credit its FEC result to any branch. The ADC
                # clock still includes every physical slot in the denominator.
                unidentified_fec_records += 1
            continue
        row = (edge_by_ord.get(int(record["edge_candidate_ordinal"]))
               if direct and record.get("edge_candidate_ordinal") is not None
               else edge_for_seq(seq))
        if row is None or row["stream_id"] != stream_id:
            continue
        adc = adc_index(row)
        slot = round((adc - first) / period)
        if not 0 <= slot < n_slots:
            continue
        if abs(adc - first - slot * period) / sample_rate * 1000 > max_phase_ms:
            return {"valid": False, "reason": "fec_adc_phase_mismatch"}
        if slot in fec_by_slot:
            return {"valid": False, "reason": "multiple_fec_records_for_rf_slot",
                    "slot": slot}
        fec_by_slot[slot] = record
    if not set(selected_slots).issubset(fec_by_slot):
        return {"valid": False, "reason": "selected_packet_missing_from_fec_ledger"}
    successes = {}
    l_sig_failures = {}
    missing_branch_results = {}
    policies = {record.get("lsig_packet_policy", BRANCH_POLICY)
                for record in fec_by_slot.values()}
    if len(policies) != 1 or not policies.issubset({BRANCH_POLICY, JOINT_POLICY}):
        return {"valid": False, "reason": "mixed_or_unknown_lsig_packet_policy"}
    policy = next(iter(policies))
    joint_failures = sum(any_lsig_failure(record.get("methods", {}))
                         for record in fec_by_slot.values()) if policy == JOINT_POLICY else 0
    for method in METHODS:
        l_sig_failures[method] = sum(
            record.get("methods", {}).get(method, {}).get("l_sig_valid") is False
            for record in fec_by_slot.values()
        )
        missing_branch_results[method] = sum(
            method not in record.get("methods", {})
            for record in fec_by_slot.values()
        )
        successes[method] = sum(
            bool(record.get("methods", {}).get(method, {}).get("decode_success"))
            and record.get("methods", {}).get(method, {}).get("l_sig_valid") is not False
            and not (policy == JOINT_POLICY and
                     any_lsig_failure(record.get("methods", {})))
            for record in fec_by_slot.values()
        )
    return {
        "valid": True,
        "lsig_packet_policy": policy,
        "joint_lsig_erasure_packets": joint_failures,
        "source": (
            "rf_tx_cyclic_adc_clock_plus_in_band_stf_source_identity_fec"
            if direct else "rf_tx_cyclic_adc_clock_plus_rx_sequence_fec"
        ),
        "measured_snr_db": point.get("measured_snr_db"),
        "tx_slots": n_slots,
        "edge_candidate_slots": len(candidate_slots),
        "slots_without_edge_candidate": n_slots - len(candidate_slots),
        "fec_packet_slots": len(fec_by_slot),
        "candidate_slots_without_fec": len(candidate_slots) - len(fec_by_slot),
        "unidentified_fec_records": unidentified_fec_records,
        "selected_scan_packets": len(selected),
        "other_fec_packets_in_window": len(fec_by_slot) - len(selected),
        "edge_ordinal_offset": offset,
        "window": "first_to_last_selected_paired_packet_inclusive",
        "methods": {
            method: {
                "fec_successes": successes[method],
                "l_sig_failures": l_sig_failures[method],
                "missing_branch_results": missing_branch_results[method],
                "packet_failures": n_slots - successes[method],
                "end_to_end_bler": (n_slots - successes[method]) / n_slots,
            }
            for method in METHODS
        },
    }


def finalize_run(run_folder):
    run = Path(run_folder)
    config = json.loads((run / "run_config.json").read_text(encoding="utf-8"))
    if not config.get("run_complete"):
        raise ValueError("Run is not complete; FEC records may still be in flight")
    diag_path = run / "txrx_diag.json"
    diag_text = diag_path.read_text(encoding="utf-8")
    if not diag_text.strip():
        raise ValueError(
            "txrx_diag.json is empty; packet-slot transport health cannot "
            "be certified, so this scan must be reacquired"
        )
    try:
        txrx = json.loads(diag_text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            "txrx_diag.json is invalid; packet-slot transport health cannot "
            "be certified, so this scan must be reacquired"
        ) from exc
    if txrx.get("tx_mode") != "cyclic" or len(txrx.get("tx_packet_lengths", [])) != 1:
        raise ValueError("Requires a one-packet cyclic TX waveform")
    period = int(txrx["tx_loop_period_samples"])
    rate = float(config["session_config"]["sample_rate_hz"])
    scan = json.loads((run / "synthetic_noise_evidence.json").read_text(encoding="utf-8"))
    gate = _jsonl(run / "rx_candidate_start_clock.jsonl")
    edge = _jsonl(run / "edge_candidate_clock.jsonl")
    fec = _jsonl(run / "fec_timing.jsonl")
    edge.sort(key=lambda row: float(row["emitted_wall_s"]))
    edge_diag = txrx.get("edge_udp", {})
    loss_counters = (
        "arm_refill_errors", "arm_overruns", "arm_udp_errors",
        "crc_errors", "fragment_offset_errors", "assembly_timeouts",
        "missing_fragments", "candidate_sequence_gaps", "queue_drops",
    )
    transport_health = {
        name: int(edge_diag.get(name, 0)) for name in loss_counters
    }
    nic_path = run / "network_adapter_diag.json"
    if nic_path.exists():
        nic = json.loads(nic_path.read_text(encoding="utf-8"))
        for name in ("received_discards_delta", "received_errors_delta"):
            transport_health[name] = nic.get(name)
    transport_health["no_transport_loss_observed"] = (
        bool(edge_diag) and all(
            value == 0 for value in transport_health.values()
        )
    )
    return {
        "schema_version": 1,
        "run_folder": str(run),
        "tx_loop_period_samples": period,
        "methods": list(METHODS),
        "transport_health": transport_health,
        "points": [
            _point(run, point, gate, edge, fec, period, rate)
            for point in scan["points"]
        ],
    }
