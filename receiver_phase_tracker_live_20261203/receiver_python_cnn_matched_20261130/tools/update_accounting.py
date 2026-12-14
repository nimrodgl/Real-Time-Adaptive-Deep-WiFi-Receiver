# SPDX-License-Identifier: MIT
"""Strict per-packet update accounting, with receipt-bound historical proof."""
import hashlib,json


def receipt_hash(receipt):
    return hashlib.sha256(json.dumps(receipt,sort_keys=True).encode()).hexdigest()


def audit_updates(receipt,pid,lane,replays):
    observed=int(receipt['packet_updates']);symbols=int(receipt['data_symbols'])
    skipped=int(receipt.get('rejection_reasons',{}).get('input_outlier',0))
    expected=symbols-skipped
    if observed==expected:return observed,None
    proof=replays.get(str(pid),{}).get(lane)
    if (receipt.get('update_counter_version') is None and receipt.get('state_resets',0)>0
            and proof and proof.get('verified') is True
            and proof.get('original_receipt_sha256')==receipt_hash(receipt)
            and proof.get('packet_updates')==expected
            and proof.get('post_reset_updates')==observed
            and proof.get('state_resets')==receipt.get('state_resets')
            and proof.get('CRC_and_path_metric_match') is True):
        return expected,proof
    raise RuntimeError(f'Unverified update count at packet {pid} lane {lane}: '
        f'observed={observed}, expected={expected}, resets={receipt.get("state_resets",0)}. '
        'An old reset-counter discrepancy requires saved-IQ replay proof; it is not waived.')
