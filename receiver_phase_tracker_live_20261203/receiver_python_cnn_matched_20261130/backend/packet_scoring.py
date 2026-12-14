"""Explicit, versioned packet scoring for controlled receiver comparisons."""

import os

BRANCH_POLICY = "branch_erasure"
JOINT_POLICY = "any_lsig_all_paths_50pct"
POLICIES = (BRANCH_POLICY, JOINT_POLICY)


def scoring_policy():
    policy = os.environ.get("WIFI_LSIG_PACKET_POLICY", BRANCH_POLICY)
    if policy not in POLICIES:
        raise ValueError(f"Unsupported L-SIG packet policy: {policy}")
    return policy


def any_lsig_failure(methods):
    return any(result.get("l_sig_valid") is False for result in methods.values())


def score_paired_packet(classical, adaptive, policy):
    """Return scored copies; preserve raw decodes and header validity flags.

    One failed header replaces each lane's packet error contribution, rather
    than adding another observation. For N bits the penalty is N/2 errors.
    WiFi payload and coded DATA bit counts are even.
    """
    c, a = dict(classical), dict(adaptive)
    failed = (c.get("l_sig_valid") is False or
              a.get("bong_l_sig_valid") is False or
              a.get("sgd_l_sig_valid") is False)
    if policy != JOINT_POLICY or not failed:
        return c, a, False
    for result, prefix in ((c, ""), (a, ""), (a, "original_cnn_")):
        result[prefix + "ber"] = 0.5
        result[prefix + "block_error"] = 1
        result[prefix + "decode_success"] = False
        result[prefix + "decoded_payload_text"] = ""
        for errors, total in (("n_errors", "n_total"),
                              ("post_viterbi_bit_errors", "post_viterbi_total_bits")):
            bits = result.get(prefix + total)
            if bits is not None:
                if int(bits) % 2:
                    raise ValueError("50% erasure scoring requires an even bit count")
                result[prefix + errors] = int(bits) // 2
        frames = prefix + "frame_bers"
        if frames in result:
            result[frames] = [0.5] * len(result[frames])
    return c, a, True
