# SPDX-License-Identifier: MIT
"""The three compared methods share one complete 100-packet boundary."""
import math


def endpoint_metrics(point, reference_path=None):
    ids=[int(s['receiver_packet_id']) for s in point['matched_block_samples']]
    if len(ids)!=100 or len(set(ids))!=100:raise ValueError('Endpoint requires 100 distinct matched packets')
    values={name:float(point[key]) for name,key in
        [('LS','classical_bler'),('CNN_SGD','original_cnn_bler'),('CNN_BONG','ai_bler')]}
    if any(not math.isfinite(v) or not 0<=v<=1 for v in values.values()):raise ValueError('Invalid BLER')
    return values


def reached(metrics,target=.3):
    return (any(metrics[k]>target for k in ('LS','CNN_SGD','CNN_BONG'))
            and metrics['CNN_SGD']>=.1 and metrics['CNN_BONG']>=.1)
