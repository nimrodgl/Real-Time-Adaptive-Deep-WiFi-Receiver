# SPDX-License-Identifier: MIT
"""Application-facing payload decoder backed by the independent Python PHY."""
from dataclasses import dataclass
from functools import lru_cache
from python_rx.phy import decode_psdu,decode_psdu_soft,viterbi,scramble_sequence
@dataclass(frozen=True)
class LegacyDecodeResult:
 psdu:bytes
 payload:bytes
 crc_ok:bool
 scrambler_seed:int
 viterbi_path_metric:float
@lru_cache(maxsize=512)
def _decode_legacy_frame_cached(packed_hard_decisions,encoding,frame_bytes):
 psdu,ok,seed,metric=decode_psdu(list(packed_hard_decisions),encoding,frame_bytes)
 return LegacyDecodeResult(psdu,psdu[24:-4] if len(psdu)>=28 else b'',ok,seed,metric)
def decode_legacy_frame(hard_decisions,encoding,frame_bytes):
 raise RuntimeError('Hard DATA FEC is forbidden in this soft-comparison revision')
 return _decode_legacy_frame_cached(bytes(int(v) for v in hard_decisions),int(encoding),int(frame_bytes))

def decode_soft_frame(observations,encoding,frame_bytes):
 psdu,ok,seed,metric=decode_psdu_soft(observations,int(encoding),int(frame_bytes))
 return LegacyDecodeResult(psdu,psdu[24:-4] if len(psdu)>=28 else b'',ok,seed,metric)
def _viterbi_decode(coded,n_bits):
 import numpy as np
 a=np.array([0. if x is None else float(x) for x in coded]);bits,metric=viterbi(a,soft=True);return bits[:n_bits].tolist(),float(metric)
def printable_payload(payload):return ''.join(chr(x) if 32<=x<=126 else '.' for x in payload)
