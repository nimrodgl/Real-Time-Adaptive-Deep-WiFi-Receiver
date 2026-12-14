# SPDX-License-Identifier: MIT
"""Application adapter for the independent Python legacy-OFDM header decoder."""
import math
import numpy as np
from python_rx.phy import (LTF as LONG,RATES,ACTIVE,DATA,interleave_indices,
                           decode_signal,parse_signal,viterbi,channel_estimate)
INTERLEAVER=interleave_indices(1)
_RATE_TO_ENCODING={value[2]:(key,value[1]) for key,value in RATES.items()}
ENCODING_TO_NBPSC={k:v[0] for k,v in RATES.items()}
ENCODING_TO_NDBPS={k:v[1] for k,v in RATES.items()}
def _encode_bit(state,bit):
 reg=int(state)|(int(bit)<<6)
 return reg>>1,(reg&0o133).bit_count()&1,(reg&0o171).bit_count()&1
def _viterbi_decode(coded_bits,n_data_bits):return viterbi(coded_bits,soft=True,terminated=True)[0][:n_data_bits]
def _parse_signal(bits):return parse_signal(bits)
def resolve_signal_identity(encoding,frame_bytes):
 if encoding not in RATES or not 0<int(frame_bytes)<=4095:raise ValueError('Invalid SIGNAL identity')
 return int(encoding),int(frame_bytes),math.ceil((16+8*int(frame_bytes)+6)/RATES[encoding][1])
def decode_l_sig(ltf_0,ltf_1,sig_symbol):return decode_signal(np.asarray([ltf_0,ltf_1,sig_symbol]))
def decode_equalized_l_sig_52(equalized_52):
 a=np.asarray(equalized_52);a=a[0]+1j*a[1] if a.shape==(2,52) else a
 if a.shape!=(52,):return None
 carrier=np.flatnonzero(np.isin(ACTIVE,DATA));bits=a[carrier].real
 return parse_signal(viterbi(bits[INTERLEAVER],soft=True,terminated=True)[0])
