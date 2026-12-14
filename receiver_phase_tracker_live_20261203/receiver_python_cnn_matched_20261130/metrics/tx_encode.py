# SPDX-License-Identifier: MIT
"""Independent standard-equation encoder for receiver truth and validation.

These coding operations supply both transmitter construction and receiver truth.
Protocol formulas are implemented with NumPy; no upstream source is used.
"""
import math,struct,binascii
import numpy as np
from python_rx.phy import RATES,encode,scramble_sequence,interleave_indices
BPSK_1_2,BPSK_3_4,QPSK_1_2,QPSK_3_4,QAM16_1_2,QAM16_3_4,QAM64_2_3,QAM64_3_4=range(8)
class OfdmParam:
 def __init__(self,encoding):
  self.encoding=int(encoding);self.n_bpsc,self.n_dbps,_=RATES[self.encoding];self.n_cbps=48*self.n_bpsc
class FrameParam:
 def __init__(self,ofdm,psdu_length):
  self.psdu_size=int(psdu_length);self.n_sym=math.ceil((16+8*self.psdu_size+6)/ofdm.n_dbps)
  self.n_data_bits=self.n_sym*ofdm.n_dbps;self.n_pad=self.n_data_bits-16-8*self.psdu_size-6
  self.n_encoded_bits=self.n_sym*ofdm.n_cbps

def generate_bits(psdu,frame):
 if len(psdu)!=frame.psdu_size:raise ValueError('PSDU length mismatch')
 out=np.zeros(frame.n_data_bits,np.uint8);out[16:16+8*len(psdu)]=np.unpackbits(np.frombuffer(psdu,np.uint8),bitorder='little');return out.tolist()
def scramble(data_bits,frame,initial_state=1):
 return (np.asarray(data_bits,np.uint8)^scramble_sequence(initial_state,frame.n_data_bits)).tolist()
def reset_tail_bits(scrambled,frame):
 out=np.asarray(scrambled,np.uint8).copy();start=16+8*frame.psdu_size;out[start:start+6]=0;return out.tolist()
def puncturing(encoded,frame,ofdm):
 pattern=[1,1] if ofdm.encoding in (0,2,4) else [1,1,1,0] if ofdm.encoding==6 else [1,1,1,0,0,1]
 a=np.asarray(encoded,np.uint8);return a[np.resize(pattern,len(a)).astype(bool)].tolist()
def interleave(punctured,frame,ofdm):
 a=np.asarray(punctured,np.uint8).reshape(-1,ofdm.n_cbps);out=np.empty_like(a);out[:,interleave_indices(ofdm.n_bpsc)]=a;return out.ravel().tolist()
def split_symbols(interleaved,frame,ofdm):
 bits=np.asarray(interleaved,np.uint8).reshape(-1,ofdm.n_bpsc);return (bits@(1<<np.arange(ofdm.n_bpsc))).tolist()
def build_mac_frame(payload,seq_nr=0):
 header=struct.pack('<HH',8,0)+bytes.fromhex('424242424242232323232323ffffffffffff')+struct.pack('<H',(int(seq_nr)&4095)<<4)
 data=header+bytes(payload);return data+struct.pack('<I',binascii.crc32(data)&0xffffffff)
def compute_coded_bit_truth(payload,encoding,scrambler_seed=1):
 ofdm=OfdmParam(encoding);psdu=build_mac_frame(payload);frame=FrameParam(ofdm,len(psdu))
 bits=reset_tail_bits(scramble(generate_bits(psdu,frame),frame,scrambler_seed),frame)
 return split_symbols(interleave(puncturing(encode(bits),frame,ofdm),frame,ofdm),frame,ofdm),frame.n_sym
