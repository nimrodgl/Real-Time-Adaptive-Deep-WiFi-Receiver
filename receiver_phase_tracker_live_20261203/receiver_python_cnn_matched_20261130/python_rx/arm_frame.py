"""Strict ARM DSP v2 records: authoritative L-SIG + shifted CFO-corrected FFTs."""
from dataclasses import dataclass
import struct
import numpy as np

INFO=struct.Struct('!IHH7I3f8I')
assert INFO.size==80
DBPS=(24,36,48,72,96,144,192,216)


@dataclass(frozen=True)
class ArmFrame:
    symbols: np.ndarray | None
    raw_iq: np.ndarray | None
    info: dict


def decode_arm_frame(payload):
    if len(payload)<INFO.size:raise ValueError('Short ARM DSP info')
    values=INFO.unpack_from(payload)
    magic,version,size=values[:3]
    if (magic,version,size)!=(0x41465832,2,80):raise ValueError('ARM DSP schema mismatch')
    fields=('encoding','frame_bytes','symbol_count','nfft','flags','profile','seed','sigma_counts','cfo_radians_per_sample',
        'speed_kmh','channel_revision','reference_iq_samples','ltf_start','sample_rate_hz','lsig_us','fft_us','channel_quantum','channel_node')
    info=dict(zip(fields,values[3:]))
    enc,length,n=info['encoding'],info['frame_bytes'],info['symbol_count']
    if not 0<=enc<8 or not 0<length<=4095:raise ValueError('Invalid ARM L-SIG identity')
    expected=3+(16+8*length+6+DBPS[enc]-1)//DBPS[enc]
    if info['nfft']!=64 or info['sample_rate_hz']!=20000000 or info['profile']>3 or info['channel_revision']!=2:raise ValueError('Unsupported ARM channel/FFT configuration')
    if info['channel_quantum']!=4096 or info['channel_node']!=200000:raise ValueError('Unsupported ARM channel timing')
    if expected>256 or info['ltf_start']+224+(expected-3)*80>16384:raise ValueError('ARM packet exceeds supported IQ window')
    flags=info['flags'];refs=info['reference_iq_samples']
    if not flags&4 or flags&~31:raise ValueError('ARM frame lacks validated L-SIG')
    if flags&1:
        if flags&25!=25 or n!=expected or n>128:raise ValueError('Incorrect ARM FFT layout')
    elif n or not refs:raise ValueError('Empty ARM record')
    if bool(flags&2)!=bool(refs) or refs>16384:raise ValueError('Invalid ARM reference IQ layout')
    if not all(np.isfinite(info[k]) for k in ('sigma_counts','cfo_radians_per_sample','speed_kmh')):raise ValueError('Nonfinite ARM metadata')
    if info['sigma_counts']<0 or info['speed_kmh']<0:raise ValueError('Invalid ARM noise/speed')
    fft_bytes=n*64*8
    if len(payload)!=80+fft_bytes+refs*4:raise ValueError('ARM DSP payload length mismatch')
    symbols=None
    if n:
        symbols=np.frombuffer(payload,dtype='<c8',count=n*64,offset=80).reshape(n,64)
        if not np.isfinite(symbols).all():raise ValueError('Nonfinite ARM FFT values')
        symbols.flags.writeable=False
    raw=None
    if refs:
        iq=np.frombuffer(payload,dtype='<i2',count=refs*2,offset=80+fft_bytes).reshape(refs,2)
        raw=(iq[:,0].astype(np.float32)+1j*iq[:,1].astype(np.float32))/2048
        raw.flags.writeable=False
    info.update(detector_stride_samples=8,detector_window_samples=48)
    return ArmFrame(symbols,raw,info)
