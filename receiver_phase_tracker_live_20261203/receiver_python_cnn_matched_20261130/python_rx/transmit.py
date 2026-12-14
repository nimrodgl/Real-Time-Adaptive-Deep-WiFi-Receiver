# SPDX-License-Identifier: MIT
"""Independent IEEE 802.11 legacy OFDM waveform construction in NumPy.

Activated only after RX V&V. The receiver truth encoder supplies the standard
scrambler/code/interleaver operations, not a generated hierarchy or mapper.
"""
import numpy as np
from python_rx.phy import LTF_TIME, DATA, PILOTS, POLARITY, RATES, encode, interleave_indices
from metrics.tx_encode import compute_coded_bit_truth

SCALE=64*.6/np.sqrt(52)

def constellation(packed,n_bpsc):
    p=np.asarray(packed,np.uint8)
    bits=(p[:,None]>>np.arange(n_bpsc)) & 1
    if n_bpsc==1:
        return 2*bits[:,0].astype(float)-1
    if n_bpsc==2:
        return ((2*bits[:,0].astype(float)-1)+1j*(2*bits[:,1].astype(float)-1))/np.sqrt(2)
    if n_bpsc==4:
        i=(2*bits[:,0].astype(float)-1)*(3-2*bits[:,1].astype(float))
        q=(2*bits[:,2].astype(float)-1)*(3-2*bits[:,3].astype(float))
        return (i+1j*q)/np.sqrt(10)
    if n_bpsc==6:
        def axis(offset):
            sign=2*bits[:,offset].astype(float)-1
            inner=bits[:,offset+1].astype(bool)
            middle=bits[:,offset+2].astype(bool)
            return sign*np.where(inner,np.where(middle,3,1),np.where(middle,5,7))
        return (axis(0)+1j*axis(3))/np.sqrt(42)
    raise ValueError('Unsupported constellation')

def signal_symbol(encoding,length):
    bits=np.zeros(24,np.uint8)
    bits[:4]=(RATES[encoding][2]>>np.arange(4)) & 1
    bits[5:17]=(int(length)>>np.arange(12)) & 1
    bits[17]=int(bits[:17].sum()) & 1
    transmitted=np.empty(48,np.uint8)
    transmitted[interleave_indices(1)]=encode(bits)
    frequency=np.zeros(64,complex)
    frequency[DATA]=2*transmitted.astype(float)-1
    frequency[PILOTS]=[1,1,1,-1]
    return frequency

def waveform(payload,encoding):
    payload=payload.encode('utf8') if isinstance(payload,str) else bytes(payload)
    packed,n_sym=compute_coded_bit_truth(payload,encoding)
    frequency=np.zeros((n_sym+1,64),complex)
    frequency[0]=signal_symbol(encoding,len(payload)+28)
    frequency[1:,DATA]=constellation(packed,RATES[encoding][0]).reshape(n_sym,48)
    frequency[1:,PILOTS]=POLARITY[(np.arange(n_sym)+1)%127,None]*np.array([1,1,1,-1])
    time=np.fft.ifft(np.fft.ifftshift(frequency,axes=1),axis=1)*SCALE
    symbols=np.concatenate((time[:,-16:],time),axis=1).ravel()
    short_frequency=np.zeros(64,complex)
    short_frequency[np.array([-24,-20,-16,-12,-8,-4,4,8,12,16,20,24])+32]=(
        np.array([1,-1,1,-1,-1,1,-1,-1,1,1,1,1])*(1+1j)*np.sqrt(13/6))
    short=np.fft.ifft(np.fft.ifftshift(short_frequency))*SCALE
    stf=np.tile(short[:16],10)
    long=LTF_TIME*SCALE
    ltf=np.r_[long[-32:],long,long]
    packet=np.r_[stf,ltf,symbols]
    # One-sample overlap window at field/symbol boundaries. The cyclic
    # continuation of the preceding symbol supplies the other half sample.
    starts=np.r_[0,160,320+80*np.arange(n_sym+1)]
    continuation=np.r_[0,short[0],long[0],time[:-1,0]]
    packet[starts]=.5*(packet[starts]+continuation)
    return packet.astype(np.complex64)
