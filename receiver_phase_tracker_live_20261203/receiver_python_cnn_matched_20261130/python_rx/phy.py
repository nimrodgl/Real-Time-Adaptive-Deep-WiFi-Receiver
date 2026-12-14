# SPDX-License-Identifier: MIT
"""Independent NumPy implementation of legacy OFDM receive operations.

The equations are the OFDM, convolutional-code, interleaver and scrambler
definitions of IEEE 802.11 legacy OFDM. Encoding integers are the application's
wire ABI.
"""
from dataclasses import dataclass
from functools import lru_cache
import binascii
import math
import numpy as np

ACTIVE = np.r_[np.arange(6, 32), np.arange(33, 59)]
PILOTS = np.array([11, 25, 39, 53])
DATA = np.setdiff1d(ACTIVE, PILOTS)
LTF = np.zeros(64, complex)
# The prescribed training signs are protocol data, not executable source.
LTF[ACTIVE] = np.array([
    1,1,-1,-1,1,1,-1,1,-1,1,1,1,1,1,1,-1,-1,1,1,-1,1,-1,1,1,1,1,
    1,-1,-1,1,1,-1,1,-1,1,-1,-1,-1,-1,-1,1,1,-1,-1,1,-1,1,-1,1,1,1,1])
LTF_TIME = np.fft.ifft(np.fft.ifftshift(LTF))
RATES = {0:(1,24,11),1:(1,36,15),2:(2,48,10),3:(2,72,14),
         4:(4,96,9),5:(4,144,13),6:(6,192,8),7:(6,216,12)}
RATE_ENCODING = {v[2]:k for k,v in RATES.items()}

def pilot_polarities():
    register = 127
    result = []
    for _ in range(127):
        bit = ((register >> 6) ^ (register >> 3)) & 1
        result.append(1 - 2*bit)
        register = ((register << 1) | bit) & 127
    return np.asarray(result, np.int8)

POLARITY = pilot_polarities()

@lru_cache(None)
def interleave_indices(n_bpsc):
    """Encoded index -> transmitted index, from the two standard permutations."""
    n = 48*n_bpsc
    k = np.arange(n)
    first = (n//16)*(k % 16) + k//16
    s = max(n_bpsc//2, 1)
    return s*(first//s) + (first+n-(16*first)//n) % s

def scramble_sequence(seed, count):
    if not 0 < seed < 128:
        raise ValueError('Scrambler seed must be between 1 and 127')
    # Periodic maximal-length sequence; compute one period only.
    state = seed
    period = np.empty(127, np.uint8)
    for i in range(127):
        feedback = ((state >> 6) ^ (state >> 3)) & 1
        period[i] = feedback
        state = ((state << 1) | feedback) & 127
    return np.resize(period, count)

def encode(bits):
    """Rate-1/2 mother code, register stores newest bit in its LSB."""
    bits = np.asarray(bits, np.uint8)
    registers = np.zeros(len(bits), np.uint8)
    for delay in range(7):
        if delay < len(bits):
            registers[delay:] |= bits[:len(bits)-delay] << delay
    parity = np.array([i.bit_count() & 1 for i in range(128)], np.uint8)
    return np.stack((parity[registers & 0o155], parity[registers & 0o117]),1).ravel()

_states = np.arange(64)
_parents = np.stack((_states//2, _states//2+32),1)
_registers = (_parents << 1) | (_states[:,None] & 1)
_parity = np.array([i.bit_count() & 1 for i in range(128)])
_outputs = np.stack((_parity[_registers & 0o155], _parity[_registers & 0o117]),2)

def viterbi(coded, *, soft=False, terminated=False):
    """64-state maximum-likelihood decoding; equal metrics select first parent.

    Positive soft observations favor bit 1. NaN hard observations are erasures.
    """
    values = np.asarray(coded, float).reshape(-1,2)
    if not len(values):
        raise ValueError('Empty convolutional-code observation')
    if soft:
        costs = -np.einsum('te,sbe->tsb', values, 2*_outputs-1)
    else:
        costs = np.sum((values[:,None,None,:] != _outputs[None,:,:,:]) &
                       np.isfinite(values[:,None,None,:]), axis=3)
    metrics = np.full(64, 1e12)
    metrics[0] = 0
    history = np.empty((len(values),64),np.uint8)
    for i, cost in enumerate(costs):
        candidate = metrics[_parents]+cost
        choice = candidate[:,1] < candidate[:,0]
        metrics = candidate[_states, choice.astype(np.intp)]
        history[i] = choice
    state = 0 if terminated else int(metrics.argmin())
    distance = float(metrics[state])
    decoded = np.empty(len(values),np.uint8)
    for i in range(len(values)-1,-1,-1):
        decoded[i] = state & 1
        state = (state//2) + 32*int(history[i,state])
    return decoded, distance

viterbi_reference = viterbi
from cnn_live.native import viterbi

def parse_signal(bits):
    bits = np.asarray(bits, np.uint8)
    if bits.shape != (24,) or bits[4] or bits[18:].any() or int(bits[:18].sum()) % 2:
        return None
    rate = int(bits[:4] @ (1 << np.arange(4)))
    encoding = RATE_ENCODING.get(rate)
    length = int(bits[5:17] @ (1 << np.arange(12)))
    if encoding is None or not 0 < length <= 4095:
        return None
    return encoding,length,math.ceil((16+8*length+6)/RATES[encoding][1])

def channel_estimate(raw):
    result = np.ones(64,complex)
    result[ACTIVE] = np.mean(raw[:2,ACTIVE],axis=0)*LTF[ACTIVE]
    return result

def equalize(raw):
    raw = np.asarray(raw,complex)
    h = channel_estimate(raw)
    out = np.zeros_like(raw)
    valid = ACTIVE[abs(h[ACTIVE]) > .01]
    out[:,valid] = raw[:,valid]/h[valid]
    if len(out)>2:
        expected = POLARITY[np.arange(len(out)-2)%127,None]*np.array([1,1,1,-1])
        phase = np.angle(np.sum(out[2:,PILOTS]*expected,axis=1))
        out[2:] *= np.exp(-1j*phase[:,None])
    return out

def decode_signal(raw):
    h = channel_estimate(raw)
    correlation = np.sum(raw[2,PILOTS]*h[PILOTS].conj()*np.array([1,1,1,-1]))
    if abs(correlation) < 1e-15:
        return None
    soft = (raw[2]*h.conj()*np.exp(-1j*np.angle(correlation))).real[DATA]
    decoded,_ = viterbi(soft[interleave_indices(1)],soft=True,terminated=True)
    return parse_signal(decoded)

def hard_slice(symbols, n_bpsc):
    z = np.asarray(symbols)
    i,q = z.real,z.imag
    if n_bpsc==1:
        return (i>0).astype(np.uint8)
    if n_bpsc==2:
        return ((i>0).astype(np.uint8) | ((q>0).astype(np.uint8)<<1))
    if n_bpsc==4:
        threshold = 2/np.sqrt(10)
        return ((i>0).astype(np.uint8) | ((abs(i)<threshold).astype(np.uint8)<<1) |
                ((q>0).astype(np.uint8)<<2) | ((abs(q)<threshold).astype(np.uint8)<<3))
    if n_bpsc==6:
        a,b = 4/np.sqrt(42),2/np.sqrt(42)
        return ((i>0).astype(np.uint8) | ((abs(i)<a).astype(np.uint8)<<1) |
                ((abs(abs(i)-a)<b).astype(np.uint8)<<2) | ((q>0).astype(np.uint8)<<3) |
                ((abs(q)<a).astype(np.uint8)<<4) | ((abs(abs(q)-a)<b).astype(np.uint8)<<5))
    raise ValueError('Unsupported modulation')

def data_decoder_mode():
    import os
    mode = os.environ.get('WIFI_DATA_DECODER', 'soft')
    if mode != 'soft':
        raise ValueError('This comparison revision requires soft Viterbi DATA decoding')
    return mode


def soft_demap(symbols, n_bpsc, *, gain=1., variance=1.):
    """Max-log bit metrics in transmitted LSB-first order; positive favors 1.

    Equal noise variance is assumed. No DATA labels or fitted constellation
    parameters enter this demapper. Punctures are neutral zero metrics.
    """
    z = np.asarray(symbols, complex)
    if not np.all(np.isfinite(z)):
        raise ValueError('Nonfinite DATA constellation')
    gain=np.broadcast_to(np.asarray(gain,complex),z.shape)
    variance=np.broadcast_to(np.asarray(variance,float),z.shape)
    if not np.all(np.isfinite(gain)) or not np.all(np.isfinite(variance)) or np.any(variance<=0):
        raise ValueError('Invalid DATA gain or noise variance')
    magnitude=abs(gain)
    z=z*np.exp(-1j*np.angle(gain))
    if n_bpsc == 1:
        return (4*z.real*magnitude/variance)[..., None]
    if n_bpsc not in (2, 4, 6):
        raise ValueError('Unsupported modulation')
    axis_bits = n_bpsc//2
    levels, labels = {
        1: (np.array([-1., 1.])/np.sqrt(2), [0, 1]),
        2: (np.array([-3., -1., 1., 3.])/np.sqrt(10), [0, 2, 3, 1]),
        3: (np.arange(-7., 8., 2)/np.sqrt(42), [0, 4, 6, 2, 3, 7, 5, 1]),
    }[axis_bits]
    labels = np.asarray(labels)
    metrics = []
    for axis in (z.real, z.imag):
        distance = (axis[..., None]-magnitude[...,None]*levels)**2
        for bit in range(axis_bits):
            one = (labels >> bit) & 1 == 1
            metrics.append((distance[..., ~one].min(axis=-1)-distance[..., one].min(axis=-1))/variance)
    return np.stack(metrics, axis=-1)


def decode_psdu(packed, encoding, length):
    n_bpsc,n_dbps,_ = RATES[encoding]
    n_sym = math.ceil((16+8*length+6)/n_dbps)
    packed = np.asarray(packed,np.uint8)
    if packed.size != 48*n_sym:
        raise ValueError('Incomplete DATA symbols')
    interleaved = ((packed[:,None] >> np.arange(n_bpsc)) & 1).reshape(n_sym,48*n_bpsc)
    return _decode_psdu_observations(interleaved, encoding, length, soft=False)


def decode_psdu_soft(observations, encoding, length):
    n_bpsc, n_dbps, _ = RATES[encoding]
    n_sym = math.ceil((16+8*length+6)/n_dbps)
    observations = np.asarray(observations, float)
    if observations.size != n_sym*48*n_bpsc or not np.all(np.isfinite(observations)):
        raise ValueError('Incomplete or nonfinite soft DATA observations')
    return _decode_psdu_observations(observations.reshape(n_sym,48*n_bpsc), encoding, length, soft=True)


def _decode_psdu_observations(interleaved, encoding, length, *, soft):
    n_bpsc, n_dbps, _ = RATES[encoding]
    n_sym = len(interleaved)
    punctured = interleaved[:,interleave_indices(n_bpsc)].ravel()
    nbits = n_sym*n_dbps
    pattern = [1,1] if encoding in (0,2,4) else [1,1,1,0] if encoding==6 else [1,1,1,0,0,1]
    mask = np.resize(pattern,2*nbits).astype(bool)
    coded = np.full(2*nbits,0. if soft else np.nan)
    coded[mask] = punctured
    scrambled,metric = viterbi(coded, soft=soft)
    seed = next((k for k in range(1,128) if np.array_equal(scramble_sequence(k,7),scrambled[:7])),None)
    if seed is None:
        raise ValueError('Invalid SERVICE scrambler seed')
    bits = scrambled ^ scramble_sequence(seed,nbits)
    psdu = np.packbits(bits[16:16+8*length].reshape(-1,8),axis=1,bitorder='little').tobytes()
    crc_ok = len(psdu)>=4 and binascii.crc32(psdu[:-4]) & 0xffffffff == int.from_bytes(psdu[-4:],'little')
    return psdu,crc_ok,seed,float(metric) if soft else int(metric)

@dataclass
class ReceivedPacket:
    symbols: np.ndarray
    encoding: int
    length: int
    ltf_start: int
    cfo_radians_per_sample: float
    sync_score: float
    stf_diagnostics: dict | None = None
    iq_windows: np.ndarray | None = None

