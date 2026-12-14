# SPDX-License-Identifier: MIT
"""Decoder-only evidence from the residual model; never updates its weights."""
import numpy as np
from ai.common.data_io import seq_mask


def linearized_gain(frontend,raw,features,theta,base,clip_fraction):
    """Diagonal mean complex Jacobian, with the observed clipping multiplier.

    This is an approximation: off-diagonal intercarrier terms are handled
    through residual uncertainty, not claimed to be an exact likelihood.
    """
    time=np.fft.ifft(np.fft.ifftshift(raw))/frontend.reference_rms
    power=abs(time)**2
    delay=np.exp(-2j*np.pi*np.arange(-32,32)[:,None]*np.arange(3)[None,:]/64)
    derivative=np.column_stack((.5*float(np.mean(power))*delay,
                               np.full(64,float(np.mean(power**2))/8)))
    correction=features@theta
    limit=clip_fraction*np.maximum(abs(base),1/np.sqrt(10))
    multiplier=np.minimum(1,limit/np.maximum(abs(correction),1e-12))
    linear=1+multiplier*((derivative-frontend.imprint)@theta)
    return linear[seq_mask]


def prediction_variance(features,root):
    return (np.sum(abs(features[seq_mask]@root)**2,axis=1)
            if root is not None else np.zeros(52))


def holdout_channel_variance(raw_ltf,raw_noise,projection_taps):
    from python_rx.phy import LTF
    from ai.online.lean_ltf_observer import PacketLtfObservation,project_bpsk_short_delay
    h=np.asarray(raw_ltf)[:,seq_mask]*LTF[seq_mask]
    if projection_taps:
        predicted=[project_bpsk_short_delay(PacketLtfObservation(v,v),projection_taps) for v in h]
        rank=projection_taps
    else:
        predicted=h;rank=52
    error=.5*(abs(h[1]-predicted[0])**2+abs(h[0]-predicted[1])**2)
    smoothed=np.empty(52)
    for start in [0,26]:
        smoothed[start:start+26]=np.convolve(np.pad(error[start:start+26],(2,2),mode='edge'),np.ones(5)/5,mode='valid')
    # Separate expected white prediction noise from excess frequency-local
    # mismatch. The first term is the averaged channel-estimate noise.
    excess=np.maximum(smoothed-raw_noise*(1+rank/52),0)
    return raw_noise*rank/(2*52)+excess


def calibrate(prior_output,prior_gain,variance,expected):
    """Known-pilot complex gain fit with a unit-gain prior and finite bounds."""
    from ai.common.data_io import pilot_idx_52
    idx=pilot_idx_52
    design=prior_gain[idx]*expected
    weights=1/np.maximum(variance[idx],1e-10)
    precision=float(np.sum(weights*abs(design)**2))+25.
    coefficient=(np.vdot(design,weights*prior_output[idx])+25.)/precision
    amplitude=np.clip(abs(coefficient),.5,2.)
    phase=np.clip(np.angle(coefficient),-np.pi/6,np.pi/6)
    bounded=amplitude*np.exp(1j*phase)
    residual=prior_output[idx]-bounded*design
    # Four complex pilot observations minus one fitted complex gain.
    residual_variance=float(np.mean(abs(residual)**2))*4/3
    return bounded,1/precision,residual_variance
