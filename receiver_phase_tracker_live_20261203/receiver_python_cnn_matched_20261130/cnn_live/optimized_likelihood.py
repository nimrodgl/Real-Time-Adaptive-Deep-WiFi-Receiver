# SPDX-License-Identifier: MIT
"""Side-test exact likelihood caching/batched FFTs for the zero-covariance policy."""
import types
import numpy as np
from cnn_live import pipeline
from cnn_live import likelihood as reference
from ai.common.data_io import seq_mask,pilot_idx_64,pilot_idx_52
from ai.common.neural_likelihood import calibrate

_ORIGINAL=pipeline.cached_gain


def response(receiver,raw,b,theta,P,phase,noise,*,prior):
    net=receiver._reliability_net;front=receiver.frontend
    f,_,imprint,pre=pipeline.cached_values(receiver,raw,b,True,derivative=False)
    cache=receiver._optimized_likelihood_cache
    key=int(receiver._current_iq.ctypes.data)
    if cache.get('symbol')!=key:
        cache.clear();cache['symbol']=key
        u=receiver._current_iq/front.reference_rms;p=abs(u)**2
        cache.update(u=u,p=p,amp=abs(pre),mean_p=float(np.mean(.5*p)),mean_p5=np.mean(p*p/8))
    u=cache['u'];p=cache['p'];amp=cache['amp']
    transfer=reference.DELAY@theta[:3]
    taps=(theta[4:,None]*net.w2 if len(theta)==4+net.w1.shape[0] else theta[4:].reshape(4,3))/net.scale[:,None]
    w1=receiver._optimized_fixed_w1;w2=taps@reference.DELAY.T
    active=(amp+b)>0
    ah=active*(1+b/(2*np.maximum(amp,1e-12)))
    diagonal=transfer*cache['mean_p']+theta[3]*cache['mean_p5']
    diagonal+=np.sum((w2*w1)*np.mean(ah,axis=0)[:,None],axis=0)
    imprint_total=front.imprint@theta[:4]+imprint@theta[4:]
    diagonal-=imprint_total
    base=raw*front.inverse*phase;f=f*phase;c=f@theta
    multiplier=np.minimum(1,receiver.clip_fraction*np.maximum(abs(base),1/np.sqrt(10))/np.maximum(abs(c),1e-12))
    gain=1+multiplier*diagonal
    if not prior:return dict(gain=gain)
    rows=pilot_idx_64;diff=reference.DIFF[rows];sums=reference.SUM[rows]
    if 'power_spectra' not in cache:
        cache['power_spectra']=np.fft.fft(np.stack((.5*p,.25*u*u,p*p/8,u*u*p/12)),axis=-1)/64
    fa,fb,fa5,fb5=cache['power_spectra']
    A=transfer[rows,None]*fa[diff]+theta[3]*fa5[diff]
    B=transfer[rows,None]*fb[sums]+theta[3]*fb5[sums]
    bh=active*(-b*pre*pre/(2*np.maximum(amp,1e-12)**3))
    spectra=np.fft.fft(np.concatenate((ah.T,bh.T),axis=0),axis=-1)/64
    # Preserve the original channel accumulation order, including rounding.
    for h in range(net.w1.shape[0]):
        a=spectra[h];v=spectra[h+net.w1.shape[0]]
        A+=w2[h,rows,None]*a[diff]*w1[h,None,:]
        B+=w2[h,rows,None]*v[sums]*w1[h,None,:].conj()
    idx=np.arange(4);A[idx,rows]-=imprint_total[rows]
    A*=(phase*front.inverse[rows]*multiplier[rows])[:,None]
    B*=(phase*front.inverse[rows]*multiplier[rows])[:,None]
    A[idx,rows]+=phase*front.inverse[rows]
    propagated=noise*np.sum(abs(A)**2+abs(B)**2,axis=1)
    return dict(gain=gain,noise=propagated,parameter_variance=np.zeros(4),output=base+c*multiplier)


def gain(receiver,raw,b,theta,P,phase,context,direct):
    if not hasattr(receiver,'_optimized_likelihood_cache') or not direct or np.any(P):
        return _ORIGINAL(receiver,raw,b,theta,P,phase,context,direct)
    pre=response(receiver,raw,b,theta,P,phase,context.raw_noise,prior=True)
    head=receiver.heads['bong']
    post=response(receiver,raw,head.net.thresholds,head.theta,head.P,phase,context.raw_noise,prior=False)
    known=np.ones(52)
    known[pilot_idx_52]=pre['noise']+.5*context.raw_noise*abs(context.inverse[pilot_idx_64])**2+pre['parameter_variance']
    coef,_,_=calibrate(pre['output'][seq_mask],context.gain*pre['gain'][seq_mask],np.maximum(known,1e-12),receiver._expected_pilots)
    return coef*context.gain*post['gain'][seq_mask]


def install(receiver):
    net=receiver._reliability_net
    receiver._optimized_fixed_w1=net.w1@reference.DELAY.T
    receiver._optimized_likelihood_cache={}
    original_start=receiver.start_packet
    def start(self,*args,**kwargs):
        self._optimized_likelihood_cache.clear()
        return original_start(*args,**kwargs)
    receiver.start_packet=types.MethodType(start,receiver)
    pipeline.cached_gain=gain
