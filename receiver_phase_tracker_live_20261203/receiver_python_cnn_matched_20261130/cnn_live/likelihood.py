# SPDX-License-Identifier: MIT
"""Decoder-only CNN likelihood ablations; the equalizer state is untouched."""
import sys,time,types
from pathlib import Path
import numpy as np
from ai.common.data_io import seq_mask,data_idx_52,pilot_idx_64,pilot_idx_52,pilot_base_signs,PN_SEQUENCE
from ai.common.receiver_refinement import DataConfidence
from ai.common.neural_likelihood import calibrate
from ai.online.waveform_pilot import waveform_basis
from python_rx.phy import soft_demap

VARIANTS=['CNN_REF','CNN_GAIN','CNN_VARIANCE','CNN_BOTH']
K=np.arange(-32,32);DELAY=np.exp(-2j*np.pi*K[:,None]*np.arange(3)[None,:]/64)
DIFF=(np.arange(64)[:,None]-np.arange(64)[None,:])%64
SUM=(np.arange(64)[:,None]+np.arange(64)[None,:])%64

def features(receiver,raw,b):
    net=receiver._reliability_net;front=receiver.frontend
    pre=np.concatenate((net.ltf_pre,net.prepare(raw)[None]),axis=0)
    z=net.transform(pre,b);dz=net.transform(pre,b,True)
    imprint=z[:2].mean(axis=0)/net.divisor[:,None];imprint[~net.valid]=0
    dimprint=dz[:2].mean(axis=0)/net.divisor[:,None];dimprint[~net.valid]=0
    learned=(z[2]-raw[:,None]*imprint)*front.inverse[:,None]
    derivative=(dz[2]-raw[:,None]*dimprint)*front.inverse[:,None]
    poly=(waveform_basis(raw,front.reference_rms)-raw[:,None]*front.imprint)*front.inverse[:,None]
    return np.c_[poly,learned],derivative,imprint,pre[2]

def response(receiver,raw,b,theta,P,phase,raw_noise):
    """Wirtinger input Jacobian + exact local real parameter covariance.

    CPE and observed clipping multipliers are held fixed. Gaussian scalar
    likelihood is an approximation; noise propagation includes off-diagonal
    and conjugate Jacobian terms, but the mean uses the direct diagonal.
    """
    front=receiver.frontend;net=receiver._reliability_net
    f,db,imprint,pre=features(receiver,raw,b)
    u=np.fft.ifft(np.fft.ifftshift(raw))/front.reference_rms;p=abs(u)**2
    fa=np.fft.fft(.5*p)/64;fb=np.fft.fft(.25*u*u)/64
    fa5=np.fft.fft(p*p/8)/64;fb5=np.fft.fft(u*u*p/12)/64
    poly_transfer=DELAY@theta[:3]
    A=poly_transfer[:,None]*fa[DIFF]+theta[3]*fa5[DIFF]
    B=poly_transfer[:,None]*fb[SUM]+theta[3]*fb5[SUM]
    output=(theta[4:,None]*net.w2 if len(theta)==4+net.w1.shape[0] else theta[4:].reshape(4,3))/net.scale[:,None]
    w1=net.w1@DELAY.T;w2=output@DELAY.T
    amp=abs(pre);active=(amp+b)>0
    ah=active*(1+b/(2*np.maximum(amp,1e-12)))
    bh=active*(-b*pre*pre/(2*np.maximum(amp,1e-12)**3))
    for h in range(net.w1.shape[0]):
        a=np.fft.fft(ah[:,h])/64;v=np.fft.fft(bh[:,h])/64
        A+=w2[h,:,None]*a[DIFF]*w1[h,None,:]
        B+=w2[h,:,None]*v[SUM]*w1[h,None,:].conj()
    idx=np.arange(64);A[idx,idx]-=front.imprint@theta[:4]+imprint@theta[4:]
    base=raw*front.inverse*phase;f=f*phase;correction=f@theta
    multiplier=np.minimum(1,receiver.clip_fraction*np.maximum(abs(base),1/np.sqrt(10))/np.maximum(abs(correction),1e-12))
    relative_gain=1+multiplier*np.diag(A)
    A*= (phase*front.inverse*multiplier)[:,None]
    B*= (phase*front.inverse*multiplier)[:,None]
    A[idx,idx]+=phase*front.inverse
    propagated_noise=raw_noise*np.sum(abs(A)**2+abs(B)**2,axis=1)
    db=db*phase
    jb=(db*theta[4:][None,:] if len(theta)==4+net.w1.shape[0] else np.sum((db*theta[4:][None,:]).reshape(64,4,3),axis=-1))
    jac=(np.c_[f,1j*f] if P.shape[0]==2*len(theta) else np.c_[f,1j*f,jb])*multiplier[:,None]
    parameter_variance=np.maximum(np.sum((jac@P)*jac.conj(),axis=1).real,0)
    output=base+correction*multiplier
    return dict(gain=relative_gain,noise=propagated_noise,parameter_variance=parameter_variance,
                output=output,A=A,B=B,parameter_jacobian=jac)

def attach(receiver,*,disabled=False):
    receiver._reliability_net=getattr(receiver,'_combined_cnn',getattr(receiver,'_adaptive_cnn',None))
    assert receiver._reliability_net is not None
    original_start=receiver.start_packet;original_update=receiver.update_then_equalize
    def start(self,raw,*args,**kwargs):
        original_start(raw,*args,**kwargs)
        self._soft_context=DataConfidence(np.asarray(raw)[:2],self.frontend.channel,self.frontend.inverse,
            projection_taps=self.data_taps,n_bpsc=self.bits_per_symbol)
        self._soft_variants={m:[] for m in VARIANTS};self._soft_stats=[]
        self._soft_evidence_ms=0.;self._soft_hook_ms=0.;self._soft_demap_ms={m:0. for m in VARIANTS}
    def update(self,raw,polarity_index,optimizer):
        if not getattr(self,'_soft_enabled',True):return original_update(raw,polarity_index,optimizer)
        before=time.perf_counter();head=self.heads[optimizer]
        theta=head.theta.copy();b=head.net.thresholds.copy();P=head.P.copy()
        capture_ms=(time.perf_counter()-before)*1000
        result=original_update(raw,polarity_index,optimizer)
        started=time.perf_counter();raw=np.asarray(raw);context=self._soft_context
        z=result.equalized_52[0]+1j*result.equalized_52[1]
        expected=pilot_base_signs*PN_SEQUENCE[polarity_index%len(PN_SEQUENCE)]
        base=raw*context.inverse;phase=np.exp(-1j*np.angle(np.sum(base[pilot_idx_64]*expected)))
        error=raw[pilot_idx_64]*phase-context.channel[pilot_idx_64]*expected
        old_variance=np.maximum(max(context.raw_noise,float(np.mean(abs(error)**2)))*abs(context.inverse[seq_mask])**2,context.noise_floor*1e-6)
        gain=context.gain
        if disabled or result.residual_gate==0:
            new_gain=gain;new_variance=old_variance;gain_variance=np.zeros(52)
            self._soft_stats.append(dict(fallback=True))
        else:
            pre=response(self,raw,b,theta,P,phase,context.raw_noise)
            post=response(self,raw,head.net.thresholds,head.theta,head.P,phase,context.raw_noise)
            np.testing.assert_allclose(post['output'][seq_mask],z,rtol=1e-8,atol=1e-8)
            ltf_noise=.5*context.raw_noise*abs(context.inverse[seq_mask])**2
            known=pre['noise'][seq_mask]+ltf_noise+pre['parameter_variance'][seq_mask]
            pre_gain=gain*pre['gain'][seq_mask];post_gain=gain*post['gain'][seq_mask]
            coefficient,coefficient_var,_=calibrate(pre['output'][seq_mask],pre_gain,np.maximum(known,1e-12),expected)
            # Pre-update pilot innovations, not fitted post-update residuals.
            innovation=pre['output'][pilot_idx_64]-pre_gain[pilot_idx_52]*expected
            excess=max(0.,float(np.mean(abs(innovation)**2))-float(np.mean(known[pilot_idx_52])))
            new_variance=np.maximum(post['noise'][seq_mask]+ltf_noise+post['parameter_variance'][seq_mask]+excess,context.noise_floor*1e-6)
            new_gain=coefficient*post_gain;gain_variance=coefficient_var*abs(post_gain)**2
            self._soft_stats.append(dict(fallback=False,gain_deviation=float(np.mean(abs(new_gain-gain))),
                variance_ratio=float(np.mean(new_variance/old_variance)),excess=excess,
                mean_parameter_variance=float(np.mean(post['parameter_variance'][seq_mask]))))
        self._soft_evidence_ms+=(time.perf_counter()-started)*1000
        for name,g,v in [('CNN_REF',gain,old_variance),('CNN_GAIN',new_gain,old_variance),
                         ('CNN_VARIANCE',gain,new_variance),('CNN_BOTH',new_gain,new_variance+gain_variance)]:
            now=time.perf_counter();llr=np.clip(soft_demap(z[data_idx_52],self.bits_per_symbol,gain=g[data_idx_52],variance=v[data_idx_52]),-64,64)
            self._soft_demap_ms[name]+=(time.perf_counter()-now)*1000;self._soft_variants[name].append(llr)
        self._soft_hook_ms+=capture_ms+(time.perf_counter()-started)*1000
        return result
    receiver.start_packet=types.MethodType(start,receiver);receiver.update_then_equalize=types.MethodType(update,receiver)
