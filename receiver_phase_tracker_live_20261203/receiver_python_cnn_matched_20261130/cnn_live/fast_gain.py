# SPDX-License-Identifier: MIT
"""Exact dependency pruning of the tested gain-only demapper; no new policy."""
import sys,time,types,inspect
from pathlib import Path
import numpy as np
from . import likelihood as reference
from ai.common.data_io import seq_mask,pilot_idx_64,pilot_idx_52,data_idx_52,pilot_base_signs,PN_SEQUENCE
from ai.common.receiver_refinement import DataConfidence
from ai.common.neural_likelihood import calibrate
from python_rx.phy import soft_demap

def basis_time(u,rms):
    t=u/rms;p=abs(t)**2;c=t*p
    branches=np.stack((c,np.roll(c,1),np.roll(c,2),t*p**2),axis=1)
    branches/=np.array([4.,4.,4.,24.])
    return np.fft.fftshift(np.fft.fft(branches,axis=0),axes=0)*rms

def install_direct_front(receiver):
    """Call BEFORE attaching the CNN: native polynomial frontend uses IQ too."""
    front=receiver.frontend
    def start(self,raw_ltf,equalized_ltf):
        raw=np.asarray(raw_ltf);equalized=np.asarray(equalized_ltf);average=raw.mean(axis=0)
        self.inverse=np.zeros(64,complex);valid=seq_mask & (abs(average)>1e-10)
        self.inverse[valid]=equalized.mean(axis=0)[valid]/average[valid]
        t=receiver._packet_iq[:2]
        self.reference_rms=max(float(np.sqrt(np.mean(abs(t)**2))),1e-9)
        self.reference_fft_energy=max(float(np.vdot(raw,raw).real)*.5,4096e-18)
        self.input_energy_limit=256*self.reference_fft_energy
        ref=np.mean([basis_time(row,self.reference_rms) for row in t],axis=0)
        self.imprint=np.zeros((64,4),complex);self.imprint[valid]=ref[valid]/average[valid,None]
        noise=.5*abs(raw[0]-raw[1])**2*abs(self.inverse)**2
        floor=max(float(np.median(noise[seq_mask]))*.1,1e-5);self.noise=np.maximum(noise,floor)
    def features(self,raw):
        return (basis_time(receiver._current_iq,self.reference_rms)-np.asarray(raw)[:,None]*self.imprint)*self.inverse[:,None]
    front.start_packet=types.MethodType(start,front);front.features=types.MethodType(features,front)

def install_direct_cnn(receiver):
    net=getattr(receiver,'_combined_cnn',getattr(receiver,'_adaptive_cnn',None))
    def prepare(self,raw):
        t=receiver._packet_iq[:2] if np.asarray(raw).ndim==2 else receiver._current_iq
        u=t/self.rms
        return sum(np.roll(u,q,axis=-1)[...,None]*self.w1[:,q] for q in range(3))
    net.prepare=types.MethodType(prepare,net)

def feature_values(receiver,raw,b,direct):
    net=receiver._reliability_net;front=receiver.frontend
    pre=np.concatenate((net.ltf_pre,net.prepare(raw)[None]),axis=0)
    z=net.transform(pre,b);dz=net.transform(pre,b,True)
    imprint=z[:2].mean(axis=0)/net.divisor[:,None];imprint[~net.valid]=0
    di=dz[:2].mean(axis=0)/net.divisor[:,None];di[~net.valid]=0
    learned=(z[2]-raw[:,None]*imprint)*front.inverse[:,None]
    derivative=(dz[2]-raw[:,None]*di)*front.inverse[:,None]
    poly_basis=basis_time(receiver._current_iq,front.reference_rms) if direct else reference.waveform_basis(raw,front.reference_rms)
    poly=(poly_basis-raw[:,None]*front.imprint)*front.inverse[:,None]
    return np.c_[poly,learned],derivative,imprint,pre[2]

def diagonal_and_pilot_response(receiver,raw,b,theta,P,phase,noise,direct,*,prior):
    """Prior: exact 4 pilot rows. Posterior: direct diagonal only."""
    net=receiver._reliability_net;front=receiver.frontend
    f,db,imprint,pre=feature_values(receiver,raw,b,direct)
    u=(receiver._current_iq if direct else np.fft.ifft(np.fft.ifftshift(raw)))/front.reference_rms
    p=abs(u)**2;transfer=reference.DELAY@theta[:3]
    taps=(theta[4:,None]*net.w2 if len(theta)==4+net.w1.shape[0] else theta[4:].reshape(4,3))/net.scale[:,None]
    w1=net.w1@reference.DELAY.T;w2=taps@reference.DELAY.T
    amp=abs(pre);active=(amp+b)>0
    ah=active*(1+b/(2*np.maximum(amp,1e-12)))
    diagonal=transfer*np.mean(.5*p)+theta[3]*np.mean(p*p/8)
    diagonal+=np.sum((w2*w1)*np.mean(ah,axis=0)[:,None],axis=0)
    imprint_total=front.imprint@theta[:4]+imprint@theta[4:]
    diagonal-=imprint_total
    base=raw*front.inverse*phase;f=f*phase;c=f@theta
    multiplier=np.minimum(1,receiver.clip_fraction*np.maximum(abs(base),1/np.sqrt(10))/np.maximum(abs(c),1e-12))
    gain=1+multiplier*diagonal
    if not prior:return dict(gain=gain)
    rows=pilot_idx_64;diff=reference.DIFF[rows];sums=reference.SUM[rows]
    fa=np.fft.fft(.5*p)/64;fb=np.fft.fft(.25*u*u)/64
    fa5=np.fft.fft(p*p/8)/64;fb5=np.fft.fft(u*u*p/12)/64
    A=transfer[rows,None]*fa[diff]+theta[3]*fa5[diff]
    B=transfer[rows,None]*fb[sums]+theta[3]*fb5[sums]
    bh=active*(-b*pre*pre/(2*np.maximum(amp,1e-12)**3))
    for h in range(net.w1.shape[0]):
        a=np.fft.fft(ah[:,h])/64;v=np.fft.fft(bh[:,h])/64
        A+=w2[h,rows,None]*a[diff]*w1[h,None,:]
        B+=w2[h,rows,None]*v[sums]*w1[h,None,:].conj()
    idx=np.arange(4);A[idx,rows]-=imprint_total[rows]
    A*=(phase*front.inverse[rows]*multiplier[rows])[:,None]
    B*=(phase*front.inverse[rows]*multiplier[rows])[:,None]
    A[idx,rows]+=phase*front.inverse[rows]
    propagated=noise*np.sum(abs(A)**2+abs(B)**2,axis=1)
    db=db*phase
    jb=db*theta[4:][None,:] if len(theta)==4+net.w1.shape[0] else np.sum((db*theta[4:][None,:]).reshape(64,4,3),axis=-1)
    jac=(np.c_[f[rows],1j*f[rows]] if P.shape[0]==2*len(theta) else np.c_[f[rows],1j*f[rows],jb[rows]])*multiplier[rows,None]
    variance=np.maximum(np.sum((jac@P)*jac.conj(),axis=1).real,0)
    return dict(gain=gain,noise=propagated,parameter_variance=variance,output=base+c*multiplier)

def gain_evidence(receiver,raw,b,theta,P,phase,context,direct):
    pre=diagonal_and_pilot_response(receiver,raw,b,theta,P,phase,context.raw_noise,direct,prior=True)
    head=receiver.heads['bong']
    post=diagonal_and_pilot_response(receiver,raw,head.net.thresholds,head.theta,head.P,phase,context.raw_noise,direct,prior=False)
    known=np.ones(52)
    known[pilot_idx_52]=pre['noise']+.5*context.raw_noise*abs(context.inverse[pilot_idx_64])**2+pre['parameter_variance']
    expected=receiver._expected_pilots
    coef,_,_=calibrate(pre['output'][seq_mask],context.gain*pre['gain'][seq_mask],np.maximum(known,1e-12),expected)
    return coef*context.gain*post['gain'][seq_mask]

_source=inspect.getsource(reference.response)
assert _source.count('f,db,imprint,pre=features(receiver,raw,b)')==1
assert _source.count('u=np.fft.ifft(np.fft.ifftshift(raw))/front.reference_rms')==1
_source=_source.replace('def response(', 'def response_iq(').replace('f,db,imprint,pre=features(receiver,raw,b)',
    'f,db,imprint,pre=iq_features(receiver,raw,b)').replace('u=np.fft.ifft(np.fft.ifftshift(raw))/front.reference_rms','u=receiver._current_iq/front.reference_rms')
_namespace=dict(vars(reference));_namespace['iq_features']=lambda r,x,b:feature_values(r,x,b,True)
exec(compile(_source,__file__+':direct_iq_response','exec'),_namespace)
response_iq=_namespace['response_iq']

def reference_evidence(receiver,raw,b,theta,P,phase,context,direct=False):
    response=response_iq if direct else reference.response
    pre=response(receiver,raw,b,theta,P,phase,context.raw_noise)
    h=receiver.heads['bong'];post=response(receiver,raw,h.net.thresholds,h.theta,h.P,phase,context.raw_noise)
    known=pre['noise'][seq_mask]+.5*context.raw_noise*abs(context.inverse[seq_mask])**2+pre['parameter_variance'][seq_mask]
    coef,_,_=calibrate(pre['output'][seq_mask],context.gain*pre['gain'][seq_mask],np.maximum(known,1e-12),receiver._expected_pilots)
    return coef*context.gain*post['gain'][seq_mask]

