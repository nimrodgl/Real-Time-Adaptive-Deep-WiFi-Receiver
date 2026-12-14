# SPDX-License-Identifier: MIT
"""Frozen CNN input/activation; BONG-adapted effective depthwise output taps."""
import sys,types
from pathlib import Path
import numpy as np
from .model import CNNFeatures,HybridHead

class OutputFeatures(CNNFeatures):
    def __init__(self,checkpoint):
        super().__init__(checkpoint)
        a,b,c,d,e=np.split(self.weights,[12,24,28,40])
        self.w1=(a+1j*b).reshape(4,3);self.thresholds=c.copy();self.w2=(d+1j*e).reshape(4,3)
        self.mapping=np.zeros((16,8),complex);self.mapping[:4,:4]=np.eye(4)
        for h in range(4):self.mapping[4+3*h:7+3*h,4+h]=self.w2[h]
    def basis(self,raw):
        u=np.fft.ifft(np.fft.ifftshift(raw,axes=-1),axis=-1)/self.rms
        pre=sum(np.roll(u,q,axis=-1)[...,None]*self.w1[:,q] for q in range(3))
        hidden=pre*np.maximum(abs(pre)+self.thresholds,0)/np.maximum(abs(pre),1e-12)
        # (...,64,channel,tap), so the 12 coefficients are channel-major.
        taps=np.stack([np.roll(hidden,q,axis=-2) for q in range(3)],axis=-1)
        spectra=np.fft.fftshift(np.fft.fft(taps,axis=-3),axes=-3)*self.rms/self.scale[:,None]
        return spectra.reshape(*spectra.shape[:-2],12)

class OutputHead(HybridHead):
    def __init__(self,net,*,orthogonal_std=.01):
        self.net=net;self.orthogonal_std=orthogonal_std;self.reset()
    def reset(self):
        self.theta=np.zeros(16,complex)
        base=np.diag([1.]*4+[.03]*4).astype(complex)
        factor=self.net.mapping@base
        if self.orthogonal_std==0:
            self.covariance_root=np.zeros((16,16),complex);self.covariance_root[:,:8]=factor
        else:
            cov=factor@factor.conj().T
            for h in range(4):
                w=self.net.w2[h];idx=slice(4+3*h,7+3*h)
                cov[idx,idx]+=self.orthogonal_std**2*(np.eye(3)-np.outer(w,w.conj())/np.vdot(w,w).real)
            self.covariance_root=np.linalg.cholesky((cov+cov.conj().T)/2)
        self.reference_rms=None;self.last_step_accepted=False;self.last_rejection=None
        self.condition_slow_paths=0;self.steps=0;self.accepted=0
    def start_packet(self,reference_rms,retention=.995):
        if self.reference_rms is not None:
            coord=np.r_[(reference_rms/self.reference_rms)**np.array([2,2,2,4]),np.ones(12)]
            self.theta*=coord;self.covariance_root*=coord[:,None]
        self.reference_rms=reference_rms;self.covariance_root/=np.sqrt(retention);return False
    def step(self,x,target,weights,commit=True):
        self.steps+=1;self.last_step_accepted=False;self.last_rejection=None
        if not all(np.isfinite(v).all() for v in [x,target,weights,self.theta,self.covariance_root]):
            self.last_rejection='nonfinite_update';return self.theta.copy()
        error=target-x@self.theta;oldloss=float(np.sum(weights*abs(error)**2))
        prior=self.covariance_root;design=np.sqrt(weights)[:,None]*(x@prior)
        info=np.eye(16)+design.conj().T@design
        if 1+float(np.vdot(design,design).real)>1e10:
            self.condition_slow_paths+=1
            if np.linalg.cond(info)>1e10:self.last_rejection='ill_conditioned_information';return self.theta.copy()
        try:root=np.linalg.solve(np.linalg.cholesky(info),prior.conj().T).conj().T
        except np.linalg.LinAlgError:self.last_rejection='invalid_covariance';return self.theta.copy()
        delta=root@(root.conj().T@(x.conj().T@(weights*error)))
        for k in range(8):
            candidate=self.theta+.5**k*delta
            loss=float(np.sum(weights*abs(target-x@candidate)**2))
            if np.isfinite(candidate).all() and loss<=oldloss+1e-12:
                if commit:self.theta=candidate;self.covariance_root=root;self.last_step_accepted=True;self.accepted+=1
                return candidate
        self.last_rejection='pilot_loss_increased';return self.theta.copy()
    def orthogonal_norm(self):
        value=0.
        for h in range(4):
            w=self.net.w2[h];c=self.theta[4+3*h:7+3*h]
            value+=float(np.linalg.norm(c-w*np.vdot(w,c)/np.vdot(w,w).real)**2)
        return np.sqrt(value)

def attach(receiver,checkpoint,*,restricted=False):
    net=OutputFeatures(checkpoint);front=receiver.frontend
    original_start=front.start_packet;original_features=front.features
    def start(self,raw_ltf,equalized_ltf):
        original_start(raw_ltf,equalized_ltf)
        raw=np.asarray(raw_ltf);avg=raw.mean(axis=0);z=net.basis(raw).mean(axis=0)
        self.output_imprint=np.zeros((64,12),complex);valid=abs(avg)>1e-10
        self.output_imprint[valid]=z[valid]/avg[valid,None]
    def features(self,raw):
        raw=np.asarray(raw);poly=original_features(raw)
        learned=(net.basis(raw)-raw[:,None]*self.output_imprint)*self.inverse[:,None]
        return np.c_[poly,learned]
    front.start_packet=types.MethodType(start,front);front.features=types.MethodType(features,front)
    head=OutputHead(net,orthogonal_std=0. if restricted else .01)
    receiver.heads['bong']=head;receiver._output_cnn=net
    return head
