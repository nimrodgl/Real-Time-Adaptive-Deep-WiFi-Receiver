# SPDX-License-Identifier: MIT
"""Fixed complex time CNN + original polynomial features; eight-weight BONG."""
import numpy as np


def cnn_time(u,weights):
    """Complex Conv1D 1â†’4, modReLU, depthwise complex Conv1D; circular 3-taps."""
    a,b,c,d,e=np.split(weights,[12,24,28,40]);w1=(a+1j*b).reshape(4,3);w2=(d+1j*e).reshape(4,3)
    pre=sum(np.roll(u,q,axis=-1)[...,None]*w1[:,q] for q in range(3))
    amp=abs(pre);hidden=pre*np.maximum(0,amp+c)/np.maximum(amp,1e-12)
    return sum(np.roll(hidden,q,axis=-2)*w2[:,q] for q in range(3))

class CNNFeatures:
    def __init__(self,checkpoint):
        with np.load(checkpoint,allow_pickle=False) as d:
            self.weights=d['weights'].copy();self.rms=float(d['fixed_rms']);self.scale=d['feature_scale'].copy()
        self.weights.flags.writeable=False;self.scale.flags.writeable=False
    def basis(self,raw):
        u=np.fft.ifft(np.fft.ifftshift(np.asarray(raw),axes=-1),axis=-1)/self.rms
        branches=cnn_time(u,self.weights)
        return np.fft.fftshift(np.fft.fft(branches,axis=-2),axes=-2)*self.rms/self.scale

class HybridHead:
    def __init__(self,neural_prior=.03):self.neural_prior=neural_prior;self.reset()
    def reset(self):
        self.theta=np.zeros(8,complex);self.covariance_root=np.diag([1.]*4+[self.neural_prior]*4).astype(complex)
        self.reference_rms=None;self.last_step_accepted=False;self.last_rejection=None;self.condition_slow_paths=0;self.steps=0;self.accepted=0
    @property
    def covariance(self):return self.covariance_root@self.covariance_root.conj().T
    def start_packet(self,reference_rms,retention=.995):
        if self.reference_rms is not None:
            ratio=reference_rms/self.reference_rms;coordinate=np.r_[ratio**np.array([2,2,2,4]),np.ones(4)]
            self.theta*=coordinate;self.covariance_root*=coordinate[:,None]
        # CNN normalization is a fixed training-only physical RMS constant;
        # its feature coordinates do not change with packet RMS. Polynomial
        # coordinates retain exactly the baseline packet-rescaling rule.
        self.reference_rms=reference_rms;self.covariance_root/=np.sqrt(retention)
        return False
    def step(self,x,target,weights,commit=True):
        self.steps+=1;self.last_step_accepted=False;self.last_rejection=None
        if not all(np.isfinite(v).all() for v in [x,target,weights,self.theta,self.covariance_root]):self.last_rejection='nonfinite_update';return self.theta.copy()
        error=target-x@self.theta;oldloss=float(np.sum(weights*abs(error)**2))
        prior=self.covariance_root;design=np.sqrt(weights)[:,None]*(x@prior);info=np.eye(8)+design.conj().T@design
        bound=1+float(np.vdot(design,design).real)
        if bound>1e10:
            self.condition_slow_paths+=1
            if np.linalg.cond(info)>1e10:self.last_rejection='ill_conditioned_information';return self.theta.copy()
        try:l=np.linalg.cholesky(info);root=np.linalg.solve(l,prior.conj().T).conj().T
        except np.linalg.LinAlgError:self.last_rejection='invalid_covariance';return self.theta.copy()
        delta=root@(root.conj().T@(x.conj().T@(weights*error)))
        for backtrack in range(8):
            candidate=self.theta+.5**backtrack*delta;loss=float(np.sum(weights*abs(target-x@candidate)**2))
            if np.isfinite(candidate).all() and loss<=oldloss+1e-12:
                if commit:self.theta=candidate;self.covariance_root=root;self.last_step_accepted=True;self.accepted+=1
                return candidate
        self.last_rejection='pilot_loss_increased';return self.theta.copy()
    @staticmethod
    def apply(base,features,theta,clip_fraction=.18):
        correction=features@theta;limit=clip_fraction*np.maximum(abs(base),1/np.sqrt(10))
        correction*=np.minimum(1,limit/np.maximum(abs(correction),1e-12));return base+correction

def attach(receiver,checkpoint,disabled=False):
    """Private instance only. Existing waveform update, CPE and clipping remain native."""
    import types
    net=CNNFeatures(checkpoint);front=receiver.frontend
    original_start=front.start_packet;original_features=front.features
    def start(self,raw_ltf,equalized_ltf):
        original_start(raw_ltf,equalized_ltf)
        raw=np.asarray(raw_ltf);average=raw.mean(axis=0);reference=net.basis(raw).mean(axis=0)
        self.cnn_imprint=np.zeros((64,4),complex);valid=abs(average)>1e-10
        self.cnn_imprint[valid]=reference[valid]/average[valid,None]
    def features(self,symbol):
        raw=np.asarray(symbol);poly=original_features(raw)
        learned=np.zeros((64,4),complex) if disabled else (net.basis(raw)-raw[:,None]*self.cnn_imprint)*self.inverse[:,None]
        return np.concatenate((poly,learned),axis=1)
    front.start_packet=types.MethodType(start,front);front.features=types.MethodType(features,front)
    receiver.heads['bong']=HybridHead();receiver._hybrid_cnn=net
    return receiver.heads['bong']
