# SPDX-License-Identifier: MIT
"""Pilot-only real Gaussian BONG for 16 complex output/poly coefficients and 4 CNN thresholds."""
import inspect,sys,textwrap,types
from pathlib import Path
import numpy as np
from .model import CNNFeatures,HybridHead
from .output_model import OutputHead
from ai.common.data_io import pilot_idx_64

class CombinedFeatures(CNNFeatures):
    def __init__(self,checkpoint):
        super().__init__(checkpoint)
        a,b,c,d,e=np.split(self.weights,[12,24,28,40])
        self.w1=(a+1j*b).reshape(4,3);self.w2=(d+1j*e).reshape(4,3)
        self.initial_thresholds=c.copy();self.thresholds=c.copy()
        self.mapping=np.zeros((16,8),complex);self.mapping[:4,:4]=np.eye(4)
        for h in range(4):self.mapping[4+3*h:7+3*h,4+h]=self.w2[h]
    def prepare(self,raw):
        u=np.fft.ifft(np.fft.ifftshift(raw,axes=-1),axis=-1)/self.rms
        return sum(np.roll(u,q,axis=-1)[...,None]*self.w1[:,q] for q in range(3))
    def transform(self,pre,thresholds,derivative=False):
        amp=abs(pre);unit=pre/np.maximum(amp,1e-12)
        hidden=unit*((amp+thresholds)>0 if derivative else np.maximum(amp+thresholds,0))
        taps=np.stack([np.roll(hidden,q,axis=-2) for q in range(3)],axis=-1)
        z=np.fft.fftshift(np.fft.fft(taps,axis=-3),axes=-3)*self.rms/self.scale[:,None]
        return z.reshape(*z.shape[:-2],12)
    def packet(self,raw,front):
        self.ltf=np.asarray(raw);self.ltf_pre=self.prepare(self.ltf)
        avg=self.ltf.mean(axis=0);self.divisor=np.where(abs(avg)>1e-10,avg,1)
        self.valid=abs(avg)>1e-10;self.front=front
    def symbol(self,raw,poly):
        self.raw=np.asarray(raw);self.pre=np.concatenate((self.ltf_pre,self.prepare(self.raw)[None]),axis=0);self.poly=poly
        return self.features_at(self.thresholds)
    def learned_at(self,b,derivative=False):
        z=self.transform(self.pre,b,derivative)
        imprint=z[:2].mean(axis=0)/self.divisor[:,None];imprint[~self.valid]=0
        return (z[2]-self.raw[:,None]*imprint)*self.front.inverse[:,None]
    def features_at(self,b):return np.c_[self.poly,self.learned_at(b)]

class CombinedHead:
    def __init__(self,net,*,adapt=True,threshold_std=.10,warmup_symbols=16):
        self.net=net;self.adapt=adapt;self.threshold_std=threshold_std;self.warmup_symbols=warmup_symbols;self.reset()
    def reset(self):
        self.state=np.r_[np.zeros(32),self.net.initial_thresholds]
        C=OutputHead(self.net).covariance
        self.P=np.zeros((36,36));self.P[:32,:32]=.5*np.block([[C.real,-C.imag],[C.imag,C.real]])
        self.P[32:,32:]=np.eye(4)*(self.threshold_std**2 if self.adapt else 0)
        self.net.thresholds=self.state[32:].copy()
        self.reference_rms=None;self.steps=0;self.accepted=0;self.threshold_updates=0
        self.last_step_accepted=False;self.last_rejection=None;self.condition_slow_paths=0;self.threshold_max_change=0.
        self._refresh_root()
    @property
    def theta(self):return self.state[:16]+1j*self.state[16:32]
    def _refresh_root(self):
        # Marginal E[da da^H] for native finite-state diagnostics. Decoder
        # likelihood/tracking/shrink policies are asserted off in this test.
        c=self.P[:16,:16]+self.P[16:32,16:32]+1j*(self.P[16:32,:16]-self.P[:16,16:32])
        self.covariance_root=np.linalg.cholesky((c+c.conj().T)/2)
    def start_packet(self,reference_rms,retention=.995):
        if self.reference_rms is not None:
            coord=np.r_[(reference_rms/self.reference_rms)**np.array([2,2,2,4]),np.ones(12)]
            coord=np.r_[coord,coord,np.ones(4)];self.state[:32]*=coord[:32];self.P*=coord[:,None]*coord[None,:]
        self.P/=retention;self.reference_rms=reference_rms;self._refresh_root();return False
    def joint_step(self,features,target,weights,phase):
        self.steps+=1;self.last_step_accepted=False;self.last_rejection=None
        x=features[pilot_idx_64];prediction=x@self.theta;error=target-prediction
        derivative=self.net.learned_at(self.state[32:],True)*phase
        jb=np.sum((derivative*self.theta[4:][None,:]).reshape(64,4,3),axis=-1)[pilot_idx_64]
        if not self.adapt or self.steps<=self.warmup_symbols:jb[:]=0
        jac=np.c_[x,1j*x,jb];J=np.r_[jac.real,jac.imag]
        w=2*np.r_[weights,weights];innovation=np.r_[error.real,error.imag]
        if not all(np.isfinite(v).all() for v in [J,w,innovation,self.P]):
            self.last_rejection='nonfinite_update';return features
        # Eight real observations, one Gaussian precision/BONG step. The
        # factor two follows Var(Re n)=Var(Im n)=Var(complex n)/2.
        jp=J@self.P;s=np.diag(1/w)+jp@J.T
        try:
            chol=np.linalg.cholesky(s)
            gain=np.linalg.solve(chol.T,np.linalg.solve(chol,jp)).T
        except np.linalg.LinAlgError:
            self.last_rejection='invalid_covariance';return features
        delta=gain@innovation;oldloss=float(np.sum(weights*abs(error)**2))
        lower=np.maximum(self.net.initial_thresholds-.5,-3.);upper=np.minimum(self.net.initial_thresholds+.5,-.02)
        for k in range(8):
            candidate=self.state+(.5**k)*delta;candidate[32:]=np.clip(candidate[32:],lower,upper)
            proposed=self.net.features_at(candidate[32:])*phase
            theta=candidate[:16]+1j*candidate[16:32]
            loss=float(np.sum(weights*abs(target-proposed[pilot_idx_64]@theta)**2))
            if np.isfinite(candidate).all() and loss<=oldloss+1e-12:
                changed=np.max(abs(candidate[32:]-self.state[32:]))
                self.threshold_updates+=int(changed>1e-14);self.threshold_max_change=max(self.threshold_max_change,float(changed))
                self.state=candidate;self.net.thresholds=candidate[32:].copy()
                # Joseph form avoids cancellation for the small real posterior.
                eye=np.eye(36)-gain@J;self.P=eye@self.P@eye.T+(gain/w[None,:])@gain.T
                self.P=(self.P+self.P.T)/2;self._refresh_root()
                self.last_step_accepted=True;self.accepted+=1;return proposed
        self.last_rejection='pilot_loss_increased';return features
    apply=staticmethod(HybridHead.apply)
    orthogonal_norm=OutputHead.orthogonal_norm

def attach(receiver,checkpoint,*,adapt=True):
    """Attach only to a private side-test instance; preserve native decoding."""
    import ai.online.waveform_pilot as native
    net=CombinedFeatures(checkpoint);front=receiver.frontend;original_start=front.start_packet;original_features=front.features
    def start(self,raw_ltf,equalized_ltf):
        original_start(raw_ltf,equalized_ltf);net.packet(raw_ltf,self)
    def features(self,raw):return net.symbol(raw,original_features(raw))
    front.start_packet=types.MethodType(start,front);front.features=types.MethodType(features,front)
    head=CombinedHead(net,adapt=adapt);receiver.heads['bong']=head;receiver._combined_cnn=net
    # Reuse the native method with a single explicit substitution so CPE,
    # outlier vetoes, clipping, diagnostics and soft-output policy stay matched.
    source=textwrap.dedent(inspect.getsource(native.WaveformPilotReceiver.update_then_equalize))
    needle='head.step(x,target,weights)';assert source.count(needle)==1
    source=source.replace(needle,"assert not self.likelihood_enabled and not self.policy16['tracking'] and not self.policy16['shrink']\n        features=head.joint_step(features,target,weights,phase)\n        x=features[pilot_idx_64]")
    namespace=dict(vars(native));exec(compile(source,__file__+':native_joint_hook','exec'),namespace)
    receiver.update_then_equalize=types.MethodType(namespace['update_then_equalize'],receiver)
    return head
