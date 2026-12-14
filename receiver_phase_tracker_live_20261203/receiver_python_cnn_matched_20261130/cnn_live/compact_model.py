# SPDX-License-Identifier: MIT
"""Two frozen CNN channels plus four polynomial features; matched 12-real heads."""
import numpy as np
from ai.common.data_io import pilot_idx_64
from .model import HybridHead
from .threshold_model import AdaptiveFeatures,attach as attach_threshold

class CompactFeatures(AdaptiveFeatures):
    def __init__(self,checkpoint):
        super().__init__(checkpoint)
        self.channels=(0,2);self.width=2
        idx=np.asarray(self.channels,int)
        self.w1=self.w1[idx].copy();self.w2=self.w2[idx].copy();self.scale=self.scale[idx].copy()
        self.initial_thresholds=self.initial_thresholds[idx].copy();self.thresholds=self.initial_thresholds.copy()

class ProperHead:
    """Proper complex Gaussian form; thresholds fixed and covariance dimension reduced."""
    _proper_complex=True
    def __init__(self,net):self.net=net;self.matched_optimizer='bong';self.reset()
    @property
    def state(self):return np.r_[self.theta.real,self.theta.imag]
    @property
    def P(self):return .5*np.block([[self.C.real,-self.C.imag],[self.C.imag,self.C.real]])
    def reset(self):
        self.m=4+self.net.width;self.theta=np.zeros(self.m,complex)
        self.C=np.diag(np.r_[np.ones(4),np.ones(self.net.width)*.03**2]).astype(complex)
        self.net.thresholds=self.net.initial_thresholds.copy();self.reference_rms=None
        self.steps=0;self.accepted=0;self.last_step_accepted=False;self.last_rejection=None;self.condition_slow_paths=0
        self.covariance_root=np.linalg.cholesky(self.C)
    def start_packet(self,reference_rms,retention=.995):
        if self.reference_rms is not None:
            c=np.r_[(reference_rms/self.reference_rms)**np.array([2,2,2,4]),np.ones(self.net.width)]
            self.theta*=c
            if self.matched_optimizer=='bong':self.C*=c[:,None]*c[None,:]
        if self.matched_optimizer=='bong':
            self.C/=retention;self.covariance_root=np.linalg.cholesky(self.C)
        self.reference_rms=reference_rms;return False
    def joint_step(self,features,target,weights,phase):
        self.steps+=1;self.last_step_accepted=False;self.last_rejection=None
        x=features[pilot_idx_64];error=target-x@self.theta
        if not all(np.isfinite(a).all() for a in [x,target,weights,self.C]):self.last_rejection='nonfinite_update';return features
        if self.matched_optimizer=='sgd':
            gradient=-(x.conj().T@(weights*error))/max(float(weights.sum()),1e-12)
            self.last_gradient=np.r_[gradient.real,gradient.imag]
            delta=-self.learning_rate*gradient;attempts=1
        else:
            jp=x@self.C;s=np.diag(1/weights)+jp@x.conj().T
            try:chol=np.linalg.cholesky(s);gain=np.linalg.solve(chol.conj().T,np.linalg.solve(chol,jp)).conj().T
            except np.linalg.LinAlgError:self.last_rejection='invalid_covariance';return features
            delta=gain@error;attempts=8
        oldloss=float(np.sum(weights*abs(error)**2))
        for k in range(attempts):
            candidate=self.theta+.5**k*delta;loss=float(np.sum(weights*abs(target-x@candidate)**2))
            if np.isfinite(candidate).all() and loss<=oldloss+1e-12:
                self.theta=candidate
                if self.matched_optimizer=='bong':
                    eye=np.eye(self.m)-gain@x;self.C=eye@self.C@eye.conj().T+(gain/weights[None,:])@gain.conj().T
                    self.C=(self.C+self.C.conj().T)/2;self.covariance_root=np.linalg.cholesky(self.C)
                self.last_step_accepted=True;self.accepted+=1;return features
        self.last_rejection='pilot_loss_increased';return features
    apply=staticmethod(HybridHead.apply)



def attach(receiver,checkpoint):
    from .compact_native import install
    install()
    return attach_threshold(receiver,checkpoint,net_factory=CompactFeatures,head_factory=ProperHead)
