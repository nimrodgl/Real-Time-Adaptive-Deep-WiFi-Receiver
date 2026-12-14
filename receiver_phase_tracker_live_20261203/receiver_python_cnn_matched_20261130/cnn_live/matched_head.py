# SPDX-License-Identifier: MIT
"""Matched CNN parameterization; a single pilot-only GD or BONG step."""
import os
import types
import numpy as np
from ai.common.data_io import pilot_idx_64


def gd_joint_step(self, features, target, weights, phase):
    self.steps+=1;self.last_step_accepted=False;self.last_rejection=None
    count=len(self.theta);x=features[pilot_idx_64]
    error=target-x@self.theta
    derivative=self.net.learned_at(self.state[2*count:],True)*phase
    if count==16:
        jb=np.sum((derivative*self.theta[4:][None,:]).reshape(64,4,3),axis=-1)[pilot_idx_64]
    else:jb=derivative[pilot_idx_64]*self.theta[4:][None,:]
    if not self.adapt or self.steps<=self.warmup_symbols:jb[:]=0
    jac=np.c_[x,1j*x,jb];J=np.r_[jac.real,jac.imag]
    # L = sum_i w_i |target_i-prediction_i|^2 / (2 sum_i w_i).
    # One ordinary gradient step: no covariance, momentum, Adam or retraining.
    innovation=np.r_[error.real,error.imag]
    gradient=-(J.T@(np.r_[weights,weights]*innovation))/max(float(np.sum(weights)),1e-12)
    self.last_gradient=gradient.copy()
    if not np.isfinite(gradient).all():
        self.last_rejection='nonfinite_update';return features
    candidate=self.state-self.learning_rate*gradient
    lower=np.maximum(self.net.initial_thresholds-.5,-3.)
    upper=np.minimum(self.net.initial_thresholds+.5,-.02)
    candidate[2*count:]=np.clip(candidate[2*count:],lower,upper)
    proposed=self.net.features_at(candidate[2*count:])*phase
    theta=candidate[:count]+1j*candidate[count:2*count]
    loss=float(np.sum(weights*abs(target-proposed[pilot_idx_64]@theta)**2))
    oldloss=float(np.sum(weights*abs(error)**2))
    # Same loss-decrease safety condition as BONG, but no repeated GD steps
    # or line search: an unsafe single proposal is recorded and rejected.
    if not np.isfinite(candidate).all() or loss>oldloss+1e-12:
        self.last_rejection='pilot_loss_increased';return features
    changed=float(np.max(abs(candidate[2*count:]-self.state[2*count:])))
    self.threshold_updates+=int(changed>1e-14)
    self.threshold_max_change=max(self.threshold_max_change,changed)
    self.state=candidate;self.net.thresholds=candidate[2*count:].copy()
    self.last_step_accepted=True;self.accepted+=1
    return proposed


def install(head, optimizer):
    if optimizer not in ('bong','sgd'):raise ValueError(optimizer)
    head.matched_optimizer=optimizer
    head.learning_rate=float(os.environ.get('WIFI_CNN_GD_LR','0.01'))
    if not 0<head.learning_rate<=1:raise ValueError('Invalid CNN GD learning rate')
    proper=getattr(head,'_proper_complex',False)
    if optimizer=='sgd' and not proper:head.joint_step=types.MethodType(gd_joint_step,head)
    original_start=head.start_packet;original_joint=head.joint_step;original_reset=head.reset
    # Lifetime telemetry is independent of the optimizer state. A safety
    # reset may occur inside a packet and must not erase earlier calls.
    head.total_joint_calls=0
    def start(self,*args,**kwargs):
        self.packet_steps=0
        if optimizer=='bong' or proper:return original_start(*args,**kwargs)
        reference_rms=args[0] if args else kwargs['reference_rms']
        if self.reference_rms is not None:
            count=len(self.theta)
            coord=np.r_[(reference_rms/self.reference_rms)**np.array([2,2,2,4]),np.ones(count-4)]
            self.state[:2*count]*=np.r_[coord,coord]
        self.reference_rms=reference_rms
        # P/covariance_root are fixed interface placeholders in the GD lane.
        # They are neither tracked nor passed to the common demapper.
        return False
    def joint(self,*args,**kwargs):
        self.total_joint_calls+=1
        self.packet_steps+=1
        return original_joint(*args,**kwargs)
    def reset(self):
        original_reset();self.packet_steps=0
    head.start_packet=types.MethodType(start,head)
    head.joint_step=types.MethodType(joint,head)
    head.reset=types.MethodType(reset,head)
    head.packet_steps=0
