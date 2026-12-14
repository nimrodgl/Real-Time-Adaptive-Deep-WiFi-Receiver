# SPDX-License-Identifier: MIT
"""Packet-local NumPy optimizations; no new native binary or security change."""
import inspect,textwrap,types
from collections import OrderedDict
import numpy as np
from scipy.linalg.lapack import dpotrs,zpotrs
from ai.common.data_io import pilot_idx_64,seq_mask
from cnn_live import native,pipeline,fast_gain,optimized_likelihood

DEFAULT=dict(batch=True,workspace=True,ltf=True,solver=True)

def solve(chol,rhs):
    result,info=(zpotrs if np.iscomplexobj(chol) else dpotrs)(chol,rhs,lower=1)
    if info:raise np.linalg.LinAlgError('Existing LAPACK Cholesky solve failed: '+str(info))
    return result

def _work(head):
    m=len(head.theta);n=len(head.state);proper=getattr(head,'_proper_complex',False)
    w=dict(x=np.empty((4,m),complex),error=np.empty(4,complex),prediction=np.empty(4,complex),
        I=np.eye(m if proper else n),weighted=np.empty(4,complex))
    if not proper:
        lw=m-4
        w.update(d=np.empty((4,lw),complex),jb=np.empty((4,4),complex),J=np.empty((8,n)),
            w=np.empty(8),innovation=np.empty(8),JP=np.empty((8,n)),S=np.empty((8,8)))
    head._np_workspace=w

def joint(self,features,target,weights,phase):
    self.total_joint_calls+=1;self.packet_steps+=1;self.steps+=1
    self.last_step_accepted=False;self.last_rejection=None
    w=self._np_workspace;x=w['x'];theta=self.theta
    np.take(features,pilot_idx_64,axis=0,out=x)
    np.matmul(x,theta,out=w['prediction']);np.subtract(target,w['prediction'],out=w['error']);error=w['error']
    proper=getattr(self,'_proper_complex',False);sgd=self.matched_optimizer=='sgd'
    if proper:
        if not all(np.isfinite(a).all() for a in (x,target,weights,self.C)):
            self.last_rejection='nonfinite_update';return features
        if sgd:
            np.multiply(weights,error,out=w['weighted'])
            gradient=-(x.conj().T@w['weighted'])/max(float(weights.sum()),1e-12)
            self.last_gradient=np.r_[gradient.real,gradient.imag]
            delta=-self.learning_rate*gradient;attempts=1
        else:
            jp=x@self.C;s=jp@x.conj().T
            s.flat[::5]+=1/weights
            try:
                chol=np.linalg.cholesky(s)
                gain=(solve(chol,jp) if self._np_solver else np.linalg.solve(chol.conj().T,np.linalg.solve(chol,jp))).conj().T
            except np.linalg.LinAlgError:self.last_rejection='invalid_covariance';return features
            delta=gain@error;attempts=8
        oldloss=float(np.sum(weights*abs(error)**2))
        for k in range(attempts):
            candidate=theta+.5**k*delta
            loss=float(np.sum(weights*abs(target-x@candidate)**2))
            if np.isfinite(candidate).all() and loss<=oldloss+1e-12:
                self.theta=candidate
                if not sgd:
                    eye=w['I']-gain@x
                    self.C=eye@self.C@eye.conj().T+(gain/weights[None,:])@gain.conj().T
                    self.C=(self.C+self.C.conj().T)/2;self.covariance_root=np.linalg.cholesky(self.C)
                self.last_step_accepted=True;self.accepted+=1;return features
        self.last_rejection='pilot_loss_increased';return features
    m=len(theta);n=len(self.state);J=w['J']
    derivative=self.net.learned_at(self.state[2*m:],True)
    np.take(derivative,pilot_idx_64,axis=0,out=w['d']);np.multiply(w['d'],phase,out=w['d'])
    np.multiply(w['d'],theta[4:][None,:],out=w['d'])
    if m==16:np.sum(w['d'].reshape(4,4,3),axis=-1,out=w['jb'])
    else:w['jb'][:]=w['d']
    if not self.adapt or self.steps<=self.warmup_symbols:w['jb'].fill(0)
    J[:4,:m]=x.real;J[4:,:m]=x.imag
    np.negative(x.imag,out=J[:4,m:2*m]);J[4:,m:2*m]=x.real
    J[:4,2*m:]=w['jb'].real;J[4:,2*m:]=w['jb'].imag
    innovation=w['innovation'];innovation[:4]=error.real;innovation[4:]=error.imag
    obs=w['w'];obs[:4]=weights;obs[4:]=weights
    if sgd:
        gradient=-(J.T@(obs*innovation))/max(float(weights.sum()),1e-12)
        self.last_gradient=gradient.copy()
        if not np.isfinite(gradient).all():self.last_rejection='nonfinite_update';return features
        delta=-self.learning_rate*gradient;attempts=1
    else:
        obs*=2
        if not all(np.isfinite(a).all() for a in (J,obs,innovation,self.P)):
            self.last_rejection='nonfinite_update';return features
        np.matmul(J,self.P,out=w['JP']);np.matmul(w['JP'],J.T,out=w['S'])
        w['S'].flat[::9]+=1/obs
        try:
            chol=np.linalg.cholesky(w['S'])
            gain=(solve(chol,w['JP']) if self._np_solver else np.linalg.solve(chol.T,np.linalg.solve(chol,w['JP']))).T
        except np.linalg.LinAlgError:self.last_rejection='invalid_covariance';return features
        delta=gain@innovation;attempts=8
    oldloss=float(np.sum(weights*abs(error)**2))
    lower=np.maximum(self.net.initial_thresholds-.5,-3.);upper=np.minimum(self.net.initial_thresholds+.5,-.02)
    for k in range(attempts):
        candidate=self.state+.5**k*delta;candidate[2*m:]=np.clip(candidate[2*m:],lower,upper)
        proposed=self.net.features_at(candidate[2*m:])*phase
        after=candidate[:m]+1j*candidate[m:2*m]
        loss=float(np.sum(weights*abs(target-proposed[pilot_idx_64]@after)**2))
        if np.isfinite(candidate).all() and loss<=oldloss+1e-12:
            changed=float(np.max(abs(candidate[2*m:]-self.state[2*m:])))
            self.threshold_updates+=int(changed>1e-14);self.threshold_max_change=max(self.threshold_max_change,changed)
            self.state=candidate;self.net.thresholds=candidate[2*m:].copy()
            if not sgd:
                eye=w['I']-gain@J
                self.P=eye@self.P@eye.T+(gain/obs[None,:])@gain.T
                self.P=(self.P+self.P.T)/2;self._refresh_root()
            self.last_step_accepted=True;self.accepted+=1;return proposed
    self.last_rejection='pilot_loss_increased';return features

def install_head(head,workspace=True,solver=True):
    if getattr(head,'_np_head_installed',False):return
    head._np_solver=solver
    if workspace:
        _work(head);head.joint_step=types.MethodType(joint,head)
    elif solver and head.matched_optimizer=='bong':
        previous=inspect.getclosurevars(head.joint_step.__func__).nonlocals['original_joint']
        source=textwrap.dedent(inspect.getsource(previous.__func__))
        source=source.replace('np.linalg.solve(chol.T,np.linalg.solve(chol,jp))','_cho_solve(chol,jp)')
        source=source.replace('np.linalg.solve(chol.conj().T,np.linalg.solve(chol,jp))','_cho_solve(chol,jp)')
        ns=dict(previous.__func__.__globals__);ns['_cho_solve']=solve
        exec(compile(source,__file__+':same_update_cholesky_solve','exec'),ns);method=ns[previous.__func__.__name__]
        def wrapped(self,*a,**kw):
            self.total_joint_calls+=1;self.packet_steps+=1
            return method(self,*a,**kw)
        head.joint_step=types.MethodType(wrapped,head)
    head._np_head_installed=True

def _row(receiver):
    iq=receiver._packet_iq
    offset=int(receiver._current_iq.ctypes.data-iq.ctypes.data)
    if offset%iq.strides[0]:raise RuntimeError('IQ row identity mismatch')
    i=offset//iq.strides[0]
    if not 3<=i<len(iq):raise RuntimeError('Invalid DATA IQ index')
    return i

def _polynomial(iq,rms):
    t=iq/rms;p=abs(t)**2;c=t*p
    branches=np.stack((c,np.roll(c,1,axis=1),np.roll(c,2,axis=1),t*p**2),axis=-1)
    branches/=np.array([4.,4.,4.,24.])
    return np.fft.fftshift(np.fft.fft(branches,axis=1),axes=1)*rms

def _frozen_transform(pre,b,w2,rms,scale,derivative=False):
    amp=np.hypot(pre.real,pre.imag);den=np.maximum(amp,1e-12)
    activation=(amp+b)>0 if derivative else np.maximum(amp+b,0)
    hidden=np.empty_like(pre);hidden.real=(pre.real/den)*activation;hidden.imag=(pre.imag/den)*activation
    z=np.zeros_like(hidden)
    for q in range(3):z+=np.roll(hidden,q,axis=1)*w2[:,q]
    return np.fft.fftshift(np.fft.fft(z,axis=1),axes=1)*rms/scale

def install_receiver(receiver,**options):
    if getattr(receiver,'_np_receiver_installed',False):return
    config=dict(DEFAULT,**options);head=receiver.heads['bong'];net=receiver._reliability_net;front=receiver.frontend
    install_head(head,workspace=config['workspace'],solver=config['solver'])
    old_packet=net.packet;old_prepare=net.prepare;old_symbol=net.symbol;old_start=receiver.start_packet
    def packet(self,raw,front):
        self._np_imprints=OrderedDict();self._np_frozen={}
        if config['batch']:
            self._np_pre_all=np.zeros((len(receiver._packet_iq),64,len(self.w1)),complex)
            rows=receiver._np_valid_rows
            self._np_pre_all[rows]=native.prepare(receiver._packet_iq[rows],self.rms,self.w1)
        old_packet(raw,front)
        if config['workspace']:
            self._np_pre_work=np.empty((3,64,len(self.w1)),complex);self._np_pre_work[:2]=self.ltf_pre
        if config['batch'] and getattr(head,'_proper_complex',False):
            self._np_frozen[False]=_frozen_transform(self._np_pre_all,self.thresholds,self.w2,self.rms,self.scale)
    def prepare(self,raw):
        if not config['batch']:return old_prepare(raw)
        return self._np_pre_all[:2] if np.asarray(raw).ndim==2 else self._np_pre_all[_row(receiver)]
    def symbol(self,raw,poly):
        if not config['workspace']:return old_symbol(raw,poly)
        self._symbol_transforms.clear();self._learned.clear();self._features.clear()
        self.raw=np.asarray(raw);self.poly=poly;self._np_pre_work[2]=self.prepare(self.raw);self.pre=self._np_pre_work
        return self.features_at(self.thresholds)
    net.packet=types.MethodType(packet,net);net.prepare=types.MethodType(prepare,net);net.symbol=types.MethodType(symbol,net)
    if config['batch']:
        def start_front(self,raw_ltf,equalized_ltf):
            raw=np.asarray(raw_ltf);eq=np.asarray(equalized_ltf);average=raw.mean(axis=0)
            self.inverse=np.zeros(64,complex);valid=seq_mask & (abs(average)>1e-10)
            self.inverse[valid]=eq.mean(axis=0)[valid]/average[valid]
            iq=receiver._packet_iq;self.reference_rms=max(float(np.sqrt(np.mean(abs(iq[:2])**2))),1e-9)
            self.reference_fft_energy=max(float(np.vdot(raw,raw).real)*.5,4096e-18);self.input_energy_limit=256*self.reference_fft_energy
            values=receiver._np_raw_packet
            energy=np.array([float(np.vdot(row,row).real) for row in values])
            eligible=np.isfinite(energy)&(energy<=self.input_energy_limit);eligible[:2]=True;eligible[2]=False
            receiver._np_valid_rows=np.flatnonzero(eligible)
            poly=np.zeros((*iq.shape,4),complex);poly[eligible]=_polynomial(iq[eligible],self.reference_rms)
            ref=np.mean(poly[:2],axis=0)
            self.imprint=np.zeros((64,4),complex);self.imprint[valid]=ref[valid]/average[valid,None]
            receiver._np_poly_all=(poly-values[:,:,None]*self.imprint)*self.inverse[None,:,None]
            noise=.5*abs(raw[0]-raw[1])**2*abs(self.inverse)**2
            floor=max(float(np.median(noise[seq_mask]))*.1,1e-5);self.noise=np.maximum(noise,floor)
            net.packet(raw,self)
        def features(self,raw):return net.symbol(raw,receiver._np_poly_all[_row(receiver)])
        front.start_packet=types.MethodType(start_front,front);front.features=types.MethodType(features,front)
    def start(self,raw,*a,**kw):
        self._np_raw_packet=np.asarray(raw)
        return old_start(raw,*a,**kw)
    receiver.start_packet=types.MethodType(start,receiver)
    if config['ltf'] or (config['batch'] and getattr(head,'_proper_complex',False)):
        expanded=hasattr(net,'mapping')
        def execute(pre,b,derivative):
            z=native.time_features(pre,b,net.w2,derivative,expanded);axis=-3 if expanded else -2
            value=np.fft.fftshift(np.fft.fft(z,axis=axis),axes=axis)*net.rms/(net.scale[:,None] if expanded else net.scale)
            return value.reshape(*value.shape[:-2],12) if expanded else value
        def learned(self,b,derivative=False):
            key=(np.asarray(b).tobytes(),bool(derivative))
            if key in self._learned:return self._learned[key][0]
            if key not in self._np_imprints:
                if config['batch'] and getattr(head,'_proper_complex',False):
                    assert np.array_equal(b,self.initial_thresholds),'Frozen PSK thresholds changed'
                    if derivative not in self._np_frozen:
                        self._np_frozen[derivative]=_frozen_transform(self._np_pre_all,b,self.w2,self.rms,self.scale,derivative)
                    z=self._np_frozen[derivative][:2]
                else:
                    if key not in self._ltf_transforms:self._ltf_transforms[key]=execute(self.ltf_pre,b,derivative)
                    z=self._ltf_transforms[key]
                imprint=z.mean(axis=0)/self.divisor[:,None];imprint[~self.valid]=0;self._np_imprints[key]=imprint
                if len(self._np_imprints)>16:
                    old,_=self._np_imprints.popitem(last=False);self._ltf_transforms.pop(old,None)
            imprint=self._np_imprints[key]
            if config['batch'] and getattr(head,'_proper_complex',False):z=self._np_frozen[derivative][_row(receiver)]
            else:
                if key not in self._symbol_transforms:self._symbol_transforms[key]=execute(self.pre[2],b,derivative)
                z=self._symbol_transforms[key]
            value=(z-self.raw[:,None]*imprint)*self.front.inverse[:,None]
            self._learned[key]=(value,imprint);return value
        net.learned_at=types.MethodType(learned,net)
    if config['workspace']:
        receiver._np_zero_P=np.zeros((len(head.state),len(head.state)));receiver._np_zero_P.flags.writeable=False
        # Keep exactly the existing demapper; avoid constructing discarded covariance arrays.
        if hasattr(receiver,'_optimized_likelihood_cache'):
            source=inspect.getsource(optimized_likelihood.gain);ns=dict(optimized_likelihood.__dict__)
        else:
            source=inspect.getsource(fast_gain.gain_evidence);ns=dict(pipeline._globals)
        source=source.replace('head.P','receiver._np_zero_P')
        exec(compile(source,__file__+':same_gain_zero_covariance','exec'),ns)
        gain=ns['gain'] if hasattr(receiver,'_optimized_likelihood_cache') else ns['gain_evidence']
        original=receiver.update_then_equalize
        code=textwrap.dedent(inspect.getsource(original.__func__)).replace('P=np.zeros_like(head.P)','P=self._np_zero_P')
        ns=dict(original.__func__.__globals__);ns.update(inspect.getclosurevars(original.__func__).nonlocals);ns['cached_gain']=gain
        exec(compile(code,__file__+':same_demapper_cached_zero','exec'),ns)
        receiver.update_then_equalize=types.MethodType(ns['update'],receiver)
    receiver._np_receiver_installed=True;receiver._np_optimization_options=config
