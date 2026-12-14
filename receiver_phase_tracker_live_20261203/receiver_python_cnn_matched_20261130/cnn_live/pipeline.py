# SPDX-License-Identifier: MIT
"""Private-instance CNN caches/fused kernels and single demapper integration."""
import threading,time,types
from collections import Counter,OrderedDict
import numpy as np
from . import fast_gain
from . import native
from ai.common.data_io import seq_mask,pilot_idx_64,data_idx_52,pilot_base_signs,PN_SEQUENCE
from ai.common.receiver_refinement import DataConfidence
from python_rx.phy import soft_demap

_TLS=threading.local()
def install_dispatch():
    import backend.ai_bridge as module
    if getattr(module.soft_metrics,'_single_cnn_dispatch',False):return
    original=module.soft_metrics
    def dispatch(z,raw,polarity,bits,context=None,*,neural_evidence=None):
        r=getattr(_TLS,'receiver',None)
        if r is not None and r._single_demap and r._gain_index==polarity and r.bits_per_symbol==bits:
            r._single_reuses+=1;return r._gain_soft[-1]
        return original(z,raw,polarity,bits,context,neural_evidence=neural_evidence)
    dispatch._single_cnn_dispatch=True;module.soft_metrics=dispatch

def install_cache(receiver,*,fused=False):
    net=getattr(receiver,'_combined_cnn',getattr(receiver,'_adaptive_cnn',None))
    old_packet=net.packet;old_symbol=net.symbol;old_prepare=net.prepare;old_transform=net.transform
    net._cache_stats=Counter();net._prepared={};net._ltf_transforms=OrderedDict();net._symbol_transforms={};net._learned={};net._features={}
    expanded=hasattr(net,'mapping')
    def packet(self,raw,front):
        self._prepared.clear();self._ltf_transforms.clear();self._symbol_transforms.clear();self._learned.clear();self._features.clear()
        return old_packet(raw,front)
    def prepare(self,raw):
        iq=receiver._packet_iq[:2] if np.asarray(raw).ndim==2 else receiver._current_iq
        key=(iq.ctypes.data,iq.shape)
        if key in self._prepared:self._cache_stats['prepare_hits']+=1;return self._prepared[key]
        self._cache_stats['prepare_misses']+=1
        value=native.prepare(iq,self.rms,self.w1) if fused else old_prepare(raw)
        self._prepared[key]=value
        if len(self._prepared)>4:self._prepared.pop(next(iter(self._prepared)))
        return value
    def execute(pre,b,derivative):
        net._cache_stats['executed_transforms']+=1
        if not fused:return old_transform(pre,b,derivative)
        z=native.time_features(pre,b,net.w2,derivative,expanded)
        axis=-3 if expanded else -2
        out=np.fft.fftshift(np.fft.fft(z,axis=axis),axes=axis)*net.rms/(net.scale[:,None] if expanded else net.scale)
        return out.reshape(*out.shape[:-2],12) if expanded else out
    def transform(self,pre,b,derivative=False):
        self._cache_stats['transform_requests']+=1;key=(np.asarray(b).tobytes(),bool(derivative))
        assert pre is self.pre,'Cached transform requires the current symbol identity'
        if key not in self._ltf_transforms:
            self._ltf_transforms[key]=execute(self.ltf_pre,b,derivative)
            if len(self._ltf_transforms)>16:self._ltf_transforms.popitem(last=False)
        else:self._cache_stats['ltf_hits']+=1
        if key not in self._symbol_transforms:self._symbol_transforms[key]=execute(self.pre[2],b,derivative)
        else:self._cache_stats['symbol_hits']+=1
        return np.concatenate((self._ltf_transforms[key],self._symbol_transforms[key][None]),axis=0)
    def learned(self,b,derivative=False):
        key=(np.asarray(b).tobytes(),bool(derivative))
        if key not in self._learned:
            z=self.transform(self.pre,b,derivative);imprint=z[:2].mean(axis=0)/self.divisor[:,None];imprint[~self.valid]=0
            value=(z[2]-self.raw[:,None]*imprint)*self.front.inverse[:,None]
            self._learned[key]=(value,imprint)
        else:self._cache_stats['learned_hits']+=1
        return self._learned[key][0]
    def features(self,b):
        key=np.asarray(b).tobytes()
        if key not in self._features:self._features[key]=np.c_[self.poly,self.learned_at(b)]
        else:self._cache_stats['feature_hits']+=1
        return self._features[key]
    def symbol(self,raw,poly):
        self._symbol_transforms.clear();self._learned.clear();self._features.clear()
        return old_symbol(raw,poly)
    for name,func in [('packet',packet),('prepare',prepare),('transform',transform),('learned_at',learned),('features_at',features),('symbol',symbol)]:
        setattr(net,name,types.MethodType(func,net))

def cached_values(receiver,raw,b,direct,*,derivative=True):
    net=receiver._reliability_net
    f=net.features_at(b);key=np.asarray(b).tobytes()
    imprint=net._learned[(key,False)][1]
    d=net.learned_at(b,True) if derivative else None
    return f,d,imprint,net.pre[2]

# Clone into a private globals dictionary; the reference module is unchanged.
_globals=dict(vars(fast_gain));_globals['cache_values']=cached_values
import inspect
_source=inspect.getsource(fast_gain.diagonal_and_pilot_response)
assert _source.count('f,db,imprint,pre=feature_values(receiver,raw,b,direct)')==1
_source=_source.replace('f,db,imprint,pre=feature_values(receiver,raw,b,direct)','f,db,imprint,pre=cache_values(receiver,raw,b,direct,derivative=prior)')
exec(compile(_source,__file__+':cached_gain_response','exec'),_globals)
cached_gain=types.FunctionType(fast_gain.gain_evidence.__code__,_globals,'cached_gain',fast_gain.gain_evidence.__defaults__)

def attach(bridge,receiver,*,cached=False,single=False):
    install_dispatch();receiver._reliability_net=getattr(receiver,'_combined_cnn',getattr(receiver,'_adaptive_cnn',None))
    receiver._single_demap=single;receiver._gain_index=None
    original_start=receiver.start_packet;original_update=receiver.update_then_equalize
    def start(self,raw,*args,**kwargs):
        original_start(raw,*args,**kwargs)
        self._gain_context=DataConfidence(np.asarray(raw)[:2],self.frontend.channel,self.frontend.inverse,projection_taps=self.data_taps,n_bpsc=self.bits_per_symbol)
        self._gain_soft=[];self._gain_index=None;self._single_reuses=0;self._evidence_ms=0.;self._equalizer_ms=0.;self._demap_ms=0.
    def update(self,raw,polarity,optimizer):
        self._current_iq=self._packet_iq[polarity+2]
        if not getattr(self,'_benchmark_score',True):return original_update(raw,polarity,optimizer)
        head=self.heads[optimizer];theta=head.theta.copy();b=head.net.thresholds.copy()
        # Equal likelihood processing: optimizer uncertainty is used only in
        # BONG's update, never to favor one lane's soft demapper calibration.
        P=np.zeros_like(head.P)
        now=time.perf_counter();result=original_update(raw,polarity,optimizer);self._equalizer_ms+=(time.perf_counter()-now)*1000
        now=time.perf_counter();raw=np.asarray(raw);context=self._gain_context
        expected=pilot_base_signs*PN_SEQUENCE[polarity%len(PN_SEQUENCE)];self._expected_pilots=expected
        base=raw*context.inverse;from ai.common.pilot_phase import correction
        from ai.common.causal_phase import enabled
        phase=(context.phase(raw,polarity) if enabled() else correction(base[pilot_idx_64],expected,inverse=context.inverse[pilot_idx_64]))
        err=raw[pilot_idx_64]*phase-context.channel[pilot_idx_64]*expected
        variance=np.maximum(max(context.raw_noise,float(np.mean(abs(err)**2)))*abs(context.inverse[seq_mask])**2,context.noise_floor*1e-6)
        gain=context.gain if result.residual_gate==0 else (cached_gain if cached else fast_gain.gain_evidence)(self,raw,b,theta,P,phase,context,True)
        self._evidence_ms+=(time.perf_counter()-now)*1000
        now=time.perf_counter();z=result.equalized_52[0]+1j*result.equalized_52[1]
        llr=np.clip(soft_demap(z[data_idx_52],self.bits_per_symbol,gain=gain[data_idx_52],variance=variance[data_idx_52]),-64,64)
        self._gain_soft.append(llr);self._gain_index=polarity;self._demap_ms+=(time.perf_counter()-now)*1000
        return result
    receiver.start_packet=types.MethodType(start,receiver);receiver.update_then_equalize=types.MethodType(update,receiver)
    original_process=bridge.process_raw_packet
    def process(self,*args,**kwargs):
        old=getattr(_TLS,'receiver',None);_TLS.receiver=receiver
        try:return original_process(*args,**kwargs)
        finally:_TLS.receiver=old
    bridge.process_raw_packet=types.MethodType(process,bridge)
