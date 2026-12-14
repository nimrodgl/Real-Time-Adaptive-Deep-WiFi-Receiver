"""Frozen per-modulation BONG settings from the five-seed TGn-B analysis."""
import inspect
import types

POLICY='frozen_tgn_b_selected_bong_for_tgn_d_5pct_v1'


def install(receiver):
    if getattr(receiver,'_tgn_d_policy',False):return
    import numpy as np
    from ai.common.data_io import seq_mask,pilot_idx_64,pilot_idx_52,data_idx_52,pilot_base_signs,PN_SEQUENCE
    from ai.common.neural_likelihood import calibrate
    from cnn_live import pipeline,optimized_likelihood
    from python_rx.phy import soft_demap
    original_start=receiver.start_packet;original_update=receiver.update_then_equalize
    namespace=dict(original_update.__func__.__globals__)
    namespace.update(inspect.getclosurevars(original_update.__func__).nonlocals)
    assert namespace.get('cached') is True and 'cached_gain' in original_update.__func__.__code__.co_names
    fit=receiver.bits_per_symbol==1

    def no_fit_gain(self,raw,b,theta,P,phase,context,direct):
        head=self.heads['bong']
        if hasattr(self,'_optimized_likelihood_cache'):
            response=optimized_likelihood.response(self,raw,head.net.thresholds,head.theta,P,phase,context.raw_noise,prior=False)
        else:
            response=pipeline._globals['diagonal_and_pilot_response'](self,raw,head.net.thresholds,head.theta,P,phase,context.raw_noise,direct,prior=False)
        return context.gain*response['gain'][seq_mask]
    if not fit:namespace['cached_gain']=no_fit_gain
    actual_demap=namespace['soft_demap'];capture={}

    def capture_demap(z,bits,**kwargs):
        capture.update(variance=np.asarray(kwargs['variance']).copy())
        return actual_demap(z,bits,**kwargs)
    namespace['soft_demap']=capture_demap
    cloned=types.FunctionType(original_update.__func__.__code__,namespace,original_update.__func__.__name__,
                              original_update.__func__.__defaults__,original_update.__func__.__closure__)
    original_update=types.MethodType(cloned,receiver)

    def start(self,*args,**kwargs):
        original_start(*args,**kwargs);self._residual_off_soft=[]

    def update(self,raw,index,optimizer):
        result=original_update(raw,index,optimizer)
        context=self._gain_context;phase=context.phase(raw,index)
        base=np.asarray(raw)*context.inverse*phase
        gain=context.gain
        if fit and result.residual_gate:
            known=np.ones(52)
            known[pilot_idx_52]=1.5*context.raw_noise*abs(context.inverse[pilot_idx_64])**2
            expected=pilot_base_signs*PN_SEQUENCE[index%len(PN_SEQUENCE)]
            coefficient,_,_=calibrate(base[seq_mask],gain,np.maximum(known,1e-12),expected)
            gain=coefficient*gain
        off=np.clip(soft_demap(base[seq_mask][data_idx_52],self.bits_per_symbol,
                              gain=gain[data_idx_52],variance=capture['variance']),-64.,64.)
        self._residual_off_soft.append(off)
        return result
    receiver.start_packet=types.MethodType(start,receiver);receiver.update_then_equalize=types.MethodType(update,receiver)
    receiver._tgn_d_policy=True;receiver._extra_pilot_gain_fit=fit


def activate():
    from cnn_live import bootstrap
    if getattr(bootstrap.install,'_tgn_d_policy',False):return
    previous=bootstrap.install;previous_receipt=bootstrap.receipt

    def prepare(bridge,bits):
        previous(bridge,bits);install(bridge._waveform_receivers[bits])
    prepare._tgn_d_policy=True;bootstrap.install=prepare

    def receipt(receiver):
        return dict(previous_receipt(receiver),experiment_policy=POLICY,
                    extra_pilot_gain_fit=receiver._extra_pilot_gain_fit,
                    selected_LTF_estimator='six_tap' if receiver.bits_per_symbol<=4 else 'per_carrier',
                    residual_off_control='same frontend, phase, header and likelihood; zero DATA residual; no extra updates')
    bootstrap.receipt=receipt
