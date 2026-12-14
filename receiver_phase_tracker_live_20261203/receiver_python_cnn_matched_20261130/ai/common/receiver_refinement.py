"""Optional 64QAM refinement policies; supervision uses LTFs and pilots only."""
import os
import numpy as np
from ai.common.data_io import seq_mask,data_idx_52,pilot_idx_64,pilot_base_signs,PN_SEQUENCE


def settings():
    confidence=os.environ.get('WIFI_DATA_CONFIDENCE','uniform')
    tracking=os.environ.get('WIFI_BONG_TRACKING','fixed')
    cap=float(os.environ.get('WIFI_64QAM_INVERSE_CAP','3'))
    clip=float(os.environ.get('WIFI_64QAM_RESIDUAL_CLIP','.18'))
    calibration=os.environ.get('WIFI_NEURAL_CALIBRATION','none')
    uncertainty=os.environ.get('WIFI_CONFIDENCE_UNCERTAINTY','pooled')
    if confidence not in {'uniform','gain_noise'} or tracking not in {'fixed','ltf_adaptive'}:
        raise ValueError('Invalid receiver refinement policy')
    if not np.isfinite(cap) or not 1<=cap<=12 or not np.isfinite(clip) or not 0<clip<=.5:
        raise ValueError('Invalid bounded clipping configuration')
    if calibration not in {'none','pilot_model'} or uncertainty not in {'pooled','heldout_predictive'}:
        raise ValueError('Invalid likelihood calibration policy')
    return dict(confidence=confidence,tracking=tracking,inverse_cap=cap,residual_clip=clip,
                calibration=calibration,uncertainty=uncertainty)


class DataConfidence:
    """Gaussian max-log approximation with the actual linear gain/noise.

    Raw noise is pooled across the two LTF repetitions. A current-pilot
    residual floor is measured before either optimizer's current update;
    no fitted pilot residual or DATA decisions are treated as ground truth.
    """
    def __init__(self,raw_ltf,channel,inverse,*,projection_taps=0,n_bpsc=6):
        self.channel=np.zeros(64,complex)
        self.channel[seq_mask]=np.asarray(channel,complex)
        self.inverse=np.asarray(inverse,complex)
        self.gain=(self.channel*self.inverse)[seq_mask]
        raw=np.asarray(raw_ltf,complex)
        floor=max(float(np.mean(abs(self.channel[seq_mask])**2))*1e-6,1e-12)
        self.raw_noise=max(float(.5*np.mean(abs(raw[0,seq_mask]-raw[1,seq_mask])**2)),floor)
        self.noise_floor=floor
        self.policy=settings()
        from ai.common.bong16_options import options
        self.shared16_likelihood=n_bpsc==4 and options()['likelihood']
        if self.shared16_likelihood:
            self.policy=dict(self.policy,confidence='gain_noise',calibration='pilot_model',uncertainty='heldout_predictive')
            if options()['name']=='gain_noise':
                self.policy=dict(self.policy,calibration='none',uncertainty='pooled')
        self._causal_phase_tracker=None
        self.channel_variance=np.zeros(52)
        if self.policy['uncertainty']=='heldout_predictive':
            from ai.common.neural_likelihood import holdout_channel_variance
            self.channel_variance=holdout_channel_variance(raw_ltf,self.raw_noise,projection_taps)

    def phase(self,raw,index,*,gain=None):
        from ai.common.causal_phase import PhaseTracker
        if self._causal_phase_tracker is None:
            self._causal_phase_tracker=PhaseTracker(self.inverse,self.channel,self.raw_noise,gain)
        return self._causal_phase_tracker.correction(raw,index)

    def metrics(self,equalized_52,raw_symbol,polarity_index,n_bpsc,*,neural_evidence=None):
        from python_rx.phy import soft_demap
        raw=np.asarray(raw_symbol,complex)
        expected=pilot_base_signs*PN_SEQUENCE[polarity_index%len(PN_SEQUENCE)]
        base=raw*self.inverse
        from ai.common.pilot_phase import correction
        from ai.common.causal_phase import enabled
        phase=(self.phase(raw,polarity_index,gain=getattr(self,'phase_gain',None)) if enabled() else correction(base[pilot_idx_64],expected,inverse=self.inverse[pilot_idx_64],gain=getattr(self,'phase_gain',None)))
        pilot_error=raw[pilot_idx_64]*phase-self.channel[pilot_idx_64]*expected
        variance=max(self.raw_noise,float(np.mean(abs(pilot_error)**2)))
        eq_noise=np.maximum(variance*abs(self.inverse[seq_mask])**2,self.noise_floor*1e-6)
        gain=self.gain
        if (neural_evidence is not None or self.shared16_likelihood) and (self.policy['calibration']!='none' or self.policy['uncertainty']!='pooled'):
            from ai.common.data_io import pilot_idx_52
            from ai.common.neural_likelihood import calibrate
            prior_output=base[seq_mask]*phase
            prior_model=post_model=np.ones(52,complex)
            prior_parameter=post_parameter=np.zeros(52)
            if neural_evidence is not None:
                prior_output=neural_evidence['prior_output']
                prior_model=neural_evidence['prior_gain']
                post_model=neural_evidence['post_gain']
                prior_parameter=neural_evidence['prior_variance']
                post_parameter=neural_evidence['post_variance']
            linear_noise=self.raw_noise*abs(self.inverse[seq_mask])**2
            channel_error=self.channel_variance*abs(self.inverse[seq_mask])**2
            known_variance=linear_noise+channel_error+prior_parameter
            gain_variance=0.
            if self.policy['calibration']=='pilot_model':
                coefficient,gain_variance,residual_variance=calibrate(prior_output,self.gain*prior_model,
                    np.maximum(known_variance,self.noise_floor*1e-6),expected)
                gain=coefficient*self.gain*post_model
            else:
                residual_variance=float(np.mean(abs(prior_output[pilot_idx_52]-self.gain[pilot_idx_52]*expected)**2))
            if self.policy['uncertainty']=='heldout_predictive':
                excess=max(0.,residual_variance-float(np.mean(known_variance[pilot_idx_52])))
                # SGD has no posterior covariance: its prequential residual
                # floor supplies model uncertainty. No Bayesian mean update
                # is added to SGD, and the same pilot calibration is used.
                eq_noise=linear_noise+channel_error+excess+post_parameter
            eq_noise=np.maximum(eq_noise+gain_variance*abs(self.gain*post_model)**2,self.noise_floor*1e-6)
        bits=soft_demap(np.asarray(equalized_52)[data_idx_52],n_bpsc,
                        gain=gain[data_idx_52],variance=eq_noise[data_idx_52])
        # Bounded confidence protects the Gaussian approximation from isolated
        # unmodelled interference/distortion; applied equally to all lanes.
        return np.clip(bits,-64.,64.)


def ls_confidence(raw_packet,n_bpsc=6):
    from python_rx.phy import channel_estimate,ACTIVE
    from ai.common.ls_baseline import ls_estimate_H
    h=ls_estimate_H(raw_packet[0],raw_packet[1])
    from ai.common.ls_baseline import ls_mmse_inverse
    inv,_=ls_mmse_inverse(raw_packet,h)
    context=DataConfidence(raw_packet[:2],h[seq_mask],inv,n_bpsc=n_bpsc)
    context.phase_gain=(h*inv)[pilot_idx_64]
    return context


def soft_metrics(z_hat,raw_symbol,polarity_index,n_bpsc,context=None,*,neural_evidence=None):
    from python_rx.phy import soft_demap
    z=np.asarray(z_hat)
    if z.shape==(2,52):z=z[0]+1j*z[1]
    return (context.metrics(z,raw_symbol,polarity_index,n_bpsc,neural_evidence=neural_evidence) if context is not None
            else soft_demap(z[data_idx_52],n_bpsc))
