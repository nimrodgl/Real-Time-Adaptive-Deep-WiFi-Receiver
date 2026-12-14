"""Experimental pilot-only waveform inverse, frozen from saved-RF development."""
WAVEFORM_PROTOCOL = dict(version="waveform_v3_fast_guarded", data_modulation="qam16_1_2",
    bong_prior_std=1., sgd_learning_rate=1e-5, packet_retention=.995,
    model_variance=.0025, correction_clip=.18, complex_coefficients=4,
    max_symbol_rms_ratio=16., max_information_condition=1e10, max_pilot_prediction_norm=1e3,
    covariance_update="persistent_square_root_one_cholesky", config_revision="packet_boundary_only",
    input_gate="symbol_energy_vs_256_times_ltf_energy",
    condition_gate="trace_upper_bound_then_exceptional_eigenvalue_check",
    targets="known_current_pilots_only", header="existing_receiver_policy_unchanged",
    model="cubic_delays_0_1_2_and_instantaneous_fifth_with_ltf_imprint")

import numpy as np
from ai.common.data_io import seq_mask
from ai.common.receiver_refinement import settings

SIX_TAP_WAVEFORM_PROTOCOL = dict(WAVEFORM_PROTOCOL,
    version="six_tap_waveform_v4", data_modulation="bpsk_1_2,qpsk_1_2,qam16_1_2",
    ltf="two repetitions, 52 known carriers, six taps at peak offsets -2..3",
    psk_regularizer=.04, qam16_regularizer="repeated_LTF_noise",
    correction_radius_floor="PSK:1; 16-QAM:1/sqrt(10)",
    header="separately configured weighted-soft L-SIG; no waveform correction on header",
    diagnostic_control="ltf_only: six-tap inverse plus current-pilot CPE, no waveform correction",
    state_scope="private per modulation and optimizer; retained across DATA and packets")


class SavedWaveformHead:
    def __init__(self, optimizer, *, prior_std=.1, learning_rate=.01, retention=.995):
        self.optimizer=optimizer
        self.prior_std=prior_std
        self.learning_rate=learning_rate
        self.retention=retention
        self.reset()

    def reset(self):
        self.theta=np.zeros(4,dtype=complex)
        self.covariance_root=np.eye(4,dtype=complex)*self.prior_std
        self.reference_rms=None
        self.last_step_accepted=False
        self.last_rejection=None
        self.condition_slow_paths=0

    @property
    def covariance(self):
        """Materialize only for packet-boundary checks and diagnostics."""
        return self.covariance_root@self.covariance_root.conj().T

    def start_packet(self, reference_rms, *, retention=None):
        if not np.isfinite(reference_rms) or reference_rms<=0:
            raise ValueError('Invalid waveform reference RMS')
        if self.reference_rms is not None:
            with np.errstate(over='ignore',invalid='ignore'):
                ratio=np.float64(reference_rms)/self.reference_rms
                coordinate=ratio**np.array([2,2,2,4])
                self.theta*=coordinate
                self.covariance_root*=coordinate[:,None]
        self.reference_rms=reference_rms
        retention=self.retention if retention is None else retention
        if not np.isfinite(retention) or not 0<retention<=1:raise ValueError('Invalid covariance retention')
        if self.optimizer=='bong':self.covariance_root/=np.sqrt(retention)
        # Full verification is amortized over the packet, rather than repeated
        # before and after every DATA-symbol update.
        reset=False
        try:
            if not (np.all(np.isfinite(self.theta)) and np.all(np.isfinite(self.covariance_root))):
                raise np.linalg.LinAlgError('nonfinite packet state')
            if self.optimizer=='bong':np.linalg.cholesky(self.covariance)
        except np.linalg.LinAlgError:
            self.reset()
            self.reference_rms=reference_rms
            reset=True
        return reset

    def step(self,x,target,weights,*,commit=True):
        """One pilot update, committed only after numerical and loss checks."""
        if commit:
            self.last_step_accepted=False
            self.last_rejection=None
        def reject(reason):
            if commit:self.last_rejection=reason
            return self.theta.copy()
        if not all(np.all(np.isfinite(v)) for v in (x,target,weights,self.theta,self.covariance_root)):
            return reject('nonfinite_update')
        if np.any(weights<0) or not float(weights.sum())>0:
            return reject('invalid_weights')
        residual=target-x@self.theta
        old_loss=float(np.sum(weights*abs(residual)**2))
        if not np.isfinite(old_loss):return reject('nonfinite_loss')
        root=self.covariance_root
        if self.optimizer=='bong':
            # P=B B^H. B need not be triangular: its unitary orientation does
            # not change the posterior. Carry it forward instead of rebuilding
            # P and factoring it again on every symbol.
            try:
                prior=self.covariance_root
                design=np.sqrt(weights)[:,None]*(x@prior)
                information=np.eye(4)+design.conj().T@design
                # A=I+Z^H Z has lambda_min>=1, so cond_2(A)<=1+||Z||_F^2.
                # Ordinary observations therefore need no eigendecomposition.
                bound=1.+float(np.vdot(design,design).real)
                if not np.isfinite(bound):return reject('nonfinite_information')
                if bound>1e10:
                    if commit:self.condition_slow_paths+=1
                    eigenvalues=np.linalg.eigvalsh(information)
                    if (not np.all(np.isfinite(eigenvalues)) or eigenvalues[0]<=0
                            or eigenvalues[-1]/eigenvalues[0]>1e10):
                        return reject('ill_conditioned_information')
                factor=np.linalg.cholesky(information)
                root=np.linalg.solve(factor,prior.conj().T).conj().T
                candidate=self.theta+root@(root.conj().T@(x.conj().T@(weights*residual)))
            except np.linalg.LinAlgError:
                return reject('invalid_covariance')
        else:
            candidate=self.theta+2*self.learning_rate*(x.conj().T@(weights*residual))/float(weights.sum())
        delta=candidate-self.theta
        for exponent in range(8):
            trial=self.theta+(.5**exponent)*delta
            loss=float(np.sum(weights*abs(target-x@trial)**2))
            if np.all(np.isfinite(trial)) and np.isfinite(loss) and loss<=old_loss+1e-12:
                if commit:
                    self.theta=trial
                    self.covariance_root=root
                    self.last_step_accepted=True
                return trial
        return reject('pilot_loss_increased')

    @staticmethod
    def apply(base,features,theta,*,clip_fraction=.18):
        correction=features@theta
        limit=clip_fraction*np.maximum(abs(base),1/np.sqrt(10))
        correction*=np.minimum(1,limit/np.maximum(abs(correction),1e-12))
        output=base+correction
        if not np.all(np.isfinite(output[seq_mask])):raise FloatingPointError('Non-finite waveform output')
        return output


def waveform_basis(symbol, reference_rms):
    """FFT-shifted basis from received time samples, never transmitted DATA."""
    time = np.fft.ifft(np.fft.ifftshift(np.asarray(symbol, dtype=complex)))
    time = time / reference_rms
    radius2 = abs(time) ** 2
    cubic = time * radius2
    branches = np.stack((cubic, np.roll(cubic, 1), np.roll(cubic, 2), time * radius2 ** 2), axis=1)
    # Fixed feature scales, not fitted using evaluation DATA targets.
    branches /= np.asarray([4., 4., 4., 24.])
    return np.fft.fftshift(np.fft.fft(branches, axis=0), axes=0) * reference_rms


class WaveformFrontend:
    def start_packet(self, raw_ltf, equalized_ltf):
        """Consume only two current LTF repetitions; means persist across packets."""
        raw = np.asarray(raw_ltf, dtype=complex)
        equalized = np.asarray(equalized_ltf, dtype=complex)
        if raw.shape != (2, 64) or equalized.shape != (2, 64):
            raise ValueError('Exactly two LTF repetitions are required')
        average = raw.mean(axis=0)
        self.inverse = np.zeros(64, dtype=complex)
        valid = seq_mask & (abs(average) > 1e-10)
        self.inverse[valid] = equalized.mean(axis=0)[valid] / average[valid]
        time = np.fft.ifft(np.fft.ifftshift(raw, axes=1), axis=1)
        self.reference_rms = max(float(np.sqrt(np.mean(abs(time) ** 2))), 1e-9)
        self.reference_fft_energy = max(float(np.vdot(raw,raw).real)*.5,4096e-18)
        self.input_energy_limit = 256.*self.reference_fft_energy
        reference = np.mean([waveform_basis(row, self.reference_rms) for row in raw], axis=0)
        self.imprint = np.zeros((64, 4), dtype=complex)
        self.imprint[valid] = reference[valid] / average[valid, None]
        # Complex observation variance in equalized-carrier units; repeated
        # LTFs estimate AWGN, not the signal-correlated nonlinear component.
        noise = .5 * abs(raw[0] - raw[1]) ** 2 * abs(self.inverse) ** 2
        floor = max(float(np.median(noise[seq_mask])) * .1, 1e-5)
        self.noise = np.maximum(noise, floor)

    def features(self, symbol):
        raw = np.asarray(symbol, dtype=complex)
        return (waveform_basis(raw, self.reference_rms) - raw[:, None] * self.imprint) * self.inverse[:, None]


class ConstantEnvelopeWaveformHead(SavedWaveformHead):
    @staticmethod
    def apply(base, features, theta):
        correction=features@theta
        limit=.18*np.maximum(abs(base),1.)
        correction*=np.minimum(1,limit/np.maximum(abs(correction),1e-12))
        output=base+correction
        if not np.all(np.isfinite(output[seq_mask])):
            raise FloatingPointError('Non-finite PSK waveform output')
        return output


class WaveformPilotReceiver:
    """Pilot waveform correction; L-SIG is handled by the existing receiver."""
    def __init__(self, bits_per_symbol=4, *, short_delay=False):
        if bits_per_symbol not in (1,2,4,6):
            raise ValueError('Waveform receiver supports BPSK, QPSK, 16-QAM and trial 64-QAM')
        self.bits_per_symbol=bits_per_symbol
        self.short_delay=short_delay
        self.frontend = WaveformFrontend()
        self.packet_diagnostics = {}
        self._previous_channel=None
        head_class=ConstantEnvelopeWaveformHead if bits_per_symbol in (1,2) else SavedWaveformHead
        self.heads = {
            'bong': head_class('bong', prior_std=1., retention=.995),
            'sgd': head_class('sgd', prior_std=1. if short_delay else .1,
                              learning_rate=1e-5, retention=.995),
        }

    def reset(self):
        for head in self.heads.values():
            head.reset()
        self._previous_channel=None
        self._pilot_innovation_ewma=1.

    def start_packet(self, raw_packet, *, observation=None, channel_estimate=None, optimizers=None):
        from ai.online.lean_ltf_observer import equalize_packet, observe_packet, project_bpsk_short_delay, data_channel_taps
        self.packet_diagnostics = {}
        policy=settings() if self.bits_per_symbol==6 else dict(tracking='fixed',inverse_cap=3.,residual_clip=.18)
        from ai.common.bong16_options import options
        self.policy16=options() if self.bits_per_symbol==4 else dict(likelihood=False,tracking=False,shrink=False)
        if self.bits_per_symbol==4:self.heads['sgd'].learning_rate=self.policy16['sgd_learning_rate']
        if self.bits_per_symbol==6:
            import os
            value=float(os.environ.get('WIFI_64QAM_SGD_LR','1e-5'))
            if not np.isfinite(value) or not 1e-8<=value<=.1:raise ValueError('Invalid 64-QAM SGD step size')
            self.heads['sgd'].learning_rate=value
        self.likelihood_enabled=self.bits_per_symbol==6 and (policy['calibration']!='none' or policy['uncertainty']!='pooled')
        self.likelihood_enabled=self.likelihood_enabled or (self.policy16['likelihood'] and self.policy16.get('neural_likelihood',True))
        self.likelihood_evidence={}
        self.data_taps=data_channel_taps(self.bits_per_symbol) if self.short_delay else 0
        if self.short_delay:
            observation=observe_packet(raw_packet) if observation is None else observation
            if channel_estimate is None:
                channel_estimate=(.5*(observation.h0+observation.h1) if self.data_taps==0 else
                    project_bpsk_short_delay(observation, n_taps=self.data_taps))
        if self.bits_per_symbol in (4,6):
            from ai.common.pilot_phase import phase_aware_ltf
            forward=np.ones(64,complex)
            forward[seq_mask]=channel_estimate if channel_estimate is not None else .5*(observation.h0+observation.h1)
            channel_estimate=phase_aware_ltf(forward)[seq_mask]
        eq = equalize_packet(raw_packet[:2], self.bits_per_symbol,
                            observation=observation, channel_estimate=channel_estimate,
                            inverse_cap=policy['inverse_cap'])
        self.frontend.start_packet(raw_packet[:2], eq[:2])
        observation=observe_packet(raw_packet) if observation is None else observation
        channel=np.asarray(channel_estimate if channel_estimate is not None else .5*(observation.h0+observation.h1))
        self.frontend.channel=channel
        self.clip_fraction=policy['residual_clip']
        innovation=0.
        if self._previous_channel is not None:
            old=self._previous_channel
            alignment=np.vdot(old,channel)/max(float(np.vdot(old,old).real),1e-20)
            power=max(float(np.mean(abs(channel)**2)),1e-20)
            noise=float(.5*np.mean(abs(observation.h0-observation.h1)**2))
            innovation=float(np.clip(np.mean(abs(channel-alignment*old)**2)/power-2*noise/power,0,1))
        self._previous_channel=channel.copy()
        retention=max(.5,.995/(1+2*innovation)) if policy['tracking']=='ltf_adaptive' else .995
        if self.policy16['tracking']:
            normalized=getattr(self,'_pilot_innovation_ewma',1.)
            retention=max(.8,.995/(1+.05*max(0.,normalized-1.)))
        import os
        override=os.environ.get('WIFI_LTF_ASSISTED_RETENTION')
        if os.environ.get('WIFI_LTF_ASSISTED')=='1' and override:
            retention=float(override)
            if not np.isfinite(retention) or not 0<retention<=1:raise ValueError('Invalid LTF-assisted retention')
        inverse_clipped=int(np.sum(abs(self.frontend.inverse[seq_mask])*np.sqrt(np.mean(abs(channel)**2))>=policy['inverse_cap']*(1-1e-7)))
        active=tuple(self.heads) if optimizers is None else tuple(optimizers)
        if not active or any(name not in self.heads for name in active):raise ValueError('Invalid active optimizers')
        for optimizer in active:
            head=self.heads[optimizer]
            reset=head.start_packet(self.frontend.reference_rms,retention=retention if optimizer=='bong' else None)
            self.packet_diagnostics[optimizer]=dict(rejected_symbols=0,state_resets=int(reset),
                max_input_energy_ratio=0.,condition_slow_paths=0,reasons={},
                ltf_innovation=innovation,covariance_retention=retention if optimizer=='bong' else None,
                inverse_clipped_carriers=inverse_clipped,inverse_carriers=52,
                correction_clipped_carriers=0,correction_carriers=0,correction_removed_energy=0.)
        import os
        if self.bits_per_symbol in (4,6) and os.environ.get('WIFI_LTF_ASSISTED')=='1':
            from ai.common.ltf_assisted import train
            elapsed=train(self,raw_packet[:2],active)
            for optimizer in active:self.packet_diagnostics[optimizer]['ltf_supervision_ms']=elapsed

    def update_then_equalize(self, symbol, polarity_index, optimizer):
        import time
        from ai.common.data_io import pilot_idx_64, pilot_base_signs, PN_SEQUENCE
        from ai.online.pilot_regression_bong import PilotBongResult
        started = time.perf_counter()
        head = self.heads[optimizer]
        raw=np.asarray(symbol)
        energy=float(np.vdot(raw,raw).real)
        finite_energy=bool(np.isfinite(energy))
        rejected=(not finite_energy or energy>self.frontend.input_energy_limit)
        safe_raw=raw if finite_energy else np.where(np.isfinite(raw),raw,0.)
        base=safe_raw*self.frontend.inverse
        expected=pilot_base_signs*PN_SEQUENCE[polarity_index % len(PN_SEQUENCE)]
        from ai.common.pilot_phase import correction
        from ai.common.causal_phase import enabled
        phase=(self._gain_context.phase(safe_raw,polarity_index) if enabled() else correction(base[pilot_idx_64],expected,inverse=self.frontend.inverse[pilot_idx_64]))
        base=base*phase
        target=expected-base[pilot_idx_64]
        variance=self.frontend.noise[pilot_idx_64]+.0025
        weights=np.minimum(1,3*np.sqrt(variance)/np.maximum(abs(target),1e-12))/variance
        before=after=np.zeros(4,dtype=complex)
        diagnostic=self.packet_diagnostics[optimizer]
        if finite_energy:
            diagnostic['max_input_energy_ratio']=max(diagnostic['max_input_energy_ratio'],energy/self.frontend.reference_fft_energy)
        if rejected:
            # Never construct cubic/fifth-order features from invalid input.
            # Keep this symbol in the packet and score it normally; only its
            # adaptation is vetoed, identically for BONG and matched SGD.
            head.last_step_accepted=False
            head.last_rejection='input_outlier'
            output=base[seq_mask]
            trained=time.perf_counter()
        else:
            features=self.frontend.features(raw)*phase
            x=features[pilot_idx_64]
            before=x@head.theta
            invalid_state=(not np.all(np.isfinite(before)) or np.linalg.norm(before)>1e3)
            if optimizer=='bong' and not np.all(np.isfinite(head.covariance_root)):
                invalid_state=True
            if invalid_state:
                head.reset()
                head.start_packet(self.frontend.reference_rms)
                diagnostic['state_resets']+=1
                before=x@head.theta
            if self.policy16['tracking'] and optimizer=='bong':
                predictive=np.sum(abs(x@head.covariance_root)**2,axis=1)
                normalized=float(np.mean(abs(target-before)**2/np.maximum(variance+predictive,1e-12)))
                old=getattr(self,'_pilot_innovation_ewma',1.)
                self._pilot_innovation_ewma=.95*old+.05*float(np.clip(normalized,0,25))
            if self.likelihood_enabled:
                from ai.common.neural_likelihood import linearized_gain,prediction_variance
                prior_output=head.apply(base,features,head.theta,clip_fraction=self.clip_fraction)[seq_mask]
                prior_gain=linearized_gain(self.frontend,raw,features,head.theta,base,self.clip_fraction)
                prior_variance=prediction_variance(features,head.covariance_root if optimizer=='bong' and self.policy16.get('posterior',True) else None)
            slow_paths=head.condition_slow_paths
            head.step(x,target,weights)
            diagnostic['condition_slow_paths']+=head.condition_slow_paths-slow_paths
            after=x@head.theta
            trained=time.perf_counter()
            if self.bits_per_symbol==6 or self.likelihood_enabled or self.policy16['shrink']:
                proposal=features@head.theta
                limit=self.clip_fraction*np.maximum(abs(base),1/np.sqrt(10))
                diagnostic['correction_clipped_carriers']+=int(np.sum(abs(proposal[seq_mask])>limit[seq_mask]))
                diagnostic['correction_carriers']+=52
                diagnostic['correction_removed_energy']+=float(np.sum(np.maximum(abs(proposal[seq_mask])-limit[seq_mask],0)**2))
                output=head.apply(base,features,head.theta,clip_fraction=self.clip_fraction)[seq_mask]
                shrink=np.ones(52)
                if self.policy16['shrink']:
                    if optimizer=='bong':
                        from ai.common.neural_likelihood import prediction_variance
                        uncertainty=prediction_variance(features,head.covariance_root)
                    else:
                        excess=max(0.,float(np.mean(abs(target-before)**2))-float(np.mean(variance)))
                        energy=np.sum(abs(features[seq_mask])**2,axis=1)
                        uncertainty=excess*energy/max(float(np.mean(np.sum(abs(x)**2,axis=1))),1e-12)
                    correction=output-base[seq_mask]
                    shrink=abs(correction)**2/(abs(correction)**2+uncertainty+1e-12)
                    output=base[seq_mask]+shrink*correction
                if self.likelihood_enabled:
                    self.likelihood_evidence[optimizer]=dict(prior_output=prior_output,prior_gain=prior_gain,
                        post_gain=1+shrink*(linearized_gain(self.frontend,raw,features,head.theta,base,self.clip_fraction)-1),
                        prior_variance=prior_variance,
                        post_variance=shrink**2*prediction_variance(features,head.covariance_root if optimizer=='bong' and self.policy16.get('posterior',True) else None))
            else:output=head.apply(base,features,head.theta)[seq_mask]
        if not head.last_step_accepted:
            diagnostic['rejected_symbols']+=1
            reason=head.last_rejection or 'unknown'
            diagnostic['reasons'][reason]=diagnostic['reasons'].get(reason,0)+1
        ended = time.perf_counter()
        zeros = np.zeros(52)
        return PilotBongResult(
            equalized_52=np.stack((output.real, output.imag)),
            target_cpe_sco=np.zeros(2), predicted_cpe_sco=np.zeros(2),
            pilot_fit_rmse_rad=float(np.sqrt(np.mean(np.angle(base[pilot_idx_64]*expected)**2))),
            pilot_confidence=float(abs(np.mean(base[pilot_idx_64]*expected))/max(float(np.mean(abs(base[pilot_idx_64]))),1e-12)),
            residual_gate=0. if rejected else 1., temporal_alpha=1.,
            despread_pilots=base[pilot_idx_64]*expected,
            expanded_phase_52=zeros, expanded_log_gain_52=zeros.copy(),
            phase_strength=0., amplitude_strength=0.,
            update_ms=(ended-started)*1000, training_ms=(trained-started)*1000,
            inference_ms=(ended-trained)*1000, optimizer=optimizer,
            residual_training_target=target,
            residual_prediction_before=before, residual_prediction_after=after,
            residual_loss_before=float(np.sum(weights*abs(target-before)**2)),
            residual_loss_after=float(np.sum(weights*abs(target-after)**2)),
            optimizer_step_accepted=head.last_step_accepted,
        )
