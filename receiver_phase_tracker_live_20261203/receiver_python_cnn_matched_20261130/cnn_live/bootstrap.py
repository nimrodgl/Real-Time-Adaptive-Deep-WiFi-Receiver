# SPDX-License-Identifier: MIT
from pathlib import Path
import numpy as np
from . import fast_gain,pipeline
from .combined_model import attach as attach_combined
from .threshold_model import attach as attach_threshold
from .compact_model import attach as attach_compact
from .architecture import describe
from .transport import validate_windows
from .matched_head import install as install_optimizer
CHECKPOINT=Path(__file__).with_name('cnn_features.npz')
def install(bridge,bits):
    if getattr(bridge,'_cnn_live_installed',False):
        if bridge._cnn_live_bits!=bits:raise RuntimeError('Start a new session when changing CNN modulation')
        return
    architecture=attach_compact if bits in (1,2) else (attach_combined if bits==4 else attach_threshold)
    receiver=bridge._waveform_receivers[bits]
    fast_gain.install_direct_front(receiver);head=architecture(receiver,CHECKPOINT)
    install_optimizer(head,getattr(bridge,'_matched_optimizer','bong'))
    from contracts.receiver_policy import apply_gui_step
    apply_gui_step(head,bits)
    fast_gain.install_direct_cnn(receiver)
    pipeline.install_cache(receiver,fused=True);pipeline.attach(bridge,receiver,cached=True,single=True)
    if bits in (1,2):
        from .optimized_likelihood import install as install_fast_likelihood
        install_fast_likelihood(receiver)
    bridge._cnn_live_bits=bits
    bridge._cnn_live_installed=True
def prepare_bridge(bridge,iq,encoding):
    bits={0:1,2:2,4:4,6:6}.get(int(encoding))
    if bits is None:raise ValueError('Unsupported modulation/coding rate')
    install(bridge,bits);receiver=bridge._waveform_receivers[bits]
    receiver._packet_iq=validate_windows(iq);receiver._benchmark_score=True
    receiver._packet_joint_calls_start=receiver.heads['bong'].total_joint_calls
    return receiver
def receipt(receiver):
    head=receiver.heads['bong']
    assert len(head.state)==describe(receiver.bits_per_symbol)['adaptive_real_parameters']
    diagnostic=receiver.packet_diagnostics.get('bong',{})
    return dict(**describe(receiver.bits_per_symbol),
        optimizer=head.matched_optimizer,
        LTF_conditioning='phase_aware_8_sample_three_bin' if receiver.bits_per_symbol in (4,6) else 'six_delay_projection',
        pilot_CPE='inverse_noise_weighted_four_pilot_CPE_v1',
        CPE_tracker=('causal_two_state_CPE_frequency_v1' if __import__('ai.common.causal_phase',fromlist=['enabled']).enabled() else 'baseline'),
        CPE_measurements=len(receiver._gain_context._causal_phase_tracker.cache) if receiver._gain_context._causal_phase_tracker is not None else 0,
        DATA_soft_metrics='gain_noise_weighted_common_soft_viterbi',
        learning_rate=head.learning_rate if head.matched_optimizer=='sgd' else None,
        IQ_source='actual_post_channel_CFO_corrected_CP_removed_shared_buffer',IFFT_reconstruction=False,
        decoder='common_'+__import__('cnn_live.native',fromlist=['BACKEND']).BACKEND+'_soft_viterbi',single_demapper_reuses=receiver._single_reuses,
        data_symbols=len(receiver._gain_soft),updates=head.steps,
        packet_updates=head.total_joint_calls-receiver._packet_joint_calls_start,
        update_counter_version='monotonic_joint_calls_v2',
        updates_since_last_reset=head.packet_steps,
        rejected_symbols=diagnostic.get('rejected_symbols',0),state_resets=diagnostic.get('state_resets',0),
        rejection_reasons=diagnostic.get('reasons',{}),accepted=head.accepted,
        demapper='common_gain_calibration_without_posterior_variance')
def release_views(receiver):
    receiver._packet_iq=None;receiver._current_iq=None
    net=receiver._reliability_net;net.raw=None
