"""Retain complete fading windows at measured SNR; never retake based on BER."""
import math
from python_rx.snr_measurement import from_legacy_db,DEFINITION


def accept_measured_window(point,target,required=100,tolerance=.5):
    measured=point.get('measured_snr_db')
    if measured is None or not math.isfinite(float(measured)):
        raise ValueError('No finite independently measured SNR for this window')
    if int(point.get('samples_used',0))!=required:
        raise ValueError('Window does not contain exactly the requested packet count')
    samples=point.get('matched_block_samples',[])
    if len(samples)!=required or len({s['receiver_packet_id'] for s in samples})!=required:
        raise ValueError('Window has missing or duplicate paired packets')
    slots=point.get('tx_slot_measurement') or {}
    opportunities=slots.get('opportunities')
    if (not slots.get('valid') or not isinstance(opportunities,int) or opportunities<required
            or slots.get('paired_packets')!=required
            or slots.get('paired_sample_gaps')!=opportunities-required):
        raise ValueError('RF opportunity count is not certified for this complete window')
    error=abs(float(measured)-float(target))
    return dict(point,snr_error_db=error,snr_within_tolerance=error<=tolerance,
        snr_acceptance='complete_window_at_measured_snr',snr_limited_by_clean_link=False,
        snr_target_drift_reported=error>tolerance)


def report_metadata():
    return dict(measurement_revision='soft_compare_v4_linear_snr',snr_definition=DEFINITION,
        snr_control_definition='active_carrier_Es_N0_dB',snr_display_packets=10,
        snr_point_aggregation='ratio_of_linear_power_sums_over_selected_packets',
        lsig_packet_policy='branch_erasure',data_decoder='soft_viterbi',host_lsig_decoder='weighted_soft_viterbi',arm_lsig_decoder='matched_filter_soft_viterbi',
        end_bler_metric='any_selected_BLER_strictly_above_0.30_and_both_CNN_lanes_at_least_0.10',
        fixed_channel_across_points=False,channel_evolution_alpha=None,
        noise_seed_strategy='seed_and_absolute_ADC_sample_index',
        fading_evolution='physical_time_Bell_spectrum; packet-sampled desired-link FIR',
        channel_application_order=['physical_RF_ADC','ARM_physical_LSIG_gate','host_desired_TGn_and_optional_legacy_stress',
            'host_virtual_AP_sum_80MSps_if_enabled','host_IQ_AWGN','host_shared_RX_compression_if_enabled',
            'host_receiver_filter_decimation_if_enabled','host_common_sync_CFO_FFT','independent_soft_LS_BONG_SGD'],
        snr_acceptance='all_complete_certified_windows_at_measured_SNR_no_BER_based_retake',
        hardware_comparison=dict(target='Samsung Galaxy S25',status='unavailable_no_matched_published_PHY_curve_found',
            s25_equalizer='undisclosed; do not label MMSE without evidence',s25_soft_viterbi='unverified',
            nss=1,required_receive_chains=1,phy='legacy_OFDM_BCC',channel_width_mhz=20))
