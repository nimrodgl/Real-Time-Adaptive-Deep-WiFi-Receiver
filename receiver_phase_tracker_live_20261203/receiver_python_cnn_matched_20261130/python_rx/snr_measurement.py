"""Common receiver-independent LTF powers; legacy and conventional scales stay explicit."""
import math
from collections import deque
import numpy as np
from python_rx.phy import ACTIVE

DEFINITION=dict(version='ltf_powers_v2',fft_size=64,active_carriers=52,bandwidth_hz=20_000_000,
    primary='active_carrier_Es_N0_dB',noise='mean(abs(Y1-Y2)^2)/2',
    signal='mean(abs((Y1+Y2)/2)^2)-noise/2',
    aggregation='ratio of summed linear signal and noise powers across the selected packets',
    aggregation_revision='finite_signed_powers_v3',
    nonpositive_packet_signal='retain signed estimate in completed-window power sums; require positive finite pooled signal and noise',
    assumptions='Quasi-static channel between LTF repetitions; independent zero-mean noise. Interference/nonlinearity may violate this; not handset RSSI SNR.')


def from_legacy_db(db):
    if db is None or not math.isfinite(float(db)) or float(db)<=0:return None
    # gamma=(R-1)/2; stable for R near one and for large dB.
    a=float(db)*math.log(10)/10
    return float(db)-10*math.log10(2)+10/math.log(10)*math.log(-math.expm1(-a))


def measure(raw):
    values=np.asarray(raw,complex)
    if values.ndim!=2 or values.shape[0]<2 or values.shape[1]!=64 or not np.isfinite(values[:2]).all():
        raise ValueError('Two finite 64-carrier LTF FFTs are required')
    a,b=values[:2,ACTIVE]
    noise=float(np.mean(abs(a-b)**2)/2)
    average=float(np.mean(abs((a+b)/2)**2))
    signal=average-noise/2
    legacy=10*math.log10(2*average/noise) if noise>0 and average>0 else None
    esn0=10*math.log10(signal/noise) if noise>0 and signal>0 else None
    return dict(definition='ltf_powers_v2',signal_power=signal,noise_power=noise,
        active_esn0_db=esn0,legacy_repeated_ltf_db=legacy,
        full_20mhz_snr_db=esn0+10*math.log10(52/64) if esn0 is not None else None,
        valid=esn0 is not None)


def aggregate(records):
    records=list(records)
    # A noise-corrected single-packet signal estimate can be negative in a
    # fade. Its logarithm is unavailable, but its finite linear powers remain
    # usable. Dropping/clamping it would bias a selected fading window upward.
    def usable(r):
        try:
            return (math.isfinite(r['signal_power']) and math.isfinite(r['noise_power'])
                    and r['noise_power']>=0)
        except (KeyError,TypeError,ValueError):
            return False
    valid=[r for r in records if usable(r)]
    signal=sum(r['signal_power'] for r in valid);noise=sum(r['noise_power'] for r in valid)
    complete=bool(records) and len(valid)==len(records)
    db=(10*(math.log10(signal)-math.log10(noise)) if complete
        and math.isfinite(signal) and math.isfinite(noise) and noise>0 and signal>0 else None)
    return dict(active_esn0_db=db,full_20mhz_snr_db=db+10*math.log10(52/64) if db is not None else None,
        packets=len(records),valid_packets=len(valid),invalid_packets=len(records)-len(valid),
        nonpositive_signal_packets=sum(r['signal_power']<=0 for r in valid),
        instantaneous_invalid_packets=sum(not r.get('valid',False) for r in records),
        signal_power_sum=signal,noise_power_sum=noise)


class DisplaySNR:
    """Ten-packet display/control pool; completed points use their own set."""
    def __init__(self):
        self.records=deque(maxlen=10)
        self.context=None
        self.latest=None

    def update(self, record, context):
        if context!=self.context:
            self.records.clear()
            self.context=context
        self.latest=record
        # An invalid packet breaks the consecutive window; do not show stale SNR.
        if not record.get('valid'):
            self.records.clear()
        else:
            self.records.append(record)

    def snapshot(self):
        summary=aggregate(self.records)
        latest=self.latest or {}
        return dict(instantaneous_active_esn0_db=latest.get('active_esn0_db'),
            instantaneous_full_20mhz_snr_db=latest.get('full_20mhz_snr_db'),
            smoothed_active_esn0_db=summary['active_esn0_db'],
            smoothed_full_20mhz_snr_db=summary['full_20mhz_snr_db'],
            packets=summary['valid_packets'],window_packets=self.records.maxlen,
            aggregation='ratio_of_linear_power_sums',display_only=False,
            scope='live_display_and_tuning; never_completed_sweep_points',
            stf=latest.get('stf_diagnostics'))


def selected_packet_snr(records, ids):
    """Pool all selected signed powers; missing/nonfinite measurements fail closed."""
    ids=list(ids)
    if len(ids)!=len(set(ids)):
        raise ValueError('Duplicate packet in preamble SNR point')
    summary=aggregate(records.get(pid, {'valid': False}) for pid in ids)
    if not ids or summary['invalid_packets']:
        summary['active_esn0_db']=None
        summary['full_20mhz_snr_db']=None
    return summary


def stf_diagnostics(corrected_iq, ltf_start):
    """Settled STF repetitions, excluding the first 3.2 us and its boundaries.

    LTF useful symbol starts 192 samples after STF start at 20 MS/s.
    The residual measures repeatability, not all distortion or calibrated SINR.
    """
    start=int(ltf_start)-192
    lo=start+64;hi=start+144
    x=np.asarray(corrected_iq,complex)
    if lo<0 or hi>len(x):
        return dict(valid=False,reason='insufficient_settled_STF_context')
    blocks=x[lo:hi].reshape(5,16)
    residual=float(np.sum(abs(blocks-blocks.mean(axis=0))**2)/(16*4))
    powers=np.mean(abs(blocks)**2,axis=1)
    mean=float(np.mean(powers))
    return dict(valid=True,repetitions=5,noise_power_time_domain=residual,
        repeat_power_relative_range=float(np.ptp(powers)/mean) if mean>0 else None,
        ltf_fusion_enabled=False,
        scope='repeatability_only; receive_filter_correlation_not_calibrated')
