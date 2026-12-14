"""Export matched 100-packet groups on a common linear-power SNR scale."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from python_rx.snr_measurement import measure,aggregate,DEFINITION
from python_rx.control_files import atomic_json


def export(run,output=None):
    run=Path(run);output=Path(output) if output else run/'comparison_measurements'
    output.mkdir(parents=True,exist_ok=True)
    evidence=json.loads((run/'synthetic_noise_evidence.json').read_text())
    config=json.loads((run/'run_config.json').read_text())['session_config']
    wanted={int(s['receiver_packet_id']) for point in evidence['points'] for s in point['matched_block_samples']}
    measurements={}
    # Recompute from the common FFTs, independent of decoder success and all equalizers.
    with (run/'ai_raw_packets.jsonl').open() as source:
        for line in source:
            r=json.loads(line);pid=int(r['packet_id'])
            if pid not in wanted:continue
            raw=np.asarray(r['raw_symbols'][:256],float).reshape(2,64,2)
            measurements[pid]=measure(raw[...,0]+1j*raw[...,1])
    rows=[]
    for point in evidence['points']:
        samples=point['matched_block_samples'];ids=[int(s['receiver_packet_id']) for s in samples]
        if len(ids)!=point['samples_used'] or len(set(ids))!=len(ids):raise ValueError('Duplicate/missing point identities')
        if any(pid not in measurements for pid in ids):raise ValueError('Missing raw FFT evidence for selected packets')
        snr=aggregate(measurements[pid] for pid in ids)
        corrected_control=evidence['scan'].get('snr_control_definition')=='active_carrier_Es_N0_dB'
        legacy_mean=float(np.mean([measurements[pid]['legacy_repeated_ltf_db'] for pid in ids]))
        slot=point.get('tx_slot_measurement') or {}
        row=dict(run=str(run.resolve()),modulation=config['modulation'],channel_seed=evidence['scan']['channel_seed'],
            requested_legacy_snr_db=None if corrected_control else point['target_snr_db'],
            requested_active_esn0_db=point['target_snr_db'] if corrected_control else None,
            legacy_mean_ltf_snr_db=legacy_mean,
            primary_active_esn0_db=snr['active_esn0_db'],full_20mhz_snr_db=snr['full_20mhz_snr_db'],
            signal_power_sum=snr['signal_power_sum'],noise_power_sum=snr['noise_power_sum'],
            snr_valid_packets=snr['valid_packets'],snr_invalid_packets=snr['invalid_packets'],
            snr_nonpositive_signal_packets=snr['nonpositive_signal_packets'],
            snr_instantaneous_invalid_packets=snr['instantaneous_invalid_packets'],
            samples=len(ids),rf_opportunities=slot.get('opportunities'),rf_clock_valid=bool(slot.get('valid')),
            LS_BLER=point['classical_bler'],SGD_BLER=point['original_cnn_bler'],BONG_BLER=point['ai_bler'],
            LS_pre_viterbi_BER=point['classical'],SGD_pre_viterbi_BER=point['original_cnn'],BONG_pre_viterbi_BER=point['ai'],
            common_working_area=max(point[k] for k in ('classical_bler','ai_bler','original_cnn_bler'))<=.1,
            bandwidth_hz=20_000_000,psdu_bytes=config['tx_psdu_bytes'],tx_rate_pps=config['tx_rate_pps'],
            phy='legacy_OFDM_BCC',spatial_streams=1,
            lsig_packet_policy=evidence['scan'].get('lsig_packet_policy','historical_unspecified'),
            hardware_reference='not_available',
            hardware_comparison_valid=False)
        rows.append(row)
    with (output/'measurements.csv').open('w',newline='') as f:
        fields=list(rows[0]) if rows else ['run','primary_active_esn0_db','hardware_comparison_valid']
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    atomic_json(output/'protocol.json',dict(snr_definition=DEFINITION,run=str(run.resolve()),points=rows,
        normalization='linear powers pooled over the same selected packets for all methods',
        legacy_snr_retained=True,s25_curve=None,s25_status='No matched published Galaxy S25 PHY BLER-vs-SNR data found',
        scope='Host-emulated packet-IQ measurements; no claim of common RF stimulus with a phone',
        decoder_revision=evidence['scan'].get('measurement_revision','historical_run_ARM_gate_not_soft_verified')))
    plot(rows,output)
    return rows


def plot(rows,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for method,color,marker in [('LS','#1f77b4','x'),('SGD','#d89000','v'),('BONG','#bf2828','o')]:
        valid=[r for r in rows if r['primary_active_esn0_db'] is not None and r['snr_invalid_packets']==0]
        valid.sort(key=lambda r:r['primary_active_esn0_db'],reverse=True)
        x=[r['primary_active_esn0_db'] for r in valid]
        for ax,key in zip(axes,[method+'_BLER',method+'_pre_viterbi_BER']):
            # Zero-error observations remain zero in CSV; open triangles show a display floor.
            y=np.asarray([r[key] for r in valid]);floor=.003 if key.endswith('BLER') else 1e-6
            ax.semilogy(x,np.maximum(y,floor),marker=marker,color=color,ms=4,label={'LS':'LS','SGD':'CNN-SGD','BONG':'CNN-BONG'}[method])
    for ax,title in zip(axes,['Packet BLER','Pre-Viterbi coded BER']):
        ax.set_xlabel('Active-carrier Es/N0 estimate (dB)');ax.set_ylabel(title);ax.invert_xaxis()
        ax.grid(True,which='both',alpha=.2);ax.legend()
    axes[0].axhspan(.003,.1,color='green',alpha=.08);axes[0].axhline(.1,color='green',ls='--',lw=.8)
    fig.suptitle('Matched LS / CNN-SGD / CNN-BONG; 100 packets per point')
    fig.supxlabel('Zero-error observations use a display floor; exact counts are retained in CSV.',fontsize=8)
    fig.savefig(output/'ber_bler.png',dpi=160);fig.savefig(output/'ber_bler.pdf');plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('run',type=Path)
    parser.add_argument('--output',type=Path);args=parser.parse_args()
    rows=export(args.run,args.output);print('COMPARISON_EXPORT_POINTS='+str(len(rows)))


if __name__=='__main__':main()
