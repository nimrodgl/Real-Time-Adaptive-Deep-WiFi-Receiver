# SPDX-License-Identifier: MIT
"""Final acquisition, transport and rate auditing helpers."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]
BITS=dict(bpsk_1_2=1,qpsk_1_2=2,qam16_1_2=4,qam64_2_3=6)
class RetryableTransportFailure(RuntimeError):
    def __init__(self,run,counters):
        self.run=Path(run);self.counters=counters
        super().__init__("Transport failure: "+str(run))

def validate_run(run):
    ledger=read(run/'packet_slot_fec_evidence.json');cfg=read(run/'run_config.json');guard=read(run/'backend_radio_guard.json')
    if not cfg.get('run_complete') or not guard.get('shutdown_confirmed') or not ledger['points'] or not ledger['transport_health']['no_transport_loss_observed'] or not all(p['valid'] for p in ledger['points']):
        health=ledger['transport_health']
        transient={'assembly_timeouts','missing_fragments','candidate_sequence_gaps'}
        other={k:v for k,v in health.items() if k not in transient and k!='no_transport_loss_observed' and v}
        evidence=read(run/'synthetic_noise_evidence.json')
        if (cfg.get('run_complete') and guard.get('shutdown_confirmed') and
            health.get('missing_fragments',0)>0 and not other and
            health.get('assembly_timeouts',0)<=3 and health.get('candidate_sequence_gaps',0)<=3):
            raise RetryableTransportFailure(run,{k:health.get(k,0) for k in sorted(transient)})
        raise RuntimeError('Final RF-slot/FEC/transport/shutdown audit failed: '+str(run))

def read(path):return json.loads(Path(path).read_text(encoding='utf8'))

def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2)+'\n',encoding='utf8');temp.replace(path)

def export(job,run,folder):
    from tools.export_comparison_measurements import export as native_export,plot
    validate_run(run)
    cfg=read(run/'run_config.json')['session_config']
    for key,value in dict(tx_psdu_bytes=512,tx_rate_pps=job['rate'],tx_gain_db=-20,rx_gain_db=30,
                          sample_rate_hz=20_000_000,modulation=job['mode']).items():
        if cfg[key]!=value:raise RuntimeError('Actual RF configuration mismatch: '+key)
    evidence=read(run/'synthetic_noise_evidence.json')
    for key,value in dict(channel_profile=job['profile'],channel_seed=job['seed'],
            nonlinear_evm_pct=5,nonlinear_ampm_deg=.5,nonlinear_memory_depth=2).items():
        if evidence['scan'].get(key)!=value:raise RuntimeError('Actual channel configuration mismatch: '+key)
    status=read(run/'host_iq_channel.status.json')
    if status.get('error') or not status.get('receive_filter_enabled') or status.get('aps') or status.get('p1db_rms')!=0:
        raise RuntimeError('Channel/filter/AP status mismatch')
    frontend=read(folder/'receiver_frontend.json')
    assert frontend['DATA_taps']==(0 if BITS[job['mode']]>=4 else 6) and frontend['FFT_advance_samples']==8 and frontend['DATA_decoder']=='soft'
    rows=native_export(run,folder/'comparison_measurements')
    ledger=read(run/'packet_slot_fec_evidence.json')
    assert len(rows)==len(ledger['points'])==len(evidence['points'])
    for row,cert,point in zip(rows,ledger['points'],evidence['points']):
        if len(point['matched_block_samples'])!=100:raise RuntimeError('SNR point does not contain 100 selected packets')
        row['rf_opportunities']=cert['tx_slots']
        for method,key in (('LS','LS'),('SGD','one_step_SGD'),('BONG','BONG')):
            row[method+'_selected_BLER']=row[method+'_BLER']
            row[method+'_BLER']=cert['methods'][key]['end_to_end_bler']
        row['common_working_area']=max(row[m+'_BLER'] for m in ('LS','SGD','BONG'))<=.1
    atomic(folder/'measurements.json',rows)
    from tools.paper_report import write_csv
    from tools.latency import realtime
    write_csv(folder/'comparison_measurements/measurements.csv',rows)
    plot(rows,folder/'comparison_measurements')
    rt=realtime(run,job);atomic(folder/'realtime.json',rt)
    return dict(job=job,run=str(run),folder=str(folder),points=len(rows),realtime=rt)

