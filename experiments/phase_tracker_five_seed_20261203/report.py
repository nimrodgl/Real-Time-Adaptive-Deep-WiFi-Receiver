# SPDX-License-Identifier: MIT
"""Use retained equal-seed paper-style reports with explicit tracker evidence."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import json,sys,csv
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
P=ROOT/'receiver_phase_tracker_live_20261203';RX=P/'receiver_python_cnn_matched_20261130';OPT=P/'experiments/numpy_cpu_20261130'
sys.path[:0]=[str(RX),str(OPT)]

def read(p):return json.loads(Path(p).read_text())
def generate(output):
    output=Path(output)
    if not (output/'protocol.json').exists():raise RuntimeError('No sweep protocol at '+str(output))
    protocol=read(output/'protocol.json')['protocol'];seeds=protocol['seeds']
    # Cache certified per-case packet/edge joins, rather than rescanning every
    # completed raw run after each new acquisition. Never cache failed-rate data.
    from tools.matched_report import load_measurements,write_csv
    for seed in seeds:
        folder=output/f'seed_{seed}';index=folder/'index.json'
        if not index.exists():continue
        path=folder/'report_cache.json';cache=read(path) if path.exists() else {};rows=[]
        for result in read(index):
            if not result['realtime']['pass_requested_rate']:continue
            phase=read(Path(result['folder'])/'phase_audit.json');fixed=read(Path(result['folder'])/'fixed_step_audit.json')
            if not phase['pass_'] or phase.get('policy')!='causal_two_state_CPE_frequency_v1' or not fixed['pass_']:raise RuntimeError('Missing verified tracker/step audit')
            key=result['job']['mode'];identity=dict(signature=result['signature'],run=result['run'],points=result['points'])
            if key not in cache or cache[key]['identity']!=identity:
                cache[key]=dict(identity=identity,rows=load_measurements(result))
            rows.extend(cache[key]['rows'])
        path.write_text(json.dumps(cache,indent=2));write_csv(folder/'measurements.csv',rows)
    from five_seed_report import report
    report(output,seeds)
    accepted=[];health=[]
    for seed in seeds:
        index=output/f'seed_{seed}/index.json'
        if not index.exists():continue
        for result in read(index):
            folder=Path(result['folder']);phase=read(folder/'phase_audit.json');fixed=read(folder/'fixed_step_audit.json')
            if not phase['pass_'] or phase['policy']!='causal_two_state_CPE_frequency_v1' or not fixed['pass_']:raise RuntimeError('Missing verified phase/step audit')
            rt=result['realtime'];run=Path(result['run']);ledger=read(run/'packet_slot_fec_evidence.json');diag=read(run/'txrx_diag.json').get('edge_udp',{})
            h=dict(seed=seed,mode=result['job']['mode'],requested_pps=result['job']['rate'],rate_pass=rt['pass_requested_rate'],processing_pps=rt['observed_processing_pps'],queue_p95_ms=rt['queue_ms']['p95'],queue_slope_ms_per_s=rt['queue_age_slope_ms_per_s'],pipeline_p95_ms=rt['conservative_queue_frontend_branch_ms']['p95'],ARM_LSIG_rejected_whole_session=diag.get('arm_l_sig_rejected'),missing_RF_slots=sum(p['tx_slots']-p['fec_packet_slots'] for p in ledger['points']),shutdown_confirmed=read(run/'backend_radio_guard.json')['shutdown_confirmed'],transport_health=ledger['transport_health'],source_run=str(run))
            for label,key in [('LS','LS'),('SGD','one_step_SGD'),('BONG','BONG')]:h[label+'_RF_LSIG_failures']=sum(p['methods'][key].get('l_sig_failures',0) for p in ledger['points'])
            health.append(h)
            if rt['pass_requested_rate']:accepted.append(result)
    (output/'phase_health.json').write_text(json.dumps(health,indent=2))
    lines=['# Five-seed tracked receiver sweep','',f"Accepted full acquisitions: {len(accepted)}/{len(seeds)*4}.",'','All compared methods use the causal two-state phase/frequency tracker. The CNN heads,original BONG priors and common soft Viterbi remain unchanged.512-byte PSDU,TGn-B,'+str(protocol['nonlinear_EVM_pct'])+'% nonlinear EVM,0.5-degree AMPM,depth2,100 packets/SNR,TX -20dB/manualRX +30dB. Primary endpoint:10% BLER;5% secondary.','', 'Files: fig6.pdf/png (pre-Viterbi coded BER),fig7.pdf/png (RF-opportunity BLER),fig6_postfec.pdf/png,fig7_host.pdf/png,table_I.tex,table_II.tex,table_III.tex,table_latency.tex,CSV companions,per_seed_thresholds.csv,measurements.csv andphase_health.json.','', 'Per-seed thresholds use monotone bracket interpolation,no extrapolation. Means require allfive paired thresholds; unresolved targets remain blank/dashes with resolution counts retained in CSV. Curves average seeds equally on their common measured-SNR support. No confidence or statistical superiority claim is made. The original0-10% common-working-region calculation is retained for latency summaries.','', 'RF misses and host L-SIG failures count as failures rather than being filtered. Post-FEC BER retains the host-L-SIG whole-payload erasure convention. ARM gate counters include startup/tuning and must not be equated with missed scored slots. Live rate audits are soft real-time pipeline bounds,not hard per-packet deadlines. Failed-rate acquisitions remain recorded and are excluded explicitly from accepted summaries.','', 'No pre-tracker A/B sweep is repeated here;TableII compares tracked CNN-BONG against equally tracked LS-MMSE andCNN-SGD. No paper or release files are updated.','', 'Rerun the same sweep command to resume completed acquisitions. Source/settings changes require a new output directory.']
    (output/'README.md').write_text('\n'.join(lines)+'\n')
    if (output/'report.json').exists():
        metadata=read(output/'report.json');metadata.update(CPE_tracker='causal_two_state_CPE_frequency_v1',primary_target_BLER=.1,phase_verified_acquisitions=len(accepted),rates=protocol['rate_pps'],paper_modified=False)
        (output/'report.json').write_text(json.dumps(metadata,indent=2))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=HERE/'reports/five_seed_tracker');a=p.parse_args();generate(a.output)
