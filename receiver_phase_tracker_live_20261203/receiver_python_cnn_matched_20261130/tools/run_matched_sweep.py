# SPDX-License-Identifier: MIT
"""Single-seed all-modulation matched CNN sweep; GUI, rate qualification, audits."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import argparse,hashlib,json,re,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from tools.acquisition import atomic,read,export as export_base,validate_run,RetryableTransportFailure
from cnn_live.architecture import for_mode
MODES=('bpsk_1_2','qpsk_1_2','qam16_1_2','qam64_2_3')
RATES={'bpsk_1_2':[6.25,5.,4.,3.,2.],'qpsk_1_2':[10.,8.,6.,5.,4.],
       'qam16_1_2':[10.,8.,6.,5.],'qam64_2_3':[15.,12.,10.,8.]}
START_SNR={'bpsk_1_2':20.,'qpsk_1_2':23.,'qam16_1_2':26.,'qam64_2_3':29.}
PROTOCOL=dict(version=12,receiver_revision='phase_aware_LTF_LS_MMSE_CNN_20261202',
    LS_frontend='two-LTF LS; remove known eight-sample timing ramp, [1/4,1/2,1/4] frequency smoothing without crossing DC; MMSE W=conj(H)/(abs(H)^2+N0), Es=1; gain-aware CSI metrics for all modulations',
    pilot_CPE='inverse_noise_weighted_four_pilot_CPE_v1',CNN_extra_LTF_smoothing=True,LTF_phase_advance_samples=8,LTF_kernel=[.25,.5,.25],methods=['LS','CNN_SGD','CNN_BONG'],PSDU_bytes=512,
    samples_per_point=100,seed=97401,channel='home_tgn_b',nonlinear_EVM_pct=5,
    nonlinear_AMPM_deg=.5,nonlinear_memory=2,TX_dB=-20,RX_dB=30,rx_gain_mode='manual',
    architectures={m:for_mode(m) for m in MODES},
    matched='same checkpoint, zero residual mean, thresholds, features, pilot loss, LTF, CPE, clipping, likelihood and soft Viterbi',
    SGD='one gradient step on half the weighted mean complex squared pilot error; no momentum or covariance update',
    PSK='two selected pretrained channels (0,2); fixed thresholds; 6 complex residual coefficients; proper-complex BONG or matched GD',
    rate_policy='PSK and QAM +25% candidates; QAM high/working-SNR qualified on seed 97405; per-run two-point admission retained',
    GD_learning_rate=.01,QAM_threshold_warmup_updates=16,threshold_bounds='checkpoint +/- 0.5; limited to [-3,-0.02]',
    demapper='same local-Jacobian pilot gain calibration; no posterior-variance weighting in either lane',
    PSK_likelihood_implementation='cached fixed responses and batched FFT; saved-IQ soft-output parity verified',
    SNR='corrected two-LTF active-carrier Es/N0; linear-power pooling; 10 display, 100 per point',
    stop='first complete 100-packet point with any selected BLER > 0.30 AND CNN-SGD >= 0.10 AND CNN-BONG >= 0.10',
    start_SNR_dB=START_SNR,transport_policy='16 MiB receive buffer, 2 s reassembly timeout; at most 3 attempts for transport-only failure; no BER-based retry',
    working_BLER=[0,.1],targets=[.05,.1],candidate_rates=RATES,
    fading='physical-time TGn-B Bell-spectrum evolution; fixed within each packet; no per-fade normalization',
    paper_baseline='Journal_v03_NG; original wording; no paper edits before measured results review')


def inventory():
    result={}
    for folder in ('ai','backend','configs','contracts','edge_rx','gui','metrics','python_rx','python_radio','recorded','rx','tx','tools','cnn_live','release'):
        for p in (ROOT/folder).rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts and (p.suffix in ('.py','.json','.c','.h','.npz','.dll') or p.name=='edge_rx_daemon') and p.name!='local_radio.json':
                result[p.relative_to(ROOT).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
    return result


def worker(a):
    job=read(a.job)
    from tools.release_config import configure
    configure();os.chdir(ROOT)
    os.environ.update(WIFI_ENV_RATE_PPS=str(job['rate']),WIFI_CNN_GD_LR=str(PROTOCOL['GD_learning_rate']))
    from ai.online.lean_ltf_observer import data_channel_taps
    bits={'bpsk_1_2':1,'qpsk_1_2':2,'qam16_1_2':4,'qam64_2_3':6}[job['mode']]
    atomic(a.job.parent/'receiver_frontend.json',dict(FFT_advance_samples=8,DATA_taps=data_channel_taps(bits),
        DATA_decoder='soft',analytical_LTF='phase_aware_three_bin' if bits>=4 else 'six_tap',PSDU_bytes=512,matched=PROTOCOL))
    from tools import run_scan
    sys.argv=['run_scan','--basis','linear_phase_real_nonlinear','--config',str(a.job.parent/'receiver.json'),
        '--modulation',job['mode'],'--channel-profile','home_tgn_b','--channel-seed',str(job['seed']),
        '--stress-profile','standard','--fading-mode','block_rayleigh','--nonlinear-evm','5',
        '--nonlinear-ampm','.5','--nonlinear-memory','2','--tx-rate-pps',str(job['rate']),
        '--psdu-bytes','512','--samples-per-point','100','--end-bler','.3','--start-target-snr',str(job['start_snr']),
        '--stop-after-points',str(job['max_points']),'--timeout','14400','--parallel-pilot-processes',
        '--rf-connection','cable_loopback','--rf-description','Unchanged cable; LS and matched direct-IQ CNN-SGD/CNN-BONG; TGn-B 5%']
    if not a.no_gui:sys.argv.append('--show-gui')
    return run_scan.main()


def audit(job,run,folder):
    result=export_base(job,run,folder)
    evidence=read(run/'synthetic_noise_evidence.json')
    if evidence['scan'].get('snr_control_definition')!='active_carrier_Es_N0_dB':raise RuntimeError('Wrong SNR control scale')
    if evidence['scan']['sample_count_per_point']!=100:raise RuntimeError('Wrong aggregation count')
    records={}
    with (run/'matched_cnn.jsonl').open(encoding='utf8') as stream:
        for line in stream:
            r=json.loads(line);pid=int(r['packet_id'])
            if pid in records:raise RuntimeError('Duplicate CNN contract receipt')
            records[pid]=r
    proof_path=folder/'update_counter_replay.json'
    proofs=read(proof_path).get('packets',{}) if proof_path.exists() else {}
    from tools.update_accounting import audit_updates
    checked=0;resets=[];rejections=[];counter_recoveries=[]
    for point in evidence['points']:
        for sample in point['matched_block_samples']:
            pid=int(sample['receiver_packet_id'])
            if pid not in records:raise RuntimeError('Missing paired CNN receipt for '+str(pid))
            lanes=records[pid]['lanes']
            if set(lanes)!={'bong','sgd'}:raise RuntimeError('Unexpected optimizer lanes')
            for lane in ('bong','sgd'):
                receipt=lanes[lane]['receipt']
                meta=for_mode(job['mode']);expected=meta['adaptive_real_parameters']
                if job['mode'] in ('qam16_1_2','qam64_2_3') and receipt.get('LTF_conditioning')!='phase_aware_8_sample_three_bin':raise RuntimeError('Wrong phase-aware LTF receipt')
                if receipt.get('pilot_CPE')!='inverse_noise_weighted_four_pilot_CPE_v1':raise RuntimeError('Wrong pilot CPE receipt')
                if (not receipt or receipt['optimizer']!=lane or receipt['adaptive_real_parameters']!=expected or receipt.get('architecture')!=meta['architecture']
                        or receipt.get('CNN_channels')!=meta['CNN_channels'] or receipt.get('thresholds_adaptive')!=meta['thresholds_adaptive']
                        or receipt['IFFT_reconstruction'] or receipt['decoder']!='common_'+__import__('cnn_live.native',fromlist=['BACKEND']).BACKEND+'_soft_viterbi'
                        or receipt['single_demapper_reuses']!=receipt['data_symbols']):
                    raise RuntimeError('Matched architecture/IQ/decoder contract failed: '+str(pid))
                # Rejected updates still count as RF/payload opportunities.
                # Expose all vetoes; never silently drop difficult packets.
                _,proof=audit_updates(receipt,pid,lane,proofs)
                if proof:counter_recoveries.append(dict(packet_id=pid,lane=lane,proof=proof))
                if receipt['state_resets']:resets.append(dict(packet_id=pid,lane=lane,count=receipt['state_resets']))
                if receipt['rejected_symbols']:rejections.append(dict(packet_id=pid,lane=lane,reasons=receipt['rejection_reasons']))
                checked+=1
    if job['phase']=='full':
        from cnn_live.scan_endpoint import endpoint_metrics,reached
        if evidence['scan'].get('stop_reason')!='adaptive_targets_and_any_method_bler_boundary_reached':
            raise RuntimeError('Full sweep did not reach its BLER endpoint')
        if not reached(endpoint_metrics(evidence['points'][-1])):raise RuntimeError('Uncertified endpoint')
        if any(reached(endpoint_metrics(p)) for p in evidence['points'][:-1]):raise RuntimeError('Sweep continued past first endpoint')
    atomic(folder/'matched_audit.json',dict(pass_=True,receipts_checked=checked,state_resets=resets,update_rejections=rejections,
        independently_replayed_counter_recoveries=counter_recoveries))
    result['matched_audit']=str(folder/'matched_audit.json')
    return result


def acquire_once(a,job,signature):
    expected=read(a.output/'protocol.json')['sources']
    if inventory()!=expected:raise RuntimeError('Source changed during sweep; stop and choose a new output')
    folder=a.output/job['phase']/job['mode']/('rate_'+str(job['rate']))
    folder.mkdir(parents=True,exist_ok=True);done=folder/'completed.json'
    if done.exists():
        result=read(done)
        if result['signature']!=signature or result['job']!=job:raise RuntimeError('Resume configuration mismatch')
        print('RESUME '+str(folder),flush=True);return result
    atomic(folder/'job.json',job)
    cfg=read(ROOT/'configs/sweep_receiver.json')
    cfg.update(modulation=job['mode'],tx_rate_pps=job['rate'],tx_psdu_bytes=512,tx_gain_db=-20,rx_gain_db=30,rx_gain_mode='manual',cnn_pilot_sgd_enabled=True)
    from tx.schedule import MAX_CYCLIC_SAMPLES
    cfg['tx_packet_repeat_count']=min(6,max(1,int(MAX_CYCLIC_SAMPLES*job['rate']/cfg['sample_rate_hz'])))
    atomic(folder/'receiver.json',cfg)
    env=os.environ.copy();env['PYTHONPATH']=str(ROOT);env['WIFI_APPLICATION_STOP_FILE']=str(a.output/'STOP')
    command=[sys.executable,'-u',str(Path(__file__).resolve()),'--worker','--job',str(folder/'job.json')]
    if a.no_gui:command.append('--no-gui')
    log=folder/'console.log'
    if log.exists():(folder/f'console_previous_{time.time_ns()}.log').write_bytes(log.read_bytes())
    print('RF_START '+json.dumps(job),flush=True)
    with log.open('w',encoding='utf8') as stream:
        proc=subprocess.Popen(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
        atomic(a.output/'active_job.json',dict(pid=proc.pid,job=job,console=str(log)))
        try:rc=proc.wait()
        except KeyboardInterrupt:
            (a.output/'STOP').write_text('operator stop',encoding='utf8');proc.wait();raise
    matches=re.findall(r'^RESULT=(.+) STATUS=(\S+)',log.read_text(encoding='utf8',errors='replace'),re.M)
    if not matches:raise RuntimeError('Acquisition failed; see '+str(log)+'. Repeat command to resume completed acquisitions.')
    if inventory()!=expected:raise RuntimeError('Source changed during acquisition; data preserved, not accepted for comparison')
    manifest=read(matches[-1][0])
    if not manifest.get('run_folder'):
        raise RuntimeError('SDR startup failed before acquisition: '+str(manifest.get('error','see '+str(log))))
    run=Path(manifest['run_folder'])
    if not run.is_absolute():run=ROOT/run
    if rc:
        if matches[-1][1]=='incomplete':validate_run(run)  # Classify transport-only failure, never ignore it.
        raise RuntimeError('Acquisition failed; see '+str(log)+'. Completed acquisitions preserved.')
    result=audit(job,run,folder);result.update(signature=signature,manifest=matches[-1][0])
    atomic(done,result);return result


def acquire(a,job,signature):
    for attempt in range(1,4):
        try:return acquire_once(a,job,signature)
        except RetryableTransportFailure as exc:
            folder=a.output/job['phase']/job['mode']/('rate_'+str(job['rate']))
            atomic(folder/f'transport_failure_attempt_{attempt}_{time.time_ns()}.json',
                dict(attempt=attempt,run=str(exc.run),counters=exc.counters,
                     action='retry same complete acquisition; no operating-point or BER selection'))
            if attempt==3 or (a.output/'STOP').exists():raise
            print(f'TRANSPORT_ONLY_RETRY {attempt}/3: evidence preserved at {exc.run}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'reports/single_seed_v5_qualified_rates')
    p.add_argument('--seed',type=int,default=97401)
    p.add_argument('--modes',nargs='+',choices=MODES,default=list(MODES))
    p.add_argument('--no-gui',action='store_true');p.add_argument('--dry-run',action='store_true')
    p.add_argument('--capacity-only',action='store_true');p.add_argument('--worker',action='store_true');p.add_argument('--job',type=Path)
    a=p.parse_args()
    if a.worker:return worker(a)
    a.output=a.output.resolve();protocol=dict(PROTOCOL,seed=a.seed,modes=a.modes,GUI=not a.no_gui)
    from cnn_live.compact_native import load
    load()  # Build/verify native artifact before freezing the source inventory.
    sources=inventory();signature=hashlib.sha256(json.dumps(dict(protocol=protocol,sources=sources),sort_keys=True).encode()).hexdigest()
    if a.dry_run:
        print(json.dumps(dict(RF_started=False,output=str(a.output),GUI=not a.no_gui,protocol=protocol,
            source_signature=signature,stages=['no-RF verification','two-point per-modulation capacity qualification','one full seed per modulation']),indent=2));return
    a.output.mkdir(parents=True,exist_ok=True)
    if (a.output/'STOP').exists():raise RuntimeError('STOP file present; remove when ready to resume')
    receipt=a.output/'protocol.json'
    if receipt.exists() and read(receipt)['signature']!=signature:raise RuntimeError('Sources/settings changed; choose a new output directory')
    if not receipt.exists():atomic(receipt,dict(signature=signature,protocol=protocol,sources=sources))
    # Fast no-RF contract checks run before any radio process.
    preflight=a.output/'preflight_pass.json'
    if not preflight.exists() or read(preflight).get('signature')!=signature:
        from tools.check_environment import check
        from tools.build_host_iq import verify
        environment=check();verify()
        subprocess.run([sys.executable,str(ROOT/'tools/test_csi_pilots.py')],cwd=ROOT,check=True)
        subprocess.run([sys.executable,str(ROOT/'tools/test_csi_spawned.py')],cwd=ROOT,check=True)
        subprocess.run([sys.executable,str(ROOT/'tools/test_matched.py')],cwd=ROOT,check=True)
        subprocess.run([sys.executable,str(ROOT/'tools/test_update_counter.py')],cwd=ROOT,check=True)
        subprocess.run([sys.executable,str(ROOT/'tools/test_sweep_policy.py')],cwd=ROOT,check=True)
        atomic(preflight,dict(signature=signature,RF_started=False,environment=environment))
    results=[];selected={}
    for mode in a.modes:
        for rate in RATES[mode]:
            job=dict(phase='capacity',mode=mode,profile='home_tgn_b',seed=97400,rate=rate,psdu=512,max_points=2,start_snr=START_SNR[mode])
            result=acquire(a,job,signature)
            if result['realtime']['pass_requested_rate']:
                selected[mode]=rate;break
            print('CAPACITY_RATE_REJECTED '+mode+' '+str(rate)+'; evidence preserved',flush=True)
        else:raise RuntimeError('No rate qualified for '+mode+'; inspect capacity realtime.json')
    atomic(a.output/'selected_rates.json',selected)
    if a.capacity_only:return
    for mode in a.modes:
        job=dict(phase='full',mode=mode,profile='home_tgn_b',seed=a.seed,rate=selected[mode],psdu=512,max_points=0,start_snr=START_SNR[mode])
        result=acquire(a,job,signature);results.append(result);atomic(a.output/'index.json',results)
        from tools.matched_report import report
        report(results,a.output)
        if not result['realtime']['pass_requested_rate']:
            raise RuntimeError('Full-run real-time audit failed; results preserved. No full-run rate change: '+result['folder'])
    atomic(a.output/'sweep_status.json',dict(status='completed',seed=a.seed,modulations=a.modes,selected_rates=selected))
    print('SWEEP_COMPLETE '+str(a.output),flush=True)


if __name__=='__main__':main()
