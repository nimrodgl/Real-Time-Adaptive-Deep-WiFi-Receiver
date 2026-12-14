# SPDX-License-Identifier: MIT
"""Resumable five-seed SDR sweep with causal CPE tracking on all four modes."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',WIFI_CPE_TRACKER='tracker')
import argparse,hashlib,json,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
PACKAGE=ROOT/'receiver_phase_tracker_live_20261203';RX=PACKAGE/'receiver_python_cnn_matched_20261130'
OPT=PACKAGE/'experiments/numpy_cpu_20261130';POOL=PACKAGE/'experiments/shared_packet_pool_20261130'
sys.path[:0]=[str(RX),str(OPT),str(POOL)]
SEEDS=(98311,98312,98313,98314,98315)
MODES=('qam64_2_3','qam16_1_2','qpsk_1_2','bpsk_1_2')
RATES=dict(qam64_2_3=20.,qam16_1_2=10.,qpsk_1_2=12.,bpsk_1_2=6.)
STEPS=dict(qam64_2_3=3e-5,qam16_1_2=3e-5,qpsk_1_2=.01,bpsk_1_2=.01)
SYMBOLS=dict(qam64_2_3=22,qam16_1_2=43,qpsk_1_2=86,bpsk_1_2=172)
STARTS=dict(qam64_2_3=33.,qam16_1_2=26.,qpsk_1_2=23.,bpsk_1_2=20.)
DEFAULT_OUTPUT=HERE/'reports/five_seed_tracker'

def setup():
    from activation import activate
    activate()
    import backend.parallel_pilot as retained
    from optimized_parallel import ParallelPilotReceiver
    retained.ParallelPilotReceiver=ParallelPilotReceiver
    from tools import run_matched_sweep as s
    from optimizations import DEFAULT
    s.__file__=str(Path(__file__).resolve())
    s.PROTOCOL=dict(s.PROTOCOL,experiment='all-modulation five-seed causal phase/frequency tracker',seed=None,GD_learning_rate=None,
        CPE_tracker='causal_two_state_CPE_frequency_v1',primary_target_BLER=.1,secondary_target_BLER=.05,
        candidate_rates={m:[RATES[m]] for m in MODES},GD_learning_rates_by_mode=STEPS,
        start_SNR_dB=STARTS,rate_policy='Qualified fixed per-mode rates;no fallback or latency-only acceptance',
        stopping='first complete100-packet point with any method BLER>0.30 AND SGD>=0.10 AND BONG>=0.10',
        phase_state='two states per receiver,reset each packet;separate from unchanged CNN/BONG posterior',
        new_native_binaries=False,CPU_optimizations=DEFAULT,transport_variant='bounded reusable shared-memory packet pool')
    base_inventory=s.inventory
    def inventory():
        result=base_inventory()
        for p in OPT.glob('*.py'):result['@numpy_cpu/'+p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
        for p in POOL.glob('*.py'):result['@shared_pool/'+p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
        for p in HERE.glob('*.py'):result['@five_seed/'+p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
        return result
    s.inventory=inventory
    original_audit=s.audit
    def audit(job,run,folder):
        result=original_audit(job,run,folder);packets=0
        for line in (run/'matched_cnn.jsonl').open(encoding='utf8'):
            record=json.loads(line)
            for lane in ('bong','sgd'):
                r=record['lanes'][lane]['receipt']
                if r.get('CPE_tracker')!='causal_two_state_CPE_frequency_v1' or r.get('CPE_measurements')!=SYMBOLS[job['mode']]:raise RuntimeError('Wrong actual tracker contract')
                if r.get('learning_rate')!=(STEPS[job['mode']] if lane=='sgd' else None):raise RuntimeError('Wrong actual optimizer step')
            packets+=1
        s.atomic(folder/'fixed_step_audit.json',dict(pass_=True,actual_step=STEPS[job['mode']],receipts_checked=packets))
        s.atomic(folder/'phase_audit.json',dict(pass_=True,policy='causal_two_state_CPE_frequency_v1',packets=packets,DATA_symbols=SYMBOLS[job['mode']],common_soft_Viterbi=True))
        return result
    s.audit=audit
    return s

def jobs(seeds):
    return [dict(phase='full',mode=mode,profile='home_tgn_b',seed=seed,rate=RATES[mode],psdu=512,max_points=0,start_snr=STARTS[mode]) for seed in seeds for mode in MODES]

def active_receivers():
    import psutil
    allowed={os.getpid(),*(p.pid for p in psutil.Process().parents())};active=[]
    for p in psutil.process_iter(['name','cmdline']):
        if p.pid in allowed or 'python' not in (p.info.get('name') or '').lower():continue
        args=p.info.get('cmdline') or []
        if any(v in args for v in ('-c','--dry-run','--check','--report-only')):continue
        names={Path(v).name.lower() for v in args}
        known={'run_scan.py','txrx.py','run_matched_sweep.py','confirmed_sweep.py','run_five_seed.py','run_phase_tracker_modulations_live_20261203.py'}
        if '--worker' in args or ('-m' in args and 'backend' in args) or names&known or (str(Path(__file__)).lower() in {v.lower() for v in args}):
            active.append(dict(pid=p.pid,command=' '.join(args)))
    return active

def check_no_radio():
    from tools.check_environment import check
    from tools.build_host_iq import verify
    environment=check();verify()
    subprocess.run([sys.executable,str(HERE/'check.py')],cwd=ROOT,check=True)
    return environment

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,default=DEFAULT_OUTPUT);ap.add_argument('--seeds',nargs=5,type=int,default=list(SEEDS))
    ap.add_argument('--no-gui',action='store_true');ap.add_argument('--dry-run',action='store_true');ap.add_argument('--check',action='store_true');ap.add_argument('--report-only',action='store_true')
    ap.add_argument('--worker',action='store_true');ap.add_argument('--job',type=Path);a=ap.parse_args()
    if len(set(a.seeds))!=5 or any(s<0 or s>=2**32 for s in a.seeds):ap.error('Supply five distinct unsigned32-bit seeds')
    s=setup();a.output=a.output.resolve()
    if a.worker:
        if a.job is None:ap.error('--worker requires --job')
        job=s.read(a.job);s.PROTOCOL=dict(s.PROTOCOL,seed=job['seed'],GD_learning_rate=STEPS[job['mode']]);return s.worker(a)
    if a.report_only:
        from report import generate
        return generate(a.output)
    plan=jobs(a.seeds);sources=s.inventory()
    protocol=dict(s.PROTOCOL,seeds=a.seeds,modes=list(MODES),GUI=not a.no_gui,rate_pps=RATES,PSDU_bytes=512,samples_per_point=100,max_points=0,jobs=plan,
        baseline_comparison='LS-MMSE,CNN-SGD,CNN-BONG all use tracker;not an additional tracker-off A/B sweep',
        report_policy='Primary10%,secondary5%;no threshold extrapolation or automatic seed replacement;equal-seed summaries and resolution counts retained in CSV',
        RF_connection='unchanged cable loopback',TX_gain_dB=-20,RX_gain_dB=30,rx_gain_mode='manual',
        reports=['fig6','fig7','fig6_postfec','fig7_host','tables_I_II_III','latency','per-seed thresholds','gate/RF/transport audits'])
    signature=hashlib.sha256(json.dumps(dict(protocol=protocol,sources=sources),sort_keys=True).encode()).hexdigest()
    if a.dry_run:
        print(json.dumps(dict(RF_started=False,output=str(a.output),jobs=len(plan),source_signature=signature,protocol=protocol),indent=2));return
    if a.check:
        environment=check_no_radio();print(json.dumps(dict(RF_started=False,pass_=True,jobs=len(plan),environment=environment),indent=2));return
    active=active_receivers()
    if active:raise RuntimeError('Another receiver/sweep is active;do not share SDR: '+str(active))
    if (a.output/'STOP').exists():raise RuntimeError('Operator STOP is present: '+str(a.output/'STOP')+'. Remove it only when ready to resume.')
    receipt=a.output/'protocol.json'
    if receipt.exists():
        if s.read(receipt)['signature']!=signature:raise RuntimeError('Source/settings changed;preserve this run and use a new --output directory')
    else:s.atomic(receipt,dict(signature=signature,protocol=protocol,sources=sources))
    preflight=a.output/'preflight.json'
    if not preflight.exists() or s.read(preflight).get('signature')!=signature:
        s.atomic(preflight,dict(signature=signature,RF_started=False,environment=check_no_radio(),pass_=True))
    all_results=[]
    from report import generate
    try:
        for seed in a.seeds:
            folder=a.output/f'seed_{seed}';folder.mkdir(parents=True,exist_ok=True)
            if (folder/'STOP').exists():raise RuntimeError('Operator STOP is present: '+str(folder/'STOP')+'. Remove it only when ready to resume.')
            child_receipt=folder/'protocol.json'
            if child_receipt.exists() and s.read(child_receipt)['signature']!=signature:raise RuntimeError('Seed source/settings mismatch: '+str(folder))
            if not child_receipt.exists():s.atomic(child_receipt,dict(signature=signature,protocol=protocol,sources=sources))
            child=argparse.Namespace(output=folder,no_gui=a.no_gui);results=[]
            for job in [j for j in plan if j['seed']==seed]:
                if (a.output/'STOP').exists():raise RuntimeError('Operator STOP requested between acquisitions;completed runs preserved')
                s.atomic(a.output/'status.json',dict(status='running',seed=seed,mode=job['mode'],completed=len(all_results),expected=len(plan)))
                result=s.acquire(child,job,signature);results.append(result);all_results.append(result)
                s.atomic(folder/'index.json',results);s.atomic(a.output/'index.json',all_results)
                generate(a.output)
                if not result['realtime']['pass_requested_rate']:
                    raise RuntimeError('Full-run rate audit failed;results preserved;no fallback: '+result['folder'])
                print('TRACKER_FIVE_SEED_CASE_DONE',seed,job['mode'],len(all_results),'/',len(plan),flush=True)
        s.atomic(a.output/'status.json',dict(status='completed',seeds=a.seeds,completed=len(all_results),expected=len(plan)))
        print('TRACKER_FIVE_SEED_COMPLETE',a.output,flush=True)
    except BaseException as exc:
        s.atomic(a.output/'status.json',dict(status='stopped',error=repr(exc),completed=len(all_results),expected=len(plan)))
        print('SWEEP_STOPPED;completed acquisitions preserved. Rerun the same command to resume.',flush=True)
        raise

if __name__=='__main__':main()
