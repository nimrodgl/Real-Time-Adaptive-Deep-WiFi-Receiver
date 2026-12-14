"""Live cable deployment check: one 100-packet point in each paper mode."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parent
RX=ROOT/'receiver_phase_tracker_live_20261203/receiver_python_cnn_matched_20261130'
CAMPAIGN=ROOT/'experiments/residual_bong_sdr_20261204'
MODES=('bpsk_1_2','qpsk_1_2','qam16_1_2','qam64_2_3')
CONFIGURED=None


def campaign_setup():
    global CONFIGURED
    if CONFIGURED is not None:
        return CONFIGURED
    spec=importlib.util.spec_from_file_location('paper_deployment_campaign',CAMPAIGN/'run.py')
    campaign=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(campaign)
    CONFIGURED=campaign,campaign.setup()
    return CONFIGURED


def check_radio_idle():
    sys.path.insert(0,str(RX))
    from contracts.hardware import PLUTO_HOST
    from tools.edge_rx_pluto import connect,run
    client=connect(PLUTO_HOST)
    try:
        active=run(client,'pidof edge_rx_daemon sniffer_edge_rx',check=False).strip()
        if active:
            raise RuntimeError('An SDR receiver is already active; leaving it untouched: '+active)
    finally:
        client.close()


def run_child(args):
    campaign,engine=campaign_setup()
    job=json.loads((args.output/'job.json').read_text())
    engine.PROTOCOL.update(seed=job['seed'],GD_learning_rate=campaign.tracker.STEPS[job['mode']])
    os.environ['RBS_STAGE_FILE']=str(args.output/'stage_ls.json')
    os.environ['WIFI_APPLICATION_STOP_FILE']=str(args.output/'STOP')
    from tools import run_scan
    original=run_scan.main
    def bounded_scan():
        position=sys.argv.index('--timeout')
        sys.argv[position+1]=str(args.timeout)
        return original()
    options=argparse.Namespace(job=args.output/'job.json',output=args.output,no_gui=True)
    with patch.object(run_scan,'main',bounded_scan):
        code=engine.worker(options)
    if code:
        raise RuntimeError('Live acquisition did not complete; inspect console.log')


def write_job(output,mode):
    campaign,_=campaign_setup()
    output.mkdir(parents=True)
    job=dict(phase='deployment',mode=mode,profile='home_tgn_b',seed=98821,
        rate=campaign.tracker.RATES[mode],psdu=512,max_points=1,
        start_snr=campaign.tracker.STARTS[mode])
    (output/'job.json').write_text(json.dumps(job,indent=2))
    config=json.loads((RX/'configs/sweep_receiver.json').read_text())
    config.update(modulation=mode,tx_rate_pps=job['rate'],tx_psdu_bytes=512,
        tx_gain_db=-20,rx_gain_db=30,rx_gain_mode='manual',cnn_pilot_sgd_enabled=True)
    from tx.schedule import MAX_CYCLIC_SAMPLES
    config['tx_packet_repeat_count']=min(6,max(1,int(MAX_CYCLIC_SAMPLES*job['rate']/config['sample_rate_hz'])))
    (output/'receiver.json').write_text(json.dumps(config,indent=2))


def acquire_case(folder,mode,timeout):
    write_job(folder,mode)
    command=[sys.executable,str(Path(__file__).resolve()),'--case',mode,
             '--output',str(folder),'--timeout',str(timeout)]
    with (folder/'console.log').open('w',encoding='utf8') as stream:
        process=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        try:
            code=process.wait(timeout=timeout+120)
        except subprocess.TimeoutExpired:
            (folder/'STOP').write_text('Deployment test deadline exceeded')
            try:process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait(timeout=15)
            raise RuntimeError('Deployment test timed out; evidence preserved: '+str(folder))
    if code:
        raise RuntimeError('Deployment acquisition failed; see '+str(folder/'console.log'))


def audit_case(folder):
    _,engine=campaign_setup()
    job=json.loads((folder/'job.json').read_text())
    text=(folder/'console.log').read_text(encoding='utf8',errors='replace')
    matches=re.findall(r'^RESULT=(.+) STATUS=(\S+)',text,re.M)
    if not matches or matches[-1][1]!='completed':
        raise RuntimeError('No completed run manifest in '+str(folder))
    manifest_path=Path(matches[-1][0])
    if not manifest_path.is_absolute():
        manifest_path=RX/manifest_path
    manifest=json.loads(manifest_path.read_text())
    run=Path(manifest['run_folder'])
    if not run.is_absolute():
        run=RX/run
    os.environ['RBS_STAGE_FILE']=str(folder/'stage_ls.json')
    result=engine.audit(job,run,folder)
    if not result['realtime']['pass_requested_rate']:
        raise RuntimeError('Live rate audit failed; evidence preserved: '+str(folder))
    return result


def run_all(args):
    if args.output.exists() and not args.resume:
        raise RuntimeError('Use a new output directory for a deployment test')
    check_radio_idle()
    args.output.mkdir(parents=True,exist_ok=args.resume)
    result=dict(RF_started=True,scope='One high-SNR point per mode, not the full paper sweep',cases=[])
    for mode in MODES:
        print('LIVE_DEPLOYMENT_START',mode,flush=True)
        folder=args.output/mode
        try:
            if args.resume and folder.exists():
                print('AUDIT_EXISTING_CASE',mode,flush=True)
            else:
                acquire_case(folder,mode,args.timeout)
            result['cases'].append(audit_case(folder))
        except Exception as error:
            result.update(pass_=False,error=str(error),failed_mode=mode)
            (args.output/'deployment.json').write_text(json.dumps(result,indent=2))
            raise
        (args.output/'deployment.json').write_text(json.dumps(result,indent=2))
        print('LIVE_DEPLOYMENT_PASS',mode,flush=True)
    result['pass']=True
    (args.output/'deployment.json').write_text(json.dumps(result,indent=2))
    print('LIVE_DEPLOYMENT_COMPLETE',args.output,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--timeout',type=int,default=240)
    parser.add_argument('--resume',action='store_true',help='Audit completed cases and acquire only missing modes')
    parser.add_argument('--case',choices=MODES,help=argparse.SUPPRESS)
    args=parser.parse_args()
    args.output=args.output.resolve()
    if args.case:
        run_child(args)
    else:
        run_all(args)


if __name__=='__main__':main()
