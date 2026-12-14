"""Verify the portable receiver export without contacting or transmitting to a radio."""
import argparse
import ast
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
RX = ROOT/'receiver_phase_tracker_live_20261203/receiver_python_cnn_matched_20261130'


def check_thresholds():
    sys.path.insert(0,str(RX))
    from tools.thresholds_matched import threshold
    from tools.matched_report import MODES
    data = ROOT/'results/reference'
    def number(value):
        try:return float(value) if value else None
        except ValueError:return value
    with (data/'measurements.csv').open(encoding='utf8') as stream:
        rows = [{k:number(v) for k,v in row.items()} for row in csv.DictReader(stream)]
    with (data/'per_seed_thresholds.csv').open(encoding='utf8') as stream:
        expected = list(csv.DictReader(stream))
    modes = {label:key for key,label in MODES.items()}
    checks = 0
    for row in expected:
        group = [r for r in rows if r['modulation']==modes[row['modulation']] and int(r['seed'])==int(row['seed'])]
        for method in ('LS','SGD','BONG'):
            actual = threshold(group,method,float(row['target_BLER']),scope='RF')
            value = row[method+'_threshold_dB']
            if not ((actual is None and not value) or (actual is not None and value and math.isclose(actual,float(value),abs_tol=1e-9))):
                raise RuntimeError('Threshold mismatch: '+str((row,method,actual)))
            checks += 1
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deployment',action='store_true',help='Also load external libiio ABI and check the required CPU topology; no connection or RF')
    args = parser.parse_args()
    manifest = json.loads((ROOT/'MANIFEST.json').read_text(encoding='utf8'))
    for name,digest in manifest['sha256'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
            raise RuntimeError('Integrity failure: '+name)
        if name.endswith('.py'):
            ast.parse((ROOT/name).read_text(encoding='utf-8-sig'),filename=name)
    thresholds = check_thresholds()
    env = dict(os.environ, PYTHONPATH='', PYTHONNOUSERSITE='1', WIFI_KERNEL_BACKEND='numba', WIFI_NUMPY_KERNELS='0',
               OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', QT_QPA_PLATFORM='offscreen')
    for command in ([sys.executable,str(ROOT/'checks/test_numba_wifi_kernels.py')],
                    [sys.executable,str(ROOT/'checks/check_runtime.py')],
                    [sys.executable,str(ROOT/'checks/check_gui.py')]):
        subprocess.run(command,cwd=ROOT,env=env,check=True)
    subprocess.run([sys.executable,str(ROOT/'experiments/residual_bong_sdr_20261204/run.py'),'--dry-run'],
                   cwd=ROOT,env=env,stdout=subprocess.DEVNULL,check=True)
    if args.deployment:
        from tools.check_environment import check
        from backend.cpu_placement import cpu_plan
        print(json.dumps(dict(environment=check(),cpu_plan=cpu_plan()),indent=2))
    print(json.dumps(dict(pass_=True,files=len(manifest['sha256']),thresholds_verified=thresholds,
                          waveform_and_spawn_checks=True,deployment=args.deployment,RF_started=False)))


if __name__=='__main__':main()
