# SPDX-License-Identifier: MIT
"""NEW five-seed TGn-B/8% SDR sweep: LS-MMSE vs CNN-SGD vs residual CNN-BONG, all four modes,
packet-end gain/phase/variance stage on all three lanes. GUI on by default.

Retained orchestration (experiments/phase_tracker_five_seed_20261203/run.py) with the
TGn-B 8% acquisition settings of experiments/tgn_b_8pct_sdr_20261204 (v4), minus its
per-mode candidate policies. New seeds; new output directory.
"""
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location('_retained_sdr_tracker', ROOT / 'experiments/phase_tracker_five_seed_20261203/run.py')
tracker = importlib.util.module_from_spec(spec); spec.loader.exec_module(tracker)
sys.path.insert(0, str(HERE))
tracker.HERE = HERE
tracker.SEEDS = (98821, 98822, 98823, 98824, 98825)
tracker.DEFAULT_OUTPUT = HERE / 'reports/five_seed_sdr'
tracker.STARTS = dict(qam64_2_3=38., qam16_1_2=30., qpsk_1_2=25., bpsk_1_2=22.)
original_setup = tracker.setup


def setup():
    s = original_setup(); s.__file__ = str(Path(__file__).resolve())
    from runtime import POLICY, STAGE
    s.PROTOCOL.update(experiment='Residual CNN-BONG, all modulations, packet-end stage on all lanes, TGn-B 8% five-seed',
        nonlinear_EVM_pct=8, start_SNR_dB=tracker.STARTS, experiment_policy=POLICY,
        receivers=dict(LS='LS-MMSE (two-LTF LS, MMSE inverse, causal pilot CPE)',
                       SGD='residual CNN, one projected GD proposal per DATA symbol',
                       BONG='continuous residual CNN-BONG for every modulation (no guard/freeze/residual-off/direct-LS)'),
        packet_end_stage=dict(settings=STAGE, lanes=['LS', 'SGD', 'BONG'],
            description='per-carrier Bayesian gain (prior CN(1, c v/|g|^2)), soft data-aided per-symbol common phase, packet-pooled variance; 2 EM passes; before the common soft demapper/Viterbi; no labels or decoder feedback'),
        DATA_taps=dict(bpsk_1_2=6, qpsk_1_2=6, qam16_1_2=0, qam64_2_3=0),
        offline_evidence='experiments/residual_bong_all_20261204 (saved-data replay, seeds 98811/97511)',
        primary_target_BLER=.1, secondary_target_BLER=.05,
        RF_description='SDR cable loopback with receive-side TGn-B and calibrated 8% EVM emulation; not an over-the-air TGn channel')
    source = inspect.getsource(s.worker)
    needle = "'--nonlinear-evm','5'"; assert source.count(needle) == 1
    source = source.replace(needle, "'--nonlinear-evm','8'").replace('TGn-B 5%', 'TGn-B 8%')
    ns = vars(s); exec(compile(source, __file__ + ':8pct_scan_worker', 'exec'), ns); s.worker = ns['worker']
    from tools import acquisition
    source = inspect.getsource(acquisition.export)
    assert source.count('nonlinear_evm_pct=5') == 1
    source = source.replace('nonlinear_evm_pct=5', 'nonlinear_evm_pct=8')
    ns = dict(vars(acquisition)); exec(compile(source, __file__ + ':8pct_export_contract', 'exec'), ns)
    s.export_base = ns['export']
    previous_inventory = s.inventory
    def inventory():
        result = previous_inventory()
        for p in (ROOT / 'experiments/tgn_d_5pct_20261203/policy.py', ROOT / 'experiments/residual_bong_all_20261204/gain_bong.py'):
            result['@stage_dependency/' + str(p.relative_to(ROOT)).replace('\\', '/')] = hashlib.sha256(p.read_bytes()).hexdigest()
        return result
    s.inventory = inventory
    previous_acquire = s.acquire
    def acquire(child, job, signature):
        os.environ['RBS_STAGE_FILE'] = str(Path(child.output) / f"stage_ls_{job['mode']}.json")
        return previous_acquire(child, job, signature)
    s.acquire = acquire
    previous_audit = s.audit
    def audit(job, run, folder):
        result = previous_audit(job, run, folder); count = 0; last = {}
        taps = 0 if job['mode'].startswith('qam') else 6
        for line in (run / 'matched_cnn.jsonl').open(encoding='utf8'):
            record = json.loads(line)
            for lane in ('bong', 'sgd'):
                r = record['lanes'][lane]['receipt']
                if r.get('experiment_policy') != POLICY:
                    raise RuntimeError('Spawned lane did not activate the residual-BONG stage policy')
                if r.get('actual_DATA_taps') != taps:
                    raise RuntimeError('Wrong actual DATA estimator')
                last[lane] = r['packet_end_stage']
            count += 1
        if not count:
            raise RuntimeError('No lane receipts')
        for lane, st in last.items():
            if st['packets'] < 1 or st['verified'] != st['packets']:
                raise RuntimeError(f'Packet-end stage not verified on {lane}: {st}')
        ls_file = Path(os.environ.get('RBS_STAGE_FILE', ''))
        ls = s.read(ls_file) if ls_file.is_file() else None
        if not ls or ls['packets'] < 1 or ls['verified'] != ls['packets'] or ls.get('policy') != POLICY:
            raise RuntimeError(f'Packet-end stage not verified on LS-MMSE lane: {ls}')
        s.atomic(folder / 'stage_audit.json', dict(pass_=True, policy=POLICY, receipts_checked=count, lanes=dict(last, LS=ls),
                                                  nonlinear_EVM_pct=8))
        return result
    s.audit = audit
    return s


def check_no_radio():
    from tools.check_environment import check
    from tools.build_host_iq import verify
    environment = check(); verify()
    subprocess.run([sys.executable, str(HERE / 'check.py')], cwd=ROOT, check=True)
    return environment


tracker.setup = setup; tracker.check_no_radio = check_no_radio
_main_source = inspect.getsource(tracker.main)
_main_source = _main_source.replace(
    "baseline_comparison='LS-MMSE,CNN-SGD,CNN-BONG all use tracker;not an additional tracker-off A/B sweep'",
    "baseline_comparison='LS-MMSE,CNN-SGD,CNN-BONG;all use tracker and the same packet-end stage;only the equalizer differs'")
exec(compile(_main_source, __file__ + ':campaign_orchestration', 'exec'), vars(tracker))


def main():
    import argparse
    p = argparse.ArgumentParser(add_help=False); p.add_argument('--output', type=Path, default=tracker.DEFAULT_OUTPUT)
    a, _ = p.parse_known_args()
    lock = None
    if not any(flag in sys.argv for flag in ('--dry-run', '--check', '--report-only', '--worker')):
        a.output.mkdir(parents=True, exist_ok=True); lock = (a.output / 'sweep.lock').open('a+b')
        if lock.tell() == 0:
            lock.write(b'0'); lock.flush()
        lock.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    tracker.main()


if __name__ == '__main__':
    main()
