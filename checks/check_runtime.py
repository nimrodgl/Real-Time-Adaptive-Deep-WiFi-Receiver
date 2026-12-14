"""Check the complete paper decoding path on generated IQ, without RF."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RX=ROOT/'receiver_phase_tracker_live_20261203/receiver_python_cnn_matched_20261130'
CAMPAIGN=ROOT/'experiments/residual_bong_sdr_20261204'
MODES=(('bpsk_1_2',0),('qpsk_1_2',2),('qam16_1_2',4),('qam64_2_3',6))


def configure_campaign():
    spec=importlib.util.spec_from_file_location('paper_campaign',CAMPAIGN/'run.py')
    campaign=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(campaign)
    campaign.setup()
    from tools.release_config import configure
    from tools.build_host_iq import verify
    configure()
    verify()
    return campaign


def check_reference_kernels(rng):
    from cnn_live import native,numpy_kernels
    assert native.BACKEND=='numba' and native.LIB is None
    for width in (2,4):
        signal=rng.normal(size=(3,64))+1j*rng.normal(size=(3,64))
        weights=rng.normal(size=(width,3))+1j*rng.normal(size=(width,3))
        prepared=native.prepare(signal,1.3,weights)
        reference=numpy_kernels.prepare(signal,1.3,weights)
        np.testing.assert_allclose(prepared,reference,rtol=1e-13,atol=1e-13)
        for derivative in (False,True):
            for expanded in (False,True):
                arguments=(prepared,np.zeros(width),weights,derivative,expanded)
                np.testing.assert_allclose(native.time_features(*arguments),
                    numpy_kernels.time_features(*arguments),rtol=1e-13,atol=1e-13)


def make_packet(payload,encoding):
    from ai.common.nonlinear_channel import memory_polynomial
    from python_rx.transmit import waveform
    from python_rx.iq_frontend import extract_packet
    signal=memory_polynomial(waveform(payload,encoding),evm_pct=8.,ampm_deg=.5,memory_depth=2)[0]
    samples=np.r_[np.zeros(64,complex),signal,np.zeros(128,complex)]
    metadata=dict(ltf_start=256,encoding=encoding,frame_bytes=512)
    return extract_packet(samples,metadata,arm_lsig_gated=True)


def check_crc(soft,encoding,truth):
    from python_rx.phy import decode_psdu_soft
    psdu,valid,_,_=decode_psdu_soft(soft,encoding,512)
    assert valid and psdu==truth,'Generated payload was not recovered exactly'


def serial_lane(packet,encoding,lane,step,truth):
    from backend.ai_bridge import AiBridge
    from ai.common.model_store import get_model
    from cnn_live.bootstrap import prepare_bridge,receipt
    bridge=AiBridge.from_model_entry(get_model('bong_baseline',models_root=RX/'ai/models'),
        cnn_pilot_sgd_enabled=False,equalizer_architecture='legacy')
    bridge._pilot_lane_only=True
    bridge._pilot_comparison_diagnostics=False
    bridge._matched_optimizer=lane
    receiver=prepare_bridge(bridge,packet.iq_windows,encoding)
    receiver.heads['bong'].learning_rate=step
    result=bridge.process_raw_packet(list(packet.symbols),skip_training=True,packet_id=1,
        signal_identity=(encoding,512),channel_symbols_64=list(packet.symbols),channel_overlay_active=True)
    assert result.bong_lsig_valid
    check_crc(result.ai_soft_bits,encoding,truth)
    proof=receipt(receiver)
    assert proof['decoder']=='common_numba_soft_viterbi'
    assert proof['experiment_policy']=='residual_bong_packet_end_stage_v1'
    assert proof['packet_end_stage']['verified']==proof['packet_end_stage']['packets']
    timing={}
    bridge._ls_equalize_and_slice(list(packet.symbols),result.n_bpsc,result.n_data_symbols,timing=timing)
    check_crc(timing['soft_bits'],encoding,truth)
    return proof,np.asarray(result.ai_soft_bits).copy()


def check_live_audit(mode,folder,proofs):
    from tools import run_matched_sweep
    evidence=dict(scan=dict(snr_control_definition='active_carrier_Es_N0_dB',sample_count_per_point=100),
        points=[dict(matched_block_samples=[dict(receiver_packet_id=1)])])
    (folder/'synthetic_noise_evidence.json').write_text(json.dumps(evidence))
    def write_receipts():
        row=dict(packet_id=1,lanes={lane:dict(receipt=value) for lane,value in proofs.items()})
        (folder/'matched_cnn.jsonl').write_text(json.dumps(row)+'\n')
    write_receipts()
    job=dict(mode=mode,phase='verification')
    with patch.object(run_matched_sweep,'export_base',return_value={}):
        run_matched_sweep.audit(job,folder,folder)
        proofs['bong']['decoder']='wrong_decoder'
        write_receipts()
        try:
            run_matched_sweep.audit(job,folder,folder)
        except RuntimeError:
            pass
        else:
            raise AssertionError('Mismatched decoder receipt accepted')
        proofs['bong']['decoder']='common_numba_soft_viterbi'


def check_spawned_lanes(packet,encoding,folder,truth,expected):
    import psutil
    import optimized_parallel
    cpus=psutil.Process().cpu_affinity()
    plan=dict(bong=cpus[0],sgd=cpus[min(1,len(cpus)-1)])
    # Offline correctness needs two workers, not the seven-core live topology.
    # This override is confined to the test; it makes no throughput claim.
    with patch.object(optimized_parallel,'cpu_plan',return_value=plan):
        pool=optimized_parallel.ParallelPilotReceiver('bong_baseline',run_folder=folder)
    try:
        result=pool.process_packet(1,0,list(packet.symbols),(encoding,512),True,truth,
            iq_windows=packet.iq_windows)
        assert result.bong_fec['decode_success'] and result.sgd_fec['decode_success']
        for lane in ('bong','sgd'):
            branch=getattr(result,lane)
            np.testing.assert_allclose(branch.ai_soft_bits,expected[lane],rtol=1e-10,atol=1e-10)
            proof=branch.lsig_diagnostics['cnn_live']
            assert proof['experiment_policy']=='residual_bong_packet_end_stage_v1'
            assert proof['decoder']=='common_numba_soft_viterbi'
    finally:
        pool.close()


def check_local_imports():
    names=('backend','ai','cnn_live','python_rx','gui','contracts','metrics','tx','rx')
    for name,module in list(sys.modules.items()):
        filename=getattr(module,'__file__',None)
        if filename and name.split('.')[0] in names:
            assert Path(filename).resolve().is_relative_to(ROOT),(name,filename)


def main():
    campaign=configure_campaign()
    from metrics.tx_encode import build_mac_frame
    rng=np.random.default_rng(98821)
    payload=rng.bytes(484)
    truth=build_mac_frame(payload)
    check_reference_kernels(rng)
    results=[]
    with tempfile.TemporaryDirectory(prefix='v07-reproduction-') as temporary:
        for mode,encoding in MODES:
            folder=Path(temporary)/mode
            folder.mkdir()
            os.environ['RBS_STAGE_FILE']=str(folder/'stage_ls.json')
            step=campaign.tracker.STEPS[mode]
            os.environ['WIFI_CNN_GD_LR']=str(step)
            packet=make_packet(payload,encoding)
            proofs,expected={},{}
            for lane in ('bong','sgd'):
                proofs[lane],expected[lane]=serial_lane(packet,encoding,lane,step,truth)
                assert proofs[lane]['packet_updates']==campaign.tracker.SYMBOLS[mode]
            check_live_audit(mode,folder,proofs)
            check_spawned_lanes(packet,encoding,folder,truth,expected)
            results.append(dict(mode=mode,EVM_pct=8,all_lanes_crc=True,spawn_matches_serial=True,
                live_audit_accepts_numba_and_rejects_wrong_decoder=True))
        check_local_imports()
    print(json.dumps(dict(pass_=True,RF_started=False,rows=results,
        local_imports_confined_to_package=True),indent=2))


if __name__=='__main__':main()
