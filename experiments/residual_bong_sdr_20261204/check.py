# SPDX-License-Identifier: MIT
"""No-RF waveform checks: tracker contract + packet-end stage on LS-MMSE, CNN-SGD and CNN-BONG."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',WIFI_CPE_TRACKER='tracker')
import json,math
from pathlib import Path
from run import ROOT,HERE,setup,tracker
RX,STEPS,SYMBOLS=tracker.RX,tracker.STEPS,tracker.SYMBOLS

def main():
    setup()
    import numpy as np
    from tools.release_config import configure
    configure()
    from backend.ai_bridge import AiBridge
    from ai.common.model_store import get_model
    from cnn_live.bootstrap import prepare_bridge,receipt
    from python_rx.transmit import waveform
    from python_rx.iq_frontend import extract_packet
    from python_rx.phy import decode_psdu_soft
    from ai.common.nonlinear_channel import memory_polynomial
    from metrics.tx_encode import build_mac_frame
    payload=np.random.default_rng(98301).bytes(484);truth=build_mac_frame(payload);rows=[]
    for mode,encoding,bits,parameters in [('qam64_2_3',6,6,20),('qam16_1_2',4,4,36),('qpsk_1_2',2,2,12),('bpsk_1_2',0,1,12)]:
        for optimizer in ('bong','sgd'):
            b=AiBridge.from_model_entry(get_model('bong_baseline',models_root=RX/'ai/models'),cnn_pilot_sgd_enabled=False,equalizer_architecture='legacy')
            b._pilot_lane_only=True;b._pilot_comparison_diagnostics=False;b._matched_optimizer=optimizer
            for i,evm in enumerate((0.,5.)):
                s=waveform(payload,encoding);s=memory_polynomial(s,evm_pct=evm,ampm_deg=.5,memory_depth=2)[0]
                p=extract_packet(np.r_[np.zeros(64,complex),s,np.zeros(128,complex)],dict(ltf_start=256,encoding=encoding,frame_bytes=512),arm_lsig_gated=True)
                r=prepare_bridge(b,p.iq_windows,encoding);r.heads['bong'].learning_rate=STEPS[mode]
                v=b.process_raw_packet(list(p.symbols),packet_id=i,skip_training=True,signal_identity=(encoding,512),channel_symbols_64=list(p.symbols),channel_overlay_active=True)
                psdu,crc,_,_=decode_psdu_soft(v.ai_soft_bits,encoding,512);assert crc and psdu==truth and v.bong_lsig_valid
                proof=receipt(r)
                assert proof['CPE_tracker']=='causal_two_state_CPE_frequency_v1' and proof['CPE_measurements']==SYMBOLS[mode]
                assert proof['packet_updates']==proof['single_demapper_reuses']==SYMBOLS[mode]
                assert proof['adaptive_real_parameters']==parameters and proof['decoder']=='common_'+__import__('cnn_live.native',fromlist=['BACKEND']).BACKEND+'_soft_viterbi' and not proof['IFFT_reconstruction']
                assert proof['learning_rate']==(STEPS[mode] if optimizer=='sgd' else None)
                st=proof['packet_end_stage'];assert proof['experiment_policy']=='residual_bong_packet_end_stage_v1' and st['packets']>=1 and st['verified']==st['packets']
                assert proof['actual_DATA_taps']==(0 if bits>=4 else 6)
                timing={};b._ls_equalize_and_slice(list(p.symbols),bits,SYMBOLS[mode],timing=timing)
                psdu,crc,_,_=decode_psdu_soft(timing['soft_bits'],encoding,512);assert crc and psdu==truth and timing['CPE_tracker']['measurements']==SYMBOLS[mode] and timing['packet_end_stage']=='residual_bong_packet_end_stage_v1'
                rows.append(dict(mode=mode,optimizer=optimizer,nonlinear_EVM_pct=evm,CRC=True,LS_CRC=True,parameters=parameters,phase_measurements=SYMBOLS[mode],one_update_per_symbol=True,packet_end_stage_all_lanes=True))
    out=HERE/'reports/preflight';out.mkdir(parents=True,exist_ok=True)
    (out/'waveforms.json').write_text(json.dumps(dict(pass_=True,RF_started=False,rows=rows),indent=2))
    print('RESIDUAL_BONG_STAGE_WAVEFORM_CHECKS_PASS',len(rows),'RF_NOT_STARTED',flush=True)
if __name__=='__main__':main()
