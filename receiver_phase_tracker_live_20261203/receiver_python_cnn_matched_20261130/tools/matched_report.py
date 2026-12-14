# SPDX-License-Identifier: MIT
"""Three-method measured figures and paper tables; no RF and no extrapolation."""
from cnn_live.architecture import for_mode
import csv,json
from pathlib import Path
import numpy as np
from tools.thresholds_matched import threshold
LABELS={'LS':'LS-MMSE','SGD':'CNN-SGD','BONG':'CNN-BONG'}
MODES={'bpsk_1_2':'BPSK','qpsk_1_2':'QPSK','qam16_1_2':'16-QAM','qam64_2_3':'64-QAM'}


def write_csv(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',newline='',encoding='utf8') as stream:
        w=csv.DictWriter(stream,fieldnames=fields);w.writeheader();w.writerows(rows)


def load_measurements(result):
    folder=Path(result['folder']);run=Path(result['run'])
    rows=json.loads((folder/'measurements.json').read_text())
    evidence=json.loads((run/'synthetic_noise_evidence.json').read_text())
    slots=json.loads((run/'packet_slot_fec_evidence.json').read_text())['points']
    timing={}
    with (run/'fec_timing.jsonl').open(encoding='utf8') as stream:
        for line in stream:
            r=json.loads(line);timing[int(r['packet_id'])]=r
    edges={}
    with (run/'edge_candidate_clock.jsonl').open(encoding='utf8') as stream:
        for line in stream:
            r=json.loads(line);edges[r['candidate_ordinal']]=r
    period=json.loads((run/'packet_slot_fec_evidence.json').read_text())['tx_loop_period_samples']
    if len(rows)!=len(evidence['points']) or len(rows)!=len(slots):raise ValueError('Incomplete report join')
    for row,point,cert in zip(rows,evidence['points'],slots):
        ids=[int(s['receiver_packet_id']) for s in point['matched_block_samples']]
        if len(ids)!=100 or len(set(ids))!=100:raise ValueError('Report requires 100 matched packets')
        selected=[edges[timing[pid]['edge_candidate_ordinal']] for pid in ids]
        stream_id=selected[0]['stream_id'];first=min(r['adc_sample_index']+r['stf_offset'] for r in selected)
        by_slot={}
        for pid,r in timing.items():
            e=edges.get(r.get('edge_candidate_ordinal'))
            if e is None or e['stream_id']!=stream_id:continue
            adc=e['adc_sample_index']+e['stf_offset'];slot=round((adc-first)/period)
            if not 0<=slot<cert['tx_slots']:continue
            if abs(adc-first-slot*period)>60000 or slot in by_slot:raise ValueError('RF slot alignment mismatch')
            by_slot[slot]=pid
        if len(by_slot)!=cert['fec_packet_slots'] or not set(ids).issubset(by_slot.values()):raise ValueError('Incomplete RF BER window')
        row['missing_RF_slots']=cert['tx_slots']-len(by_slot)
        for method,key in [('LS','LS'),('SGD','one_step_SGD'),('BONG','BONG')]:
            values=[timing[pid]['methods'][key] for pid in ids]
            if any(r.get('data_decoder')!='soft' for r in values):raise ValueError('Non-soft FEC evidence')
            bits=sum(r['post_viterbi_total_bits'] for r in values)
            row[method+'_host_BLER']=sum(not r['decode_success'] for r in values)/100
            row[method+'_host_post_FEC_BER']=sum(r['post_viterbi_bit_errors'] for r in values)/bits if bits else None
            row[method+'_RF_BLER']=cert['methods'][key]['end_to_end_bler']
            row[method+'_host_LSIG_failures']=sum(r.get('l_sig_valid') is False for r in values)
            row[method+'_RF_LSIG_failures']=cert['methods'][key].get('l_sig_failures',0)
            missing=cert['tx_slots']-len(by_slot)
            rf_errors=sum(timing[pid]['methods'][key]['post_viterbi_bit_errors'] for pid in by_slot.values())+missing*512*8
            row[method+'_RF_post_FEC_BER']=rf_errors/(cert['tx_slots']*512*8)
            lat=[r.get('host_ingest_to_fec_ms') for r in values]
            lat=[v for v in lat if v is not None]
            row[method+'_latency_mean_ms']=float(np.mean(lat)) if lat else None
            row[method+'_latency_p95_ms']=float(np.percentile(lat,95)) if lat else None
        row['seed']=result['job']['seed']
    return rows


def tex(path,caption,headers,body):
    lines=[r'\begin{table}[t]',r'\centering\footnotesize',r'\caption{'+caption+'}',
           r'\begin{tabular}{'+'l'+'r'*(len(headers)-1)+'}',r'\hline',' & '.join(headers)+r'\\',r'\hline']
    lines+=[' & '.join(str(v) for v in row)+r'\\' for row in body]
    lines+=[r'\hline',r'\end{tabular}',r'\end{table}']
    Path(path).write_text('\n'.join(lines)+'\n',encoding='utf8')


def report(results,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output=Path(output);rows=[r for result in results for r in load_measurements(result)]
    write_csv(output/'measurements.csv',rows)
    modes=list(dict.fromkeys(r['modulation'] for r in rows))
    # One column per modulation, paper-style monochrome-compatible markers.
    for scope,metric,number in [('host','pre_viterbi_BER','6'),('RF','BLER','7'),
                               ('host','post_FEC_BER','6_postfec'),('host','BLER','7_host')]:
        fig,axes=plt.subplots(1,len(modes),figsize=(3.3*len(modes),2.8),squeeze=False,layout='constrained')
        for ax,mode in zip(axes[0],modes):
            group=sorted([r for r in rows if r['modulation']==mode],key=lambda r:r['primary_active_esn0_db'])
            for method,color,marker in [('LS','#1f77b4','x'),('SGD','#d89000','v'),('BONG','#bf2828','o')]:
                x=[r['primary_active_esn0_db'] for r in group]
                key=method+'_pre_viterbi_BER' if metric=='pre_viterbi_BER' else method+'_'+scope+'_'+metric
                y=np.array([r[key] for r in group],float)
                floor=1e-4 if metric=='BLER' else 1e-7
                ax.semilogy(x,np.maximum(y,floor),color=color,marker=marker,label=LABELS[method],ms=3,lw=1)
            ax.set_title(MODES[mode],fontsize=10);ax.set_xlabel('Active-carrier Es/N0 (dB)',fontsize=9)
            ax.set_ylabel('BLER' if metric=='BLER' else ('Coded BER (pre-Viterbi)' if metric=='pre_viterbi_BER' else 'Post-FEC BER'),fontsize=9)
            ax.grid(True,which='both',alpha=.25);ax.legend(fontsize=7)
            if metric=='BLER':ax.axhspan(1e-4,.1,color='green',alpha=.08);ax.axhline(.1,color='green',ls='--',lw=.7)
        for ext in ('png','pdf'):fig.savefig(output/f'fig{number}.{ext}',dpi=200)
        plt.close(fig)
    table1=[];table2=[];latency_table=[]
    for result in results:
        mode=result['job']['mode'];group=[r for r in rows if r['modulation']==mode]
        table1.append(dict(modulation=MODES[mode],PSDU_bytes=512,rate_pps=result['job']['rate'],seed=result['job']['seed'],
            samples_per_point=100,channel='TGn-B',nonlinear_EVM_pct=5,TX_dB=-20,RX_dB=30,
            adaptive_real_parameters=for_mode(mode)['adaptive_real_parameters'],decoder='common native soft Viterbi'))
        for target in (.05,.1):
            thresholds={m:threshold(group,m,target,scope='RF') for m in LABELS}
            bong=thresholds['BONG']
            table2.append(dict(modulation=MODES[mode],target_BLER=target,**{m+'_threshold_dB':v for m,v in thresholds.items()},
                BONG_gain_over_LS_dB=thresholds['LS']-bong if thresholds['LS'] is not None and bong is not None else None,
                BONG_gain_over_CNN_SGD_dB=thresholds['SGD']-bong if thresholds['SGD'] is not None and bong is not None else None))
        work=[r for r in group if max(r[m+'_RF_BLER'] for m in LABELS)<=.1]
        for method in LABELS:
            latency_table.append(dict(modulation=MODES[mode],method=LABELS[method],working_points=len(work),
                mean_host_ingest_to_FEC_ms=float(np.mean([r[method+'_latency_mean_ms'] for r in work])) if work else None,
                worst_point_p95_host_ingest_to_FEC_ms=max(r[method+'_latency_p95_ms'] for r in work) if work else None,
                realtime_pass=result['realtime']['pass_requested_rate']))
    table3=[{k:v for k,v in row.items() if '_gain_' not in k} for row in table2]
    for n,table in [(1,table1),(2,table2),(3,table3)]:write_csv(output/f'table_{n}.csv',table)
    write_csv(output/'table_latency.csv',latency_table)
    def number(v):return '--' if v is None else f'{v:.3f}'
    tex(output/'table_I.tex','Single-seed SDR measurement settings.',
        ['Modulation','Bytes','Packets/s','Samples','Adaptive parameters'],
        [[r['modulation'],512,r['rate_pps'],100,r['adaptive_real_parameters']] for r in table1])
    tex(output/'table_II.tex','CNN-BONG corrected-LTF SNR gains (dB); positive favors CNN-BONG.',
        ['Modulation','BLER','Versus LS-MMSE','Versus CNN-SGD'],
        [[r['modulation'],str(int(r['target_BLER']*100))+r'\%',number(r['BONG_gain_over_LS_dB']),number(r['BONG_gain_over_CNN_SGD_dB'])] for r in table2])
    def threshold_cells(r):
        values=[r[m+'_threshold_dB'] for m in LABELS]
        valid=[v for v in values if v is not None];best=min(valid) if valid else None
        return [r'\textbf{'+number(v)+'}' if v is not None and v==best else number(v) for v in values]
    tex(output/'table_III.tex','Required corrected-LTF SNR thresholds (dB); no extrapolation.',
        ['Modulation','BLER','LS-MMSE','CNN-SGD','CNN-BONG'],
        [[r['modulation'],str(int(r['target_BLER']*100))+r'\%',*threshold_cells(r)] for r in table3])
    tex(output/'table_latency.tex',r'Host processing latency in the common 0--10\% BLER working region.',
        ['Modulation','Method','Mean (ms)','Worst point p95 (ms)'],
        [[r['modulation'],r['method'],number(r['mean_host_ingest_to_FEC_ms']),number(r['worst_point_p95_host_ingest_to_FEC_ms'])] for r in latency_table])
    (output/'report.json').write_text(json.dumps(dict(status='single_seed_descriptive',seed=results[0]['job']['seed'] if results else None,
        figures=['fig6.pdf','fig7.pdf'],companion_figures=['fig6_postfec.pdf','fig7_host.pdf'],tables=[table1,table2,table3],latency=latency_table,
        denominator='Figure 6: pre-Viterbi coded BER on the 100 selected packets. Figure 7: certified RF opportunities spanning those packets.',
        RF_denominator='Missing RF opportunities carry a full-payload error penalty in RF BER; physical gate losses and L-SIG failures remain visible',
        zero_plot_policy='display floors only; exact zeros retained in CSV',
        threshold_policy='decreasing isotonic fit, bracket interpolation only; no extrapolation or confidence claim',
        methods=LABELS,paper_modified=False),indent=2),encoding='utf8')
