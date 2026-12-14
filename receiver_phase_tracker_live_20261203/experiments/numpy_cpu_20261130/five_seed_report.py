# SPDX-License-Identifier: MIT
"""Five-seed equal-weight figures and paired, bracket-only paper tables."""
import csv,json,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]/'receiver_python_cnn_matched_20261130'
sys.path.insert(0,str(ROOT))
from tools.matched_report import write_csv,tex,MODES,LABELS
from tools.thresholds_matched import threshold
from cnn_live.architecture import for_mode


def read(p):return json.loads(Path(p).read_text(encoding='utf8'))


def complete_mean(values,expected):
    valid=[float(v) for v in values if v is not None and np.isfinite(v)]
    if len(valid)!=expected:return None,None,len(valid)
    return float(np.mean(valid)),float(np.std(valid,ddof=1)) if expected>1 else 0.,len(valid)


def paired_gain(rows,reference,target,expected):
    pairs=[]
    for row in rows:
        a=row.get(reference+'_threshold_dB');b=row.get('BONG_threshold_dB')
        if a is not None and b is not None:pairs.append(a-b)
    return complete_mean(pairs,expected)


def common_curve(groups,key):
    """Equal-seed arithmetic means only on measured support shared by all seeds."""
    curves=[]
    for group in groups:
        pooled={}
        for row in group:
            pooled.setdefault(float(row['primary_active_esn0_db']),[]).append(float(row[key]))
        xs=sorted(pooled)
        if len(xs)<2:return None
        curves.append((np.array(xs),np.array([np.mean(pooled[x]) for x in xs])))
    if not curves:return None
    lo=max(x[0] for x,y in curves);hi=min(x[-1] for x,y in curves)
    if lo>=hi:return None
    grid=np.array(sorted({lo,hi,*[float(x) for xs,y in curves for x in xs if lo<=x<=hi]}))
    # np.interp is never called outside any seed's observed SNR interval.
    assert all(grid[0]>=x[0] and grid[-1]<=x[-1] for x,y in curves)
    return grid,np.mean([np.interp(grid,x,y) for x,y in curves],axis=0)


def number(value):return '--' if value is None else f'{value:.3f}'


def report(output,seeds):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    all_rows=[];accepted=[];excluded=[];expected=len(seeds)
    for seed in seeds:
        folder=output/f'seed_{seed}'
        if not (folder/'index.json').exists():continue
        protocol=read(folder/'protocol.json')
        cached=[]
        if (folder/'measurements.csv').exists():
            with (folder/'measurements.csv').open(encoding='utf8',newline='') as f:
                for raw in csv.DictReader(f):
                    row={}
                    for k,v in raw.items():
                        try:row[k]=float(v) if v else None
                        except (ValueError,TypeError):row[k]=v
                    cached.append(row)
        for result in read(folder/'index.json'):
            mode=result['job']['mode'];rt=result['realtime']
            if not rt['pass_requested_rate']:
                excluded.append(dict(seed=seed,mode=mode,reason='failed full-run real-time audit',folder=result['folder']));continue
            assert result['signature']==protocol['signature'] and result['job']['seed']==seed
            assert rt['transport_and_RF_ledger_valid'] and read(result['matched_audit'])['pass_']
            fixed=read(Path(result['folder'])/'fixed_step_audit.json')
            assert fixed['pass_'] and fixed['actual_step']==(3e-5 if mode.startswith('qam') else .01)
            rows=[r for r in cached if r.get('modulation')==mode]
            if len(rows)!=result['points']:
                from tools.matched_report import load_measurements
                rows=load_measurements(result)
            assert len(rows)==result['points'] and all(r['samples']==100 for r in rows)
            assert all(int(r['seed'])==seed for r in rows)
            for row in rows:
                row=dict(row,seed=seed,rate_pps=result['job']['rate'])
                all_rows.append(row)
            accepted.append(result)
    if not accepted:
        (output/'report.json').write_text(json.dumps(dict(status='awaiting_valid_full_acquisitions',expected_seeds=seeds,excluded=excluded),indent=2),encoding='utf8')
        return
    assert len({(r['job']['mode'],r['job']['seed']) for r in accepted})==len(accepted),'Duplicate seed/mode'
    write_csv(output/'measurements.csv',all_rows)
    per_seed=[];table1=[];table2=[];table3=[];latencies=[]
    for mode,label in MODES.items():
        results=[r for r in accepted if r['job']['mode']==mode]
        if not results:continue
        actual_rates={r['job']['rate'] for r in results};assert len(actual_rates)==1,'Mixed rates in one modulation'
        present=sorted(r['job']['seed'] for r in results)
        table1.append(dict(modulation=label,PSDU_bytes=512,rate_pps=next(iter(actual_rates)),samples_per_point=100,
            completed_seeds=len(present),expected_seeds=expected,seed_list=';'.join(map(str,present)),channel='TGn-B',
            nonlinear_EVM_pct=5,TX_dB=-20,RX_dB=30,adaptive_real_parameters=for_mode(mode)['adaptive_real_parameters'],
            SGD_step=3e-5 if mode.startswith('qam') else .01,decoder='common native soft Viterbi'))
        for target in (.05,.1):
            local=[]
            for seed in present:
                group=[r for r in all_rows if r['modulation']==mode and r['seed']==seed]
                item=dict(modulation=label,seed=seed,target_BLER=target,
                    **{m+'_threshold_dB':threshold(group,m,target,scope='RF') for m in LABELS})
                local.append(item);per_seed.append(item)
            gains=dict(modulation=label,target_BLER=target)
            for m in ('LS','SGD'):
                mean,sd,n=paired_gain(local,m,target,expected)
                name='LS' if m=='LS' else 'CNN_SGD'
                gains['BONG_gain_over_'+name+'_dB']=mean
                gains['gain_over_'+name+'_seed_SD_dB']=sd
                gains['resolved_pairs_'+name]=n
            table2.append(gains)
            thresholds=dict(modulation=label,target_BLER=target)
            for m in LABELS:
                mean,sd,n=complete_mean([r[m+'_threshold_dB'] for r in local],expected)
                thresholds[m+'_threshold_dB']=mean;thresholds[m+'_seed_SD_dB']=sd
                thresholds[m+'_resolved_seeds']=n
            table3.append(thresholds)
        for method in LABELS:
            seed_means=[];point_p95=[];count=0
            for seed in present:
                work=[r for r in all_rows if r['modulation']==mode and r['seed']==seed and max(r[m+'_RF_BLER'] for m in LABELS)<=.1]
                count+=len(work)
                if work:
                    seed_means.append(float(np.mean([r[method+'_latency_mean_ms'] for r in work])))
                    point_p95.extend(r[method+'_latency_p95_ms'] for r in work)
            mean,sd,n=complete_mean(seed_means,expected)
            latencies.append(dict(modulation=label,method=LABELS[method],working_points=count,
                seeds_with_common_working_zone=n,mean_host_ingest_to_FEC_ms=mean,seed_SD_ms=sd,
                worst_point_p95_ms=max(point_p95) if point_p95 else None,realtime_pass=True))
    for name,rows in [('table_1.csv',table1),('table_2.csv',table2),('table_3.csv',table3),('table_latency.csv',latencies),('per_seed_thresholds.csv',per_seed)]:
        write_csv(output/name,rows)
    tex(output/'table_I.tex','Five-seed SDR settings; 512-byte PSDU and 100 packets per SNR point.',
        ['Modulation','Bytes','Packets/s','Samples','Adaptive parameters'],
        [[r['modulation'],512,r['rate_pps'],100,r['adaptive_real_parameters']] for r in table1])
    tex(output/'table_II.tex','Mean paired SNR gains (dB), positive favors CNN-BONG. All five seed pairs must bracket the target; otherwise --.',
        ['Modulation','BLER','Versus LS','Versus CNN-SGD'],
        [[r['modulation'],str(int(r['target_BLER']*100))+r'\%',number(r['BONG_gain_over_LS_dB']),number(r['BONG_gain_over_CNN_SGD_dB'])] for r in table2])
    def best_cells(row):
        vals=[row[m+'_threshold_dB'] for m in LABELS];valid=[x for x in vals if x is not None]
        best=min(valid) if valid else None
        return [r'\textbf{'+number(v)+'}' if v is not None and v==best else number(v) for v in vals]
    tex(output/'table_III.tex','Mean required active-carrier SNR (dB). All five seed thresholds must resolve; no extrapolation.',
        ['Modulation','BLER','LS','CNN-SGD','CNN-BONG'],
        [[r['modulation'],str(int(r['target_BLER']*100))+r'\%',*best_cells(r)] for r in table3])
    tex(output/'table_latency.tex',r'Equal-seed host latency in the common 0--10\% BLER region.',
        ['Modulation','Method','Mean (ms)','Worst point p95 (ms)'],
        [[r['modulation'],r['method'],number(r['mean_host_ingest_to_FEC_ms']),number(r['worst_point_p95_ms'])] for r in latencies])
    make_figures(all_rows,output)
    complete=len(accepted)==expected*len(MODES)
    metadata=dict(status='completed_five_seed' if complete else 'partial_five_seed',expected_seeds=seeds,
        accepted_acquisitions=len(accepted),expected_acquisitions=expected*len(MODES),excluded=excluded,
        table_I=table1,table_II=table2,table_III=table3,latency=latencies,
        figures=['fig6.pdf','fig7.pdf'],companions=['fig6_postfec.pdf','fig7_host.pdf'],
        table_policy='Per-seed decreasing-isotonic bracket interpolation; arithmetic mean thresholds and paired gains only if all five resolve; SD and resolution counts in CSV; no confidence or significance claim',
        figure_policy='Thin individual seed curves and thick equal-seed arithmetic mean, interpolated only on common measured-SNR support; no extrapolation',
        denominators='Figure 6: pre-Viterbi coded BER on selected packets. Figure 7: RF-opportunity BLER. Companion figures: post-FEC BER and host-arrival BLER.',
        zero_policy='Exact zeros retained in CSV; display floors only',working_zone=[0,.1],targets=[.05,.1],paper_modified=False)
    (output/'report.json').write_text(json.dumps(metadata,indent=2),encoding='utf8')
    print('FIVE_SEED_REPORT',metadata['status'],len(accepted),'/',expected*len(MODES),flush=True)


def make_figures(rows,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for scope,metric,name in [('host','pre_viterbi_BER','6'),('RF','BLER','7'),('host','post_FEC_BER','6_postfec'),('host','BLER','7_host')]:
        fig,axes=plt.subplots(1,4,figsize=(13.2,2.8),squeeze=False,layout='constrained')
        for ax,(mode,label) in zip(axes[0],MODES.items()):
            seeds=sorted({int(r['seed']) for r in rows if r['modulation']==mode})
            groups=[sorted([r for r in rows if r['modulation']==mode and r['seed']==seed],key=lambda r:r['primary_active_esn0_db']) for seed in seeds]
            floor=1e-4 if metric=='BLER' else 1e-7
            for method,color,marker in [('LS','#1f77b4','x'),('SGD','#d89000','v'),('BONG','#bf2828','o')]:
                key=method+'_pre_viterbi_BER' if metric=='pre_viterbi_BER' else method+'_'+scope+'_'+metric
                for group in groups:
                    ax.semilogy([r['primary_active_esn0_db'] for r in group],np.maximum([r[key] for r in group],floor),color=color,alpha=.16,lw=.6)
                curve=common_curve(groups,key)
                if curve is not None:
                    x,y=curve
                    ax.semilogy(x,np.maximum(y,floor),color=color,marker=marker,markevery=max(1,len(x)//18),ms=3,lw=1.2,label=LABELS[method])
            ax.set_title(label+(f' (n={len(seeds)})' if len(seeds)!=5 else ''),fontsize=10)
            ax.set_xlabel('Active-carrier Es/N0 (dB)',fontsize=9)
            ax.set_ylabel('BLER' if metric=='BLER' else ('Coded BER (pre-Viterbi)' if metric=='pre_viterbi_BER' else 'Post-FEC BER'),fontsize=9)
            ax.grid(True,which='both',alpha=.25)
            if groups:ax.legend(fontsize=7)
            if metric=='BLER':ax.axhspan(floor,.1,color='green',alpha=.08);ax.axhline(.1,color='green',ls='--',lw=.7)
        for ext in ('png','pdf'):fig.savefig(Path(output)/f'fig{name}.{ext}',dpi=200)
        plt.close(fig)
