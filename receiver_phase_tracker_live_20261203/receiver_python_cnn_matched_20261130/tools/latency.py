from pathlib import Path
import json,numpy as np
METHODS=("LS","SGD","BONG")

def read(p):return json.loads(Path(p).read_text(encoding='utf8'))

def stream(p):
    with Path(p).open(encoding='utf8') as f:
        for line in f:
            if line.strip():yield json.loads(line)

def summary(x):
    a=np.asarray(x,float)
    return dict(n=len(a),mean=float(np.mean(a)) if len(a) else None,p95=float(np.percentile(a,95)) if len(a) else None)

def base_realtime(run,job):
    run=Path(run);packets=list(stream(run/'python_rx_packets.jsonl'))
    warm=packets[20:] if len(packets)>40 else packets
    front=summary([r['service_ms'] for r in warm]);queue=summary([r['queue_age_ms'] for r in warm])
    seconds=[r['perf_s'] for r in warm]
    elapsed=seconds[-1]-seconds[0] if len(seconds)>1 else 0
    rate=(len(seconds)-1)/elapsed if elapsed else 0
    depth=[r['queue_depth'] for r in warm]
    slope=float(np.polyfit(np.asarray(seconds)-seconds[0],[r['queue_age_ms'] for r in warm],1)[0]) if elapsed else None
    queue_by_id={r['sequence']:r['queue_age_ms'] for r in packets}
    times={m:[] for m in METHODS};inclusive=[]
    for r in stream(run/'fec_timing.jsonl'):
        completed=[]
        for m,key in [('LS','LS'),('SGD','one_step_SGD'),('BONG','BONG')]:
            b=(r.get('methods') or {}).get(key) or {};end=b.get('fec_completed_timestamp_s');start=r.get('rx_stf_timestamp_s')
            if end is not None and start is not None:
                ms=1000*(end-start);times[m].append(ms);completed.append(ms)
        # rx_stf_timestamp_s is the IQ processing start wall clock, before
        # channel/FFT. Add only the preceding measured transport queue age.
        pid=r.get('receiver_packet_id',r.get('packet_id'))
        if len(completed)==3 and pid in queue_by_id:inclusive.append(max(completed)+queue_by_id[pid])
    diag=read(run/'txrx_diag.json');ledger=read(run/'packet_slot_fec_evidence.json')
    health=ledger['transport_health']['no_transport_loss_observed'] and all(p['valid'] for p in ledger['points'])
    budget=1000/job['rate'];cycle=summary(inclusive)
    passed=bool(health and rate>=.95*job['rate'] and front['p95'] is not None and front['p95']<budget
        and queue['p95']<budget and slope is not None and slope<1.0
        and cycle['p95'] is not None and cycle['p95']<budget and len(inclusive)>=100)
    return dict(pass_5hz=passed if job['rate']==5 else None,pass_requested_rate=passed,
        requested_pps=job['rate'],observed_processing_pps=rate,observation_s=elapsed,
        frontend_ms=front,queue_ms=queue,queue_age_slope_ms_per_s=slope,
        queue_depth_max=max(depth) if depth else None,branch_ingest_to_FEC_ms={m:summary(v) for m,v in times.items()},
        conservative_queue_frontend_branch_ms=cycle,period_budget_ms=budget,transport_and_RF_ledger_valid=health,
        native_receive_pps=diag.get('python_rx_receive_rate_pps'),native_processing_pps=diag.get('python_rx_processing_rate_pps'),
        timing_scope='Host transport queue + IQ processing-start wall clock to last branch FEC; includes channel, FFT, backend queues and FEC; excludes RF airtime and pre-host network transit.',
        criteria='>=95% requested rate, >=100 complete triples, p95 conservative latency below period, p95 queue below period, queue-age slope <1ms/s, valid transport and RF ledger')

def concurrency_summary(starts,ends):
    """Time-weighted occupancy; a brief spike is distinct from queue buildup."""
    events=sorted([(float(t),1) for t in starts]+[(float(t),-1) for t in ends])
    if not events:return dict(peak=0,p95=0,fraction_above_two=0.)
    occupancy=peak=0;previous=events[0][0];duration={}
    for timestamp,delta in events:
        duration[occupancy]=duration.get(occupancy,0.)+max(0.,timestamp-previous)
        occupancy+=delta;peak=max(peak,occupancy);previous=timestamp
    total=sum(duration.values());cumulative=0.;percentile=peak
    for level,seconds in sorted(duration.items()):
        cumulative+=seconds
        if cumulative>=.95*total:percentile=level;break
    return dict(peak=peak,p95=percentile,fraction_above_two=sum(v for k,v in duration.items() if k>2)/total if total else 0.)


def realtime(run,job):
    """Admit two backend packets plus the independently pipelined frontend.

    Count completion throughput only inside committed 100-packet windows:
    calibration/tuning deliberately suspends branch decisions between windows.
    """
    run=Path(run);result=base_realtime(run,job)
    result['pass_single_period_latency']=result['pass_requested_rate']
    budget=1000/job['rate']
    packets={r['sequence']:r for r in stream(run/'python_rx_packets.jsonl')}
    timing={r['packet_id']:r for r in stream(run/'fec_timing.jsonl')}
    evidence=read(run/'synthetic_noise_evidence.json')
    windows=[];all_arrivals=[];all_latencies=[]
    for point in evidence['points']:
        ids=[int(s['receiver_packet_id']) for s in point['matched_block_samples']]
        missing=[pid for pid in ids if pid not in timing or pid not in packets]
        if missing:
            windows.append(dict(valid=False,missing_ids=missing));continue
        rows=[timing[pid] for pid in ids]
        if any(any((r.get('methods',{}).get(key) or {}).get('fec_completed_timestamp_s') is None for key in ('LS','one_step_SGD','BONG')) for r in rows):
            windows.append(dict(valid=False,reason='Incomplete branch terminal-decision triples'));continue
        starts=np.array([r['rx_stf_timestamp_s'] for r in rows],float)
        # Include transport queue residence in conservative latency/in-flight count.
        arrivals=starts-np.array([packets[pid]['queue_age_ms'] for pid in ids])/1000
        ends={key:np.array([r['methods'][key]['fec_completed_timestamp_s'] for r in rows],float) for key in ('LS','one_step_SGD','BONG')}
        last=np.max(np.stack(list(ends.values())),axis=0)
        rates={key:float((len(ids)-1)/(t[-1]-t[0])) if len(ids)>1 and t[-1]>t[0] else 0. for key,t in ends.items()}
        latency=(last-arrivals)*1000
        all_arrivals.extend(arrivals);all_latencies.extend(latency)
        events=[(float(t),1) for t in arrivals]+[(float(t),-1) for t in last]
        inflight=peak=0
        for _,delta in sorted(events):
            inflight+=delta;peak=max(peak,inflight)
        backend_starts=[]
        for r in rows:
            branch=r['methods']['BONG']
            duration=branch.get('host_ingest_to_fec_ms')
            if duration is None:break
            backend_starts.append(branch['fec_completed_timestamp_s']-duration/1000)
        if len(backend_starts)!=len(rows):
            windows.append(dict(valid=False,reason='Missing backend ingest timing'));continue
        backend_events=[(float(t),1) for t in backend_starts]+[(float(t),-1) for t in last]
        backend_inflight=backend_peak=0
        for _,delta in sorted(backend_events):
            backend_inflight+=delta;backend_peak=max(backend_peak,backend_inflight)
        occupancy=concurrency_summary(backend_starts,last)
        span=arrivals-arrivals[0]
        slope=float(np.polyfit(span,latency,1)[0]) if span[-1]>0 else float('inf')
        windows.append(dict(valid=True,packets=len(ids),target_snr_db=point['target_snr_db'],
            branch_completion_pps=rates,conservative_latency_p95_ms=float(np.percentile(latency,95)),
            latency_slope_ms_per_s=slope,max_inflight_packets=peak,
            max_backend_inflight_packets=backend_peak,
            backend_inflight_p95_time_weighted=occupancy['p95'],
            backend_time_fraction_above_two=occupancy['fraction_above_two'],
            packets_above_two_period_latency=int(np.sum(latency>2*budget)),
            max_conservative_latency_ms=float(np.max(latency))))
    service={}
    for name,key in (('LS','ls_fec_service_ms'),('SGD','pilot_sgd_service_ms'),('BONG','pilot_bong_service_ms')):
        values=[r[key] for r in timing.values() if r.get(key) is not None]
        service[name]=float(np.percentile(values,95)) if values else None
    valid_windows=bool(windows and all(w['valid'] and w['packets']==100 and
        min(w['branch_completion_pps'].values())>=.95*job['rate'] and
        w['conservative_latency_p95_ms']<2*budget and
        w['backend_inflight_p95_time_weighted']<=2 for w in windows))
    latency_slope=float(np.polyfit(np.asarray(all_arrivals)-all_arrivals[0],all_latencies,1)[0]) if len(all_arrivals)>1 else None
    stage_capacity=bool(result['frontend_ms']['p95'] is not None and result['frontend_ms']['p95']<budget and
        all(v is not None and v<budget for v in service.values()))
    passed=bool(result['transport_and_RF_ledger_valid'] and valid_windows and stage_capacity and
        result['observed_processing_pps']>=.95*job['rate'] and result['queue_ms']['p95']<budget and
        result['queue_age_slope_ms_per_s'] is not None and result['queue_age_slope_ms_per_s']<1 and
        latency_slope is not None and latency_slope<1)
    result.update(admission_revision='backend_p95_v4',pass_requested_rate=passed,
        pipeline_latency_budget_ms=2*budget,backend_p95_limit_packets=2,
        latency_class='soft real-time: sustained rate and p95 bounds; not a per-packet hard deadline',
        overlap_scope='Backend ingest to last branch decision; independent frontend/transport excluded from concurrency count, retained in conservative latency.',
        measurement_windows=windows,branch_service_p95_ms=service,
        committed_window_latency_slope_ms_per_s=latency_slope,
        criteria='>=95% requested frontend and per-branch completion rate in every committed 100-packet window; time-weighted p95 backend occupancy <=2; p95 whole-pipeline conservative latency <2 periods; each stage p95 <1 period; queue p95 <1 period; pooled queue/latency slope <1ms/s; valid RF-slot/transport audit. Peaks and all deadline excursions remain diagnostics, not hard-deadline guarantees. Original single-period verdict retained separately.')
    return result
