# SPDX-License-Identifier: MIT
"""ARM UDP candidate IQ to NumPy PHY and application packet contracts."""
import argparse
import os
import collections
import json


from pathlib import Path
import queue
import signal

import time
import psutil
import numpy as np
import zmq

from python_rx.transport import CandidateReceiver
from python_rx.host_channel import HostIQChannel
from python_rx.iq_frontend import extract_packet
from python_rx.snr_measurement import measure as measure_snr
from python_rx.arm_frame import ArmFrame
from python_rx.diagnostics import DiagnosticWriter
from contracts.ieee80211a import FRAME_STRUCTURE,ppdu_layout

class PythonReceiver:
    def __init__(self,cfg,diag_path):
        self.cfg=cfg
        self.diag_path=Path(diag_path)
        self.folder=self.diag_path.parent
        self.folder.mkdir(parents=True,exist_ok=True)
        self.diagnostics=DiagnosticWriter(self.diag_path)
        artifact=json.loads(Path(cfg['tx_payload_path']).read_text()) if cfg.get('tx_payload_path') else {}
        lengths=artifact.get('size_codebook',[239])
        self.source=CandidateReceiver(cfg.get('edge_udp_bind_host','0.0.0.0'),
            cfg.get('edge_udp_data_port',52001),
            (cfg.get('edge_udp_control_host','192.168.3.10'),cfg.get('edge_udp_control_port',52002)),
            cfg.get('session_encoding',0),lengths,cpu=cfg.get('rx_ingest_cpu'))
        self.context=zmq.Context()
        self.publishers={}
        endpoint=cfg.get('zmq_pub_endpoint')
        if endpoint:
            base,port=endpoint.rsplit(':',1)
            for topic,delta in [('bundle',0),('ai_raw',1),('decode',2)]:
                sock=self.context.socket(zmq.PUB)
                sock.setsockopt(zmq.SNDHWM,512)
                sock.setsockopt(zmq.LINGER,0)
                sock.bind(f'{base}:{int(port)+delta}')
                self.publishers[topic]=sock
        os.environ['WIFI_ENV_CARRIER_HZ']=str(cfg.get('carrier_freq_hz',2412000000.))
        os.environ['WIFI_ENV_RATE_PPS']=str(cfg.get('tx_rate_pps',20.))
        overlay=cfg.get('channel_overlay_path')
        self.channel=None
        if overlay:
            if cfg.get('channel_worker_cpu') is not None:
                from python_rx.channel_process import ChannelProcess
                self.channel=ChannelProcess(overlay,int(cfg['channel_worker_cpu']))
            else:self.channel=HostIQChannel(overlay)
        self.counts=collections.Counter()
        self.started=time.perf_counter()
        self.service=collections.deque(maxlen=10000)
        self.queue_age=collections.deque(maxlen=10000)
        self.stop_requested=False
        self.ledger=(self.folder/'edge_candidate_clock.jsonl').open('w',encoding='utf8',buffering=1)
        self.starts=(self.folder/'rx_candidate_start_clock.jsonl').open('w',encoding='utf8',buffering=1)
        self.rejections=(self.folder/'python_rx_rejections.jsonl').open('w',encoding='utf8',buffering=1)
        self.measurements=(self.folder/'python_rx_packets.jsonl').open('w',encoding='utf8',buffering=1)

    def publish(self,topic,value):
        if topic in self.publishers:
            self.publishers[topic].send_multipart([topic.encode(),json.dumps(value,separators=(',',':')).encode()])

    def process(self,frame,metadata,queued_at):
        before=time.perf_counter();wall=time.time()
        if not isinstance(frame,ArmFrame) or frame.raw_iq is None or frame.symbols is not None:
            raise RuntimeError('Host-IQ receiver requires original IQ and zero exported ARM FFT symbols')
        info=frame.info
        if info['profile'] or info['sigma_counts'] or info['fft_us']:
            raise RuntimeError('ARM must not apply channel/noise or export FFTs')
        self.counts['received']+=1;seq=self.counts['received']
        source=dict(edge_packet_seq=int(metadata.packet_seq),edge_stream_id=int(metadata.stream_id),
            edge_candidate_ordinal=seq,edge_adc_sample_index=int(metadata.adc_sample_index),
            edge_stf_offset=int(metadata.stf_offset),edge_ltf_offset=int(metadata.ltf_offset))
        self.ledger.write(json.dumps(dict(candidate_ordinal=seq,stream_id=source['edge_stream_id'],
            edge_packet_seq=source['edge_packet_seq'],adc_sample_index=source['edge_adc_sample_index'],
            stf_offset=source['edge_stf_offset'],emitted_wall_s=wall))+'\n')
        self.starts.write(json.dumps(dict(rx_start_seq=seq,stf_timestamp_s=wall,stf_perf_s=before,
            identity_status='ARM_L_SIG_gate_passed_before_host_channel',identity_method='IQ_gate_v2',**source))+'\n')
        iq=frame.raw_iq
        if os.environ.get('WIFI_RECORD_PHYSICAL_IQ')=='1' and seq<=600:
            if not hasattr(self,'_physical_iq_data'):
                self._physical_iq_data=(self.folder/'physical_iq.npy').open('wb')
                self._physical_iq_journal=(self.folder/'physical_iq.jsonl').open('w',encoding='utf8',buffering=1)
            offset=self._physical_iq_data.tell()
            np.save(self._physical_iq_data,iq,allow_pickle=False);self._physical_iq_data.flush()
            self._physical_iq_journal.write(json.dumps(dict(sequence=seq,offset=offset,info=info,wall_s=wall,
                metadata=dict(stream_id=int(metadata.stream_id),packet_seq=int(metadata.packet_seq),
                adc_sample_index=int(metadata.adc_sample_index),stf_offset=int(metadata.stf_offset),ltf_offset=int(metadata.ltf_offset))))+'\n')
        if self.channel:
            self.counts['host_channel_calls']+=1
            # Use ADC time rather than receipt time for fading under queue jitter.
            if not hasattr(self,'_adc_origin') or self._adc_origin[0]!=metadata.stream_id:
                self._adc_origin=(metadata.stream_id,metadata.adc_sample_index,wall)
            channel_wall=self._adc_origin[2]+(metadata.adc_sample_index-self._adc_origin[1])/20e6
            iq=self.channel.process(iq,info,metadata,channel_wall,before)
        self.counts['host_sync_calls']+=1;self.counts['host_time_fft_calls']+=1
        fft_started=time.perf_counter()
        packet=extract_packet(iq,info,arm_lsig_gated=True);raw=packet.symbols
        self.last_sync_fft_ms=1000*(time.perf_counter()-fft_started)
        if packet.sync_score<.08:self.counts['low_ltf_score_forwarded']+=1
        complete=time.perf_counter()
        common=dict(packet_id=seq,capture_id=f'python-{seq}',session_id=self.cfg.get('session_id',''),
            capture_timestamp_s=wall,stf_timestamp_s=wall,stf_perf_s=before,
            sync_long_timestamp_s=wall,sync_long_perf_s=before,frame_gate_timestamp_s=wall,
            frame_gate_perf_s=complete,ltf_timestamp_s=wall,ltf_perf_s=before,
            fft_timestamp_s=time.time(),fft_perf_s=complete,frame_emit_timestamp_s=time.time(),
            frame_emit_perf_s=complete,capture_complete_perf_s=complete,
            timestamp_scope='host_receipt_not_ARM_acquisition',arm_lsig_gate_passed=True,
            host_ltf_sync_score=packet.sync_score,
            host_ltf_quality_below_threshold=packet.sync_score<.08,
            host_channel_applied=True,arm_frontend=info,
            rx_frame_seq=seq,rx_start_seq=seq,encoding=info['encoding'],frame_bytes=info['frame_bytes'],
            frame_structure=FRAME_STRUCTURE,packet_structure=ppdu_layout(len(raw)-3),**source)
        common['snr_measurements']=measure_snr(raw)
        common['snr_measurements']['stf_diagnostics']=packet.stf_diagnostics
        common['channel_config_revision_ns']=self.channel.base._config_revision if self.channel else None
        common['host_channel_provenance']=dict(self.channel.status) if self.channel else {}
        common['snr_display_context']=dict(stream_id=int(metadata.stream_id),
            encoding=int(info['encoding']),frame_bytes=int(info['frame_bytes']),
            channel_revision=common['channel_config_revision_ns'],
            neighbor_revision=self.channel.neighbor_revision if self.channel else None)
        payload=dict(common,symbol_count=len(raw),iq_windows_dtype='<c16',iq_windows_scope='post_channel_CFO_corrected_CP_removed',
            raw_symbols=np.stack((raw.real,raw.imag),axis=-1).ravel().tolist())
        self.publishers['ai_raw'].send_multipart([b'ai_raw',json.dumps(payload,separators=(',',':')).encode(),
            np.ascontiguousarray(packet.iq_windows,dtype='<c16').tobytes()])
        elapsed=1000*(time.perf_counter()-before);age=1000*(before-queued_at)
        self.service.append(elapsed);self.queue_age.append(age);self.counts['processed']+=1
        self.measurements.write(json.dumps(dict(sequence=seq,perf_s=time.perf_counter(),service_ms=elapsed,
            queue_age_ms=age,adc_sample_index=source['edge_adc_sample_index'],
            encoding=info['encoding'],frame_bytes=info['frame_bytes'],arm_lsig_us=info['lsig_us'],
            arm_fft_us=0,fec_owner='backend_only',snr_measurements=common['snr_measurements'],
            channel_config_revision_ns=common['channel_config_revision_ns'],
            channel_provenance=common['host_channel_provenance'],ltf_start=packet.ltf_start if hasattr(packet,'ltf_start') else int(info['ltf_start']),
            queue_depth=self.source.completed.qsize()))+'\n')

    def snapshot(self):
        cfg=self.cfg
        rate=cfg.get('sample_rate_hz',20000000)
        periods=round(rate/cfg.get('tx_rate_pps',12))
        status=self.source.diag_snapshot()
        result=dict(_timestamp=time.time(),rx_implementation='python',rx_transport='edge_udp',edge_udp=status,
            tx_implementation=cfg.get('tx_implementation'),
            python_rx_counts=dict(self.counts),python_rx_pipeline='HOST_IQ_one_frontend_backend_DATA_FEC',
            frontend_ownership_scope='Python ingest only; independent backend LS/BONG/SGD headers and FEC remain enabled',
            forwarded_header_symbols=['LTF1','LTF2','L_SIG'],
            frontend_ownership={key:self.counts[key] for key in ('host_sync_calls','host_time_fft_calls','host_channel_calls','host_lsig_decode_calls','host_runtime_fec_calls')},
            python_rx_service_ms_mean=float(np.mean(self.service)) if self.service else None,
            python_rx_service_ms_p95=float(np.percentile(self.service,95)) if self.service else None,
            python_rx_queue_age_ms_p95=float(np.percentile(self.queue_age,95)) if self.queue_age else None,
            python_rx_processing_rate_pps=self.counts['processed']/max(time.perf_counter()-self.started,.001),
            python_rx_receive_rate_pps=self.counts['received']/max(time.perf_counter()-self.started,.001),
            cpu_placement=self.cfg.get('cpu_placement'),
            channel_worker_placement=getattr(self.channel,'placement',None),
            channel_generation_ms=getattr(self.channel,'generation_ms',None),
            sync_fft_ms=getattr(self,'last_sync_fft_ms',None),
            tx_rate_pps=cfg.get('tx_rate_pps',12),tx_mode='cyclic',tx_loop_period_samples=periods,
            tx_loop_period_ms=1000*periods/rate,wifi_starts=self.counts['processed'],signal_headers=self.counts['processed'],
            bundles_complete=self.counts['processed'],ai_packets_emitted=self.counts['processed'],
            decode_export_count=self.counts['crc_passed'],sync_short_threshold=None,rx_scheduler_mode='python_packet_queue')
        for key in ('tx_packet_lengths','tx_packet_samples','tx_gap_lengths','tx_silence_samples',
                    'tx_loop_period_samples','tx_loop_period_ms','tx_loop_reversed','tx_mode'):
            if key in cfg:
                result[key]=cfg[key]
        return result

    def run(self):
        last=0
        try:
            self.source.start()
            while not self.stop_requested:
                if self.cfg.get('coordinator_pid') and not psutil.pid_exists(int(self.cfg['coordinator_pid'])):
                    break
                if self.source.fatal:
                    raise RuntimeError(self.source.fatal)
                if self.diagnostics.failures>=4:
                    raise RuntimeError('Persistent diagnostic publication failure: '+str(self.diagnostics.error))
                if time.perf_counter()-last>.5:
                    self.diagnostics.submit(self.snapshot())
                    last=time.perf_counter()
                if self.cfg.get('stop_file') and Path(self.cfg['stop_file']).exists():
                    break
                try:
                    iq,meta,queued=self.source.completed.get(timeout=.1)
                except queue.Empty:
                    continue
                try:
                    self.process(iq,meta,queued)
                except ValueError as exc:
                    self.counts['rejected']+=1
                    self.rejections.write(json.dumps(dict(packet_seq=int(meta.packet_seq),reason=str(exc)))+'\n')
        finally:
            self.source.close()
            if self.channel is not None and hasattr(self.channel,'close'):self.channel.close()
            self.diagnostics.submit(self.snapshot())
            self.diagnostics.close()
            if hasattr(self,'_physical_iq_data'):
                self._physical_iq_data.close();self._physical_iq_journal.close()
            for handle in [self.ledger,self.starts,self.rejections,self.measurements]:
                handle.close()
            for sock in self.publishers.values():
                sock.close()
            self.context.term()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    parser.add_argument('--diag-file',required=True)
    args=parser.parse_args()
    cfg=json.loads(Path(args.config).read_text())
    if os.environ.get('WIFI_HOST_CPU_ISOLATION')=='1':
        from backend.cpu_placement import cpu_plan,pin_process,pin_thread
        plan=cpu_plan()
        placement=pin_process([plan['rx_sync'],plan['rx_post']]);pin_thread(plan['rx_post'])
        cfg.update(channel_worker_cpu=plan['channel'],rx_ingest_cpu=plan['rx_sync'],
                   cpu_placement=dict(plan=plan,rx=placement,fft_thread_cpu=plan['rx_post']))
    receiver=PythonReceiver(cfg,args.diag_file)
    for signum in (signal.SIGINT,signal.SIGTERM,*([signal.SIGBREAK] if hasattr(signal,"SIGBREAK") else [])):
        signal.signal(signum,lambda *_:setattr(receiver,'stop_requested',True))
    receiver.run()

if __name__=='__main__':
    main()
