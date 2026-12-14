# SPDX-License-Identifier: MIT
"""Bounded UDP reassembly for the unchanged ARM receiver wire protocol."""
import collections
import json
import queue
import socket
import threading
import time
import numpy as np
from rx.edge_udp_protocol import decode_datagram, decode_telemetry, FLAG_TELEMETRY, FLAG_ARM_DSP,FLAG_LSIG_OK
from python_rx.arm_frame import decode_arm_frame

ERROR_COUNTERS = ('arm_refill_errors','arm_overruns','arm_udp_errors','crc_errors',
                  'fragment_offset_errors','assembly_timeouts','missing_fragments',
                  'candidate_sequence_gaps','queue_drops','metadata_mismatches')

class CandidateReceiver:
    def __init__(self, host='0.0.0.0', port=52001, control=('192.168.3.10',52002),
                 encoding=0, lengths=(239,), capacity=64, cpu=None):
        self.cpu=cpu
        self.address=(host,port)
        self.control=control
        self.encoding=encoding
        self.lengths=list(lengths)
        self.completed=queue.Queue(capacity)
        self.stats=collections.Counter({k:0 for k in ERROR_COUNTERS})
        self.assemblies={}
        self.lock=threading.Lock()
        self.closed=threading.Event()
        self.fatal=None
        self.last=None
        self.sock=None
        self.thread=None
        self.telemetry_time=None
        self.receive_buffer_bytes=16*1024*1024
        self.effective_receive_buffer_bytes=None
        self.reassembly_timeout_s=2.
        self.reassembly_events=collections.deque(maxlen=64)

    def start(self):
        self.sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET,socket.SO_RCVBUF,self.receive_buffer_bytes)
        self.effective_receive_buffer_bytes=self.sock.getsockopt(socket.SOL_SOCKET,socket.SO_RCVBUF)
        self.sock.settimeout(.1)
        self.sock.bind(self.address)
        control={'expected_encoding':self.encoding,'expected_lengths':self.lengths,
                 'cooldown_samples':40000,'reject_cooldown_samples':4000}
        self.sock.sendto(b'WFE1HELLO',self.control)
        self.sock.sendto(b'WFE1CTRL '+json.dumps(control).encode('ascii'),self.control)
        self.thread=threading.Thread(target=self._receive,daemon=True,name='python-arm-udp')
        self.thread.start()

    def _receive(self):
        try:
            if self.cpu is not None:
                from backend.cpu_placement import pin_thread
                pin_thread(self.cpu)
            while not self.closed.is_set():
                try:
                    data,_=self.sock.recvfrom(65535)
                    self.accept(data)
                except socket.timeout:
                    self.expire()
                except OSError:
                    if not self.closed.is_set():
                        raise
        except Exception as exc:
            self.fatal=repr(exc)
            self.closed.set()

    def expire(self):
        if self.telemetry_time and time.perf_counter()-self.telemetry_time>3:
            self.fatal='ARM telemetry timeout';self.closed.set()
        now=time.perf_counter();cutoff=now-self.reassembly_timeout_s
        for key,(created,parts,meta) in list(self.assemblies.items()):
            if created<cutoff:
                self.stats['assembly_timeouts']+=1
                self.stats['missing_fragments']+=meta.fragment_count-len(parts)
                self.reassembly_events.append(dict(stream_id=meta.stream_id,packet_seq=meta.packet_seq,
                    adc_sample_index=meta.adc_sample_index,age_ms=(now-created)*1000,
                    expected_fragments=meta.fragment_count,received_fragments=len(parts),
                    missing_fragment_indices=[i for i in range(meta.fragment_count) if i not in parts]))
                del self.assemblies[key]

    def accept(self,data):
        self.stats['datagrams_received']+=1
        try:
            f=decode_datagram(data)
        except ValueError as exc:
            self.stats['crc_errors' if 'CRC' in str(exc) else 'datagrams_rejected']+=1
            return
        if f.flags & FLAG_TELEMETRY:
            self.stats.update({})
            for k,v in decode_telemetry(f).items():
                self.stats['arm_'+k]=v
            self.stats['telemetry_received']+=1
            self.telemetry_time=time.perf_counter()
            if any(self.stats[k] for k in ('arm_refill_errors','arm_overruns','arm_udp_errors')):
                self.fatal='ARM capture/transport failure'
            return
        if not f.is_candidate:
            self.stats['datagrams_rejected']+=1
            return
        if f.flags & FLAG_ARM_DSP and not f.flags & FLAG_LSIG_OK:
            self.stats['arm_frame_errors']+=1;self.fatal='ARM frame lacks L-SIG gate flag';return
        if f.total_samples>24596 or f.fragment_count>128:
            self.stats['datagrams_rejected']+=1;return
        key=(f.stream_id,f.packet_seq)
        if key not in self.assemblies:
            if len(self.assemblies)>=128:
                raise RuntimeError('Bounded fragment table exhausted')
            self.assemblies[key]=(time.perf_counter(),{},f)
        created,parts,meta=self.assemblies[key]
        if (f.fragment_count,f.total_samples,f.adc_sample_index,f.wire_version,f.flags & FLAG_ARM_DSP)!=(meta.fragment_count,meta.total_samples,meta.adc_sample_index,meta.wire_version,meta.flags & FLAG_ARM_DSP):
            self.stats['metadata_mismatches']+=1
            del self.assemblies[key]
            return
        if f.fragment_index in parts:
            self.stats['duplicate_fragments']+=1
            return
        parts[f.fragment_index]=f
        if len(parts)<f.fragment_count:
            self.expire()
            return
        ordered=[parts[i] for i in range(f.fragment_count)]
        del self.assemblies[key]
        offset=0
        for part in ordered:
            if part.sample_offset!=offset:
                self.stats['fragment_offset_errors']+=1
                return
            offset+=len(part.payload)//4
        if offset!=f.total_samples:
            self.stats['fragment_offset_errors']+=1
            return
        if self.last and self.last[0]==f.stream_id:
            delta=(f.packet_seq-self.last[1]) & 0xffffffff
            if 1<delta<0x80000000:
                self.stats['candidate_sequence_gaps']+=delta-1
        self.last=key
        payload=b''.join(part.payload for part in ordered)
        if f.flags & FLAG_ARM_DSP:
            try:iq=decode_arm_frame(payload)
            except ValueError:
                self.stats['arm_frame_errors']+=1
                self.fatal='Malformed ARM DSP frame';return
        else:
            iq=np.frombuffer(payload,dtype='<i2').reshape(-1,2)
            iq=(iq[:,0].astype(np.float32)+1j*iq[:,1].astype(np.float32))/2048
        try:
            self.completed.put_nowait((iq,meta,created))
        except queue.Full:
            self.stats['queue_drops']+=1
            self.fatal='Python RX processing queue overflow'
        self.stats['candidates_completed']+=1
        self.stats['queue_high_water']=max(self.stats['queue_high_water'],self.completed.qsize())

    def diag_snapshot(self):
        result=dict(self.stats)
        result.update(transport='edge_udp',completed_queue_depth=self.completed.qsize(),
                      completed_queue_capacity=self.completed.maxsize,
                      completed_queue_policy='fail_on_overflow',fatal=self.fatal,
                      requested_receive_buffer_bytes=self.receive_buffer_bytes,
                      effective_receive_buffer_bytes=self.effective_receive_buffer_bytes,
                      reassembly_timeout_s=self.reassembly_timeout_s,
                      reassembly_timeout_events=list(self.reassembly_events))
        if self.telemetry_time:
            result['telemetry_age_ms']=1000*(time.perf_counter()-self.telemetry_time)
        return result

    def close(self):
        self.closed.set()
        if self.sock:
            self.sock.close()
        if self.thread:
            self.thread.join(timeout=2)
