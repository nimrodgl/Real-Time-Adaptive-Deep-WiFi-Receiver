# SPDX-License-Identifier: MIT
"""Bounded parent-owned packet buffers; workers attach once before processing."""
from dataclasses import dataclass
from multiprocessing import shared_memory
from queue import Queue,Empty
import threading

@dataclass
class PacketSlot:
    input: object
    output: dict
    owner: object=None

class SharedPacketPool:
    def __init__(self,slots=2,max_symbols=1370):
        if slots<1 or max_symbols<4:raise ValueError('Invalid shared-packet pool bounds')
        self.max_symbols=max_symbols;self.slots=[];self.free=Queue(maxsize=slots)
        self.lock=threading.Lock();self.closed=False;self.poisoned=False;self.allocations=0
        try:
            for _ in range(slots):
                source=shared_memory.SharedMemory(create=True,size=2*max_symbols*64*16)
                slot=PacketSlot(source,{})
                self.slots.append(slot);self.allocations+=1
                for lane in ('bong','sgd'):
                    slot.output[lane]=shared_memory.SharedMemory(create=True,size=(max_symbols-3)*2*52*8)
                    self.allocations+=1
                self.free.put(slot)
        except BaseException:self.close();raise

    def descriptors(self):return [(s.input.name,{k:v.name for k,v in s.output.items()}) for s in self.slots]

    def acquire(self,packet_id,generation,n_symbols,itemsize,timeout=1.):
        if not 4<=n_symbols<=self.max_symbols or itemsize not in (8,16):raise ValueError('Packet exceeds bounded shared-buffer capacity')
        with self.lock:
            if self.closed or self.poisoned:raise RuntimeError('Shared-packet pool is closed or quarantined')
        try:slot=self.free.get(timeout=timeout)
        except Empty:raise RuntimeError('Shared-packet pool capacity exhausted') from None
        with self.lock:
            if self.closed or self.poisoned:
                self.free.put(slot);raise RuntimeError('Shared-packet pool is closed or quarantined')
            assert slot.owner is None
            token=object();slot.owner=(token,packet_id,generation)
        return slot,token

    def release(self,slot,token,*,safe=True):
        with self.lock:
            if slot.owner is None or slot.owner[0] is not token:raise RuntimeError('Invalid or duplicate shared-buffer release')
            if not safe:
                self.poisoned=True;return  # Never reuse memory still visible to a running worker.
            slot.owner=None
            self.free.put(slot)

    def close(self):
        # Caller must first join/terminate all workers and dispatchers.
        if self.closed:return
        self.closed=True
        for slot in self.slots:
            for memory in [*slot.output.values(),slot.input]:
                memory.close()
                try:memory.unlink()
                except FileNotFoundError:pass

_WORKER_HANDLES={}

def attach_worker(descriptors,lane):
    for source,outputs in descriptors:
        for name in (source,outputs[lane]):
            if name not in _WORKER_HANDLES:_WORKER_HANDLES[name]=shared_memory.SharedMemory(name=name)

def worker_handles(source,output):
    try:return _WORKER_HANDLES[source],_WORKER_HANDLES[output]
    except KeyError:raise RuntimeError('Worker received an unregistered shared-buffer lease') from None

