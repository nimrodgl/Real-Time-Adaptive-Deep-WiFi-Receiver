"""Persistent FIFO channel process; ADC-addressed AP/AWGN clocks are unchanged."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from types import SimpleNamespace
import time
import threading

_CHANNEL=None
_PLACEMENT=None


def _initialize(path,cpu):
    global _CHANNEL,_PLACEMENT
    from backend.cpu_placement import pin_process
    from python_rx.host_channel import HostIQChannel
    _PLACEMENT=pin_process([cpu]);_CHANNEL=HostIQChannel(path)


def _identity():return dict(_PLACEMENT)


def _process(iq,info,metadata,wall_s,perf_s):
    before=time.perf_counter();output=_CHANNEL.process(iq,info,metadata,wall_s,perf_s)
    return dict(iq=output,status=dict(_CHANNEL.status),revision=_CHANNEL.base._config_revision,
        neighbor_revision=_CHANNEL.neighbor_revision,placement=dict(_PLACEMENT),
        generation_ms=1000*(time.perf_counter()-before))


class ChannelProcess:
    def __init__(self,path,cpu):
        self.pool=ProcessPoolExecutor(max_workers=1,mp_context=multiprocessing.get_context('spawn'),
            initializer=_initialize,initargs=(str(path),cpu))
        try:self.placement=self.pool.submit(_identity).result(timeout=30)
        except BaseException:
            self.pool.shutdown(wait=True,cancel_futures=True);raise
        self.status={};self.base=SimpleNamespace(_config_revision=None)
        self.neighbor_revision=None;self.generation_ms=None
        self.pending=threading.BoundedSemaphore(2)

    def submit(self,iq,info,metadata,wall_s,perf_s):
        if not self.pending.acquire(timeout=1):raise RuntimeError('Channel generation queue is full')
        try:future=self.pool.submit(_process,iq,info,metadata,wall_s,perf_s)
        except BaseException:self.pending.release();raise
        future.add_done_callback(lambda _:self.pending.release())
        return future

    def collect(self,future):
        r=future.result(timeout=10)
        self.status=r['status'];self.base._config_revision=r['revision']
        self.neighbor_revision=r['neighbor_revision'];self.generation_ms=r['generation_ms']
        return r['iq']

    def process(self,*args):return self.collect(self.submit(*args))

    def close(self):self.pool.shutdown(wait=True,cancel_futures=True)
