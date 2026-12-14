"""Ordered background processes for raw recordings and coalesced snapshots."""
from concurrent.futures import ProcessPoolExecutor
from collections import deque
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
import time

from recorded.writer import append_ai_raw_packet


def _initialize_writer():
    # Serialization must yield CPU time to reception and inference under load.
    if os.name == 'nt':
        import ctypes
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        if not kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x4000):
            raise ctypes.WinError()


def write_snapshot(folder, snapshot):
    """Publish a complete compact JSON document atomically."""
    folder = Path(folder)
    fd, temporary = tempfile.mkstemp(dir=folder, prefix='metrics_', suffix='.tmp')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(snapshot, stream, separators=(',', ':'))
        for attempt in range(4):
            try:
                os.replace(temporary, folder / 'metrics_snapshot.json')
                return
            except PermissionError:
                if attempt == 3:
                    raise
                time.sleep(.05)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class ArtifactWriter:
    def __init__(self, folder, max_pending=128):
        self.folder = Path(folder)
        context = multiprocessing.get_context('spawn')
        self.raw_pool = ProcessPoolExecutor(max_workers=1, mp_context=context, initializer=_initialize_writer)
        self.snapshot_pool = ProcessPoolExecutor(max_workers=1, mp_context=context, initializer=_initialize_writer)
        self.pending = deque()
        self.snapshot_future = None
        self.max_pending = max_pending
        self.submitted = self.completed = self.failed = self.snapshot_skipped = 0
        self.backpressure_ms = 0.0
        self.last_error = None
        # Start before RF reception, not on the first packet.
        try:
            self.raw_pool.submit(time.time).result(timeout=30)
            self.snapshot_pool.submit(time.time).result(timeout=30)
        except Exception:
            self.raw_pool.shutdown(wait=True, cancel_futures=True)
            self.snapshot_pool.shutdown(wait=True, cancel_futures=True)
            raise

    def _finish_raw(self):
        future = self.pending.popleft()
        try:
            future.result()
            self.completed += 1
        except Exception as exc:
            self.failed += 1
            self.last_error = str(exc)
            raise

    def record_raw(self, data):
        while self.pending and self.pending[0].done():
            self._finish_raw()
        if len(self.pending) >= self.max_pending:
            started = time.perf_counter()
            self._finish_raw()  # Bounded, lossless backpressure; never drop IQ.
            self.backpressure_ms += (time.perf_counter() - started) * 1000
        # Ingest adds internal fields afterwards. Freeze the top-level mapping;
        # source raw_symbols and packet metadata are immutable throughout ingest.
        self.pending.append(self.raw_pool.submit(append_ai_raw_packet, self.folder, dict(data)))
        self.submitted += 1

    def snapshot(self, data):
        if self.snapshot_future is not None:
            if not self.snapshot_future.done():
                self.snapshot_skipped += 1
                return
            self.snapshot_future.result()
        self.snapshot_future = self.snapshot_pool.submit(write_snapshot, self.folder, data)

    def status(self):
        return dict(raw_submitted=self.submitted, raw_completed=self.completed,
                    raw_pending=len(self.pending), raw_failed=self.failed,
                    backpressure_ms=self.backpressure_ms, last_error=self.last_error,
                    snapshot_skipped=self.snapshot_skipped)

    def close(self):
        error = None
        try:
            while self.pending:
                try:
                    self._finish_raw()
                except Exception as exc:
                    error = error or exc
            if self.snapshot_future is not None:
                try:
                    self.snapshot_future.result()
                except Exception as exc:
                    error = error or exc
        finally:
            self.raw_pool.shutdown(wait=True)
            self.snapshot_pool.shutdown(wait=True)
        if error is not None:
            raise error
