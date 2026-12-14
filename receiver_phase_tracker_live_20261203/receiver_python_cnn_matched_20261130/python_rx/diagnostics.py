# SPDX-License-Identifier: MIT
"""Coalesced diagnostic snapshots; file sharing never blocks packet reception."""
import json
from pathlib import Path
import queue
import threading
import time

def atomic_json(path,value):
    path=Path(path)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2),encoding='utf8')
    for attempt in range(20):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt==19:
                raise
            time.sleep(.005)

class DiagnosticWriter:
    def __init__(self,path):
        self.path=path
        self.pending=queue.Queue(maxsize=1)
        self.closed=threading.Event()
        self.failures=0
        self.error=None
        self.thread=threading.Thread(target=self._write,daemon=True,name='python-rx-diagnostics')
        self.thread.start()

    def submit(self,value):
        try:
            self.pending.put_nowait(value)
        except queue.Full:
            try:
                self.pending.get_nowait()
            except queue.Empty:
                pass
            self.pending.put_nowait(value)

    def _write(self):
        while not self.closed.is_set() or not self.pending.empty():
            try:
                value=self.pending.get(timeout=.1)
            except queue.Empty:
                continue
            try:
                atomic_json(self.path,value)
                self.failures=0
                self.error=None
            except OSError as exc:
                self.failures+=1
                self.error=repr(exc)

    def close(self):
        self.closed.set()
        self.thread.join(timeout=3)
        if self.thread.is_alive() or self.error:
            raise RuntimeError('Cannot publish final RX diagnostics: '+str(self.error))
