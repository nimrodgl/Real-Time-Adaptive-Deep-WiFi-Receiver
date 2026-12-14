"""
Process health monitor — subprocess liveness polling.

Stage 2 scope: poll subprocess handles via proc.poll().
Real IPC heartbeats are deferred to a later stage.
"""

import logging
import subprocess
import time
from typing import Dict

from contracts.enums import ProcessState
from contracts.models import ProcessHealthStatus

log = logging.getLogger(__name__)


class HealthMonitor:
    """Tracks liveness of TX and RX subprocesses."""

    def __init__(self) -> None:
        self._procs: Dict[str, subprocess.Popen] = {}

    def register(self, name: str, proc: subprocess.Popen) -> None:
        self._procs[name] = proc
        log.info("Health monitor: registered %s (PID %d)", name, proc.pid)

    def unregister(self, name: str) -> None:
        self._procs.pop(name, None)

    def poll(self, name: str) -> ProcessHealthStatus:
        """Poll a registered process and return its health status."""
        proc = self._procs.get(name)
        if proc is None:
            return ProcessHealthStatus(
                process_name=name,
                state=ProcessState.UNKNOWN,
                last_heartbeat_s=time.time(),
                error_message="Not registered",
            )

        rc = proc.poll()
        if rc is None:
            state = ProcessState.RUNNING
            error = None
        elif rc == 0:
            state = ProcessState.STOPPED
            error = None
        else:
            state = ProcessState.ERROR
            error = f"Exit code {rc}"

        return ProcessHealthStatus(
            process_name=name,
            state=state,
            last_heartbeat_s=time.time(),
            error_message=error,
        )

    def poll_all(self) -> Dict[str, ProcessHealthStatus]:
        return {name: self.poll(name) for name in self._procs}
