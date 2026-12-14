"""
Snapshot poller — reads metrics_snapshot.json at ~1 Hz via QTimer.

Emits a Qt signal with the parsed dict whenever snapshot_seq changes.
The GUI never writes to or modifies the snapshot file.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

from PyQt5.QtCore import QObject, QTimer, pyqtSignal

log = logging.getLogger(__name__)


class SnapshotPoller(QObject):
    """Polls metrics_snapshot.json and emits new_snapshot on change."""

    new_snapshot = pyqtSignal(dict)

    def __init__(self, poll_interval_ms: int = 500, parent=None):
        super().__init__(parent)
        self._snap_path: Optional[Path] = None
        self._last_seq: int = -1
        self._last_file_signature = None
        self._timer = QTimer(self)
        self._timer.setInterval(poll_interval_ms)
        self._timer.timeout.connect(self._poll)

    def set_run_folder(self, run_folder: Path) -> None:
        """Set the run folder to poll. Resets sequence tracking."""
        self._snap_path = run_folder / "metrics_snapshot.json"
        self._last_seq = -1
        self._last_file_signature = None

    def start(self) -> None:
        if self._snap_path is not None:
            self._timer.start()

    def stop(self) -> None:
        self._timer.stop()

    def _poll(self) -> None:
        if self._snap_path is None:
            log.debug("[POLL] no snap_path set")
            return
        snap = self._load()
        if snap is None:
            log.debug("[POLL] file unchanged or unreadable: %s", self._snap_path)
            return
        seq = snap.get("snapshot_seq", 0)
        if seq == self._last_seq:
            return
        log.info("[POLL] new seq=%s (prev=%s), emitting snapshot", seq, self._last_seq)
        self._last_seq = seq
        self.new_snapshot.emit(snap)

    def _load(self) -> Optional[Dict[str, Any]]:
        try:
            stat = self._snap_path.stat()
            signature = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
            if signature == self._last_file_signature:
                return None
            snapshot = json.loads(self._snap_path.read_text(encoding="utf-8"))
            self._last_file_signature = signature
            return snapshot
        except (json.JSONDecodeError, OSError):
            # A replacement may fail briefly or reuse a timestamp/size pair.
            # Never let the last good file signature mask a later retry.
            self._last_file_signature = None
            return None
