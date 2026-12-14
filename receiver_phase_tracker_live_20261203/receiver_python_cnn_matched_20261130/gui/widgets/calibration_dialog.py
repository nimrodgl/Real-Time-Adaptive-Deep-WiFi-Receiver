"""
Calibration dialog — runs the full auto sweep in a QThread and displays
progress. On completion, the sweep result is applied to the main window's
default config.

Uses tools/setup_radio.py:full_auto_sweep() as the backing implementation.
The sweep includes: TX/RX gain grid, hardware channel calibration,
sync_short_threshold sweep, and selects the optimal combination by
detection score.
"""

import logging
import sys
import time
from pathlib import Path
from typing import Optional

from PyQt5.QtCore import QObject, QThread, QTimer, pyqtSignal
from PyQt5.QtWidgets import (
    QDialog, QDialogButtonBox, QLabel, QProgressBar, QPushButton,
    QTextEdit, QVBoxLayout,
)

from gui.scale import fs

log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class _CalibrationWorker(QObject):
    """QObject worker that runs full_auto_sweep in a QThread.

    Supports cooperative cancellation via request_cancel(). The sweep checks
    the cancel flag between phases and between iterations within a phase,
    so cancellation takes at most one detection-test duration (~8s) to take
    effect — the current measurement completes before the sweep exits.
    """

    progress_changed = pyqtSignal(str, int, int, str, float)  # phase, step, total, msg, elapsed_s
    finished_ok = pyqtSignal(dict)
    finished_error = pyqtSignal(str)
    cancelled = pyqtSignal()

    def __init__(self, freq_hz: float, sample_rate_hz: float, pps: float):
        super().__init__()
        self._freq_hz = freq_hz
        self._sample_rate_hz = sample_rate_hz
        self._pps = pps
        self._t_start = time.time()
        self._cancel_requested = False

    def request_cancel(self):
        self._cancel_requested = True

    def run(self):
        try:
            from tools.setup_radio import full_auto_sweep, CalibrationCancelled

            def _callback(phase: str, step: int, total: int, message: str):
                elapsed = time.time() - self._t_start
                self.progress_changed.emit(phase, step, total, message, elapsed)

            def _cancel_check():
                return self._cancel_requested

            try:
                result = full_auto_sweep(
                    freq_hz=self._freq_hz,
                    sample_rate_hz=self._sample_rate_hz,
                    pps=self._pps,
                    progress_callback=_callback,
                    cancel_check=_cancel_check,
                )
                self.finished_ok.emit(result)
            except CalibrationCancelled:
                self.cancelled.emit()
        except Exception as exc:
            log.exception("Calibration sweep failed")
            self.finished_error.emit(str(exc))


class CalibrationDialog(QDialog):
    """Modal dialog that runs radio calibration with progress display."""

    PHASE_LABELS = {
        "gain_sweep": "1/3: Gain sweep (persistent session)",
        "gain_detection": "Gain detection",  # legacy — no longer a separate phase
        "calibration": "2/3: Hardware calibration",
        "threshold_sweep": "3/3: Sync threshold sweep",
        "done": "Done",
    }

    # Estimated duration per phase in seconds (used for accurate ETA).
    # Persistent-session design: gain sweep shares one 17s startup across 12
    # combos × ~5s each. Calibration runs one BackendController session (~25s).
    # Threshold sweep restarts for each of 3 thresholds (~22s each) since
    # sync_short has no live setter.
    PHASE_DURATIONS = {
        "gain_sweep": 80,         # 17s startup + 12 × ~5s
        "gain_detection": 0,      # no longer used
        "calibration": 25,        # one BackendController session
        "threshold_sweep": 66,    # 3 × ~22s
        "done": 0,
    }
    TOTAL_EST_SECONDS = sum(PHASE_DURATIONS.values())  # ~171s (~3 min)

    def __init__(self, freq_hz: float = 2_412_000_000,
                 sample_rate_hz: float = 5_000_000,
                 pps: float = 10.0,
                 parent=None):
        super().__init__(parent)
        self.setWindowTitle("Radio Calibration")
        self.setModal(True)
        self.setMinimumWidth(520)

        self._result: Optional[dict] = None
        self._error: Optional[str] = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)

        title = QLabel("Calibrating RF link…")
        title.setStyleSheet(f"{fs('title')}; font-weight: bold; color: #212529;")
        layout.addWidget(title)

        total_min = self.TOTAL_EST_SECONDS // 60
        total_sec = self.TOTAL_EST_SECONDS % 60
        info = QLabel(
            f"Sweeping TX/RX gains, calibrating hardware channel, and tuning\n"
            f"sync threshold. Estimated duration: ~{total_min}m {total_sec}s."
        )
        info.setStyleSheet(f"color: #6c757d; {fs('caption')};")
        info.setWordWrap(True)
        layout.addWidget(info)

        self._phase_label = QLabel("Starting…")
        self._phase_label.setStyleSheet(f"{fs('body')}; font-weight: bold; color: #0d6efd;")
        layout.addWidget(self._phase_label)

        # Elapsed + ETA row
        self._timing_label = QLabel(
            f"Elapsed: 0s   |   Remaining: ~{total_min}m {total_sec}s"
        )
        self._timing_label.setStyleSheet(f"color: #6c757d; {fs('caption')};")
        layout.addWidget(self._timing_label)

        self._progress_bar = QProgressBar()
        self._progress_bar.setMinimum(0)
        self._progress_bar.setMaximum(100)
        self._progress_bar.setValue(0)
        self._progress_bar.setFormat("%p%")
        layout.addWidget(self._progress_bar)

        # Second-by-second ticker to keep the elapsed/ETA display moving
        # between backend progress callbacks (which can be ~10s apart).
        self._last_progress_pct = 0.0
        self._last_progress_time = time.time()
        self._start_time = time.time()
        self._tick_timer = QTimer(self)
        self._tick_timer.setInterval(1000)
        self._tick_timer.timeout.connect(self._on_tick)

        self._detail_label = QLabel("")
        self._detail_label.setStyleSheet(f"color: #495057; {fs('caption')};")
        self._detail_label.setWordWrap(True)
        layout.addWidget(self._detail_label)

        self._log_box = QTextEdit()
        self._log_box.setReadOnly(True)
        self._log_box.setMaximumHeight(140)
        self._log_box.setStyleSheet(
            "QTextEdit { background: #f8f9fa; color: #212529; "
            f"font-family: Consolas, monospace; {fs('caption')}; }}"
        )
        layout.addWidget(self._log_box)

        self._button_box = QDialogButtonBox(QDialogButtonBox.Cancel)
        self._button_box.rejected.connect(self._on_close_clicked)
        self._close_btn: QPushButton = self._button_box.button(QDialogButtonBox.Cancel)
        self._close_btn.setEnabled(True)
        self._close_btn.setText("Cancel")
        layout.addWidget(self._button_box)

        # Worker thread
        self._thread = QThread(self)
        self._worker = _CalibrationWorker(freq_hz, sample_rate_hz, pps)
        self._worker.moveToThread(self._thread)

        self._worker.progress_changed.connect(self._on_progress)
        self._worker.finished_ok.connect(self._on_finished_ok)
        self._worker.finished_error.connect(self._on_finished_error)
        self._worker.cancelled.connect(self._on_cancelled)

        self._thread.started.connect(self._worker.run)

        self._cancel_in_progress = False

    def start(self):
        """Start the calibration sweep."""
        self._start_time = time.time()
        self._last_progress_time = self._start_time
        self._tick_timer.start()
        self._thread.start()

    def get_result(self) -> Optional[dict]:
        """Return the sweep result dict, or None if cancelled/errored."""
        return self._result

    def get_error(self) -> Optional[str]:
        return self._error

    # -- Slots --

    def _on_progress(self, phase: str, step: int, total: int, message: str,
                      elapsed_s: float):
        phase_label = self.PHASE_LABELS.get(phase, phase)
        self._phase_label.setText(phase_label)

        # Time-weighted progress — each phase contributes its estimated
        # duration to the total. Within a phase, progress scales by step/total.
        phases_ordered = ["gain_sweep", "gain_detection", "calibration",
                          "threshold_sweep", "done"]
        completed_time = 0
        for p in phases_ordered:
            if p == phase:
                if total > 0:
                    completed_time += self.PHASE_DURATIONS[p] * (step / total)
                break
            completed_time += self.PHASE_DURATIONS[p]

        pct = 100.0 * completed_time / self.TOTAL_EST_SECONDS
        pct = max(0.0, min(100.0, pct))
        self._last_progress_pct = pct
        self._last_progress_time = time.time()
        self._progress_bar.setValue(int(pct))
        self._update_timing_label()

        self._detail_label.setText(message)
        log_line = f"[{int(elapsed_s):>4d}s] [{phase}] {step}/{total} {message}"
        self._log_box.append(log_line)

    def _on_tick(self):
        """Ticks every second — keeps elapsed/ETA display fresh."""
        self._update_timing_label()

    def _update_timing_label(self):
        """Update the elapsed + remaining time label based on last progress + elapsed."""
        now = time.time()
        elapsed = now - self._start_time
        pct = self._last_progress_pct
        if pct > 1.0:
            # Use actual measured rate to refine ETA
            total_est = elapsed * 100.0 / pct
            remaining = max(0, total_est - elapsed)
        else:
            # Fall back to static estimate until first progress comes in
            remaining = max(0, self.TOTAL_EST_SECONDS - elapsed)

        def _fmt(s: float) -> str:
            s = int(s)
            if s < 60:
                return f"{s}s"
            return f"{s // 60}m {s % 60}s"

        self._timing_label.setText(
            f"Elapsed: {_fmt(elapsed)}   |   Remaining: ~{_fmt(remaining)}"
        )

    def _on_finished_ok(self, result: dict):
        self._tick_timer.stop()
        self._result = result
        self._progress_bar.setValue(100)
        self._phase_label.setText("Calibration complete")
        self._phase_label.setStyleSheet(f"{fs('body')}; font-weight: bold; color: #198754;")
        elapsed = int(time.time() - self._start_time)
        self._timing_label.setText(
            f"Elapsed: {elapsed // 60}m {elapsed % 60}s   |   Done"
        )

        tx_atten = -result.get("tx_gain_db", 0)
        rx_gain = result.get("rx_gain_db", 0)
        threshold = result.get("sync_short_threshold", 0)
        power = result.get("measured_power_dbfs", 0)
        summary = (
            f"TX atten: {tx_atten:.0f} dB   "
            f"RX gain: {rx_gain:.0f} dB   "
            f"Threshold: {threshold:.2f}   "
            f"Power: {power:.1f} dBFS"
        )
        self._detail_label.setText(summary)
        self._detail_label.setStyleSheet(f"color: #198754; {fs('label')}; font-weight: bold;")

        self._thread.quit()
        self._thread.wait()

        self._close_btn.setText("Apply and Close")
        self._close_btn.setEnabled(True)

    def _on_finished_error(self, err: str):
        self._tick_timer.stop()
        self._error = err
        self._phase_label.setText("Calibration failed")
        self._phase_label.setStyleSheet(f"{fs('body')}; font-weight: bold; color: #dc3545;")
        self._detail_label.setText(err)
        self._detail_label.setStyleSheet(f"color: #dc3545; {fs('label')};")
        self._thread.quit()
        self._thread.wait()
        self._close_btn.setText("Close")
        self._close_btn.setEnabled(True)

    def _on_close_clicked(self):
        # If calibration already finished (success or error), treat as close.
        if self._result is not None:
            self.accept()
            return
        if self._error is not None:
            self.reject()
            return

        # Still running — request cooperative cancellation.
        if self._cancel_in_progress:
            return  # already requested, ignore further clicks
        self._cancel_in_progress = True
        self._worker.request_cancel()
        self._close_btn.setEnabled(False)
        self._close_btn.setText("Cancelling…")
        self._phase_label.setText("Cancelling — finishing current measurement")
        self._phase_label.setStyleSheet(f"{fs('body')}; font-weight: bold; color: #fd7e14;")
        self._detail_label.setText(
            "Cancellation requested. The current measurement will finish "
            "(may take up to ~25s), then the sweep will stop."
        )

    def _on_cancelled(self):
        """Called when the worker confirms cancellation."""
        self._tick_timer.stop()
        self._phase_label.setText("Calibration cancelled")
        self._phase_label.setStyleSheet(f"{fs('body')}; font-weight: bold; color: #fd7e14;")
        elapsed = int(time.time() - self._start_time)
        self._timing_label.setText(
            f"Elapsed: {elapsed // 60}m {elapsed % 60}s   |   Cancelled"
        )
        self._detail_label.setText("No settings were changed.")
        self._thread.quit()
        self._thread.wait()
        self._close_btn.setEnabled(True)
        self._close_btn.setText("Close")

    def closeEvent(self, event):
        if self._thread.isRunning():
            event.ignore()
            return
        super().closeEvent(event)
