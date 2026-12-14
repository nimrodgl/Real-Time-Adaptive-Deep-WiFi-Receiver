"""
Startup progress bar — single unified loading bar for the full startup sequence.

One continuous bar from Start press to warmup complete, driven by wall-clock
time capped at hard_cap_s (default 45s). MainWindow updates the phase label
as the startup progresses through stages:
  1. "Starting backend..."
  2. "Starting radio... Xs / ~Ys"
  3. "Stabilizing radio... Xs remaining"
  4. stop() — hides the widget

The bar fills linearly: elapsed / hard_cap_s. MainWindow owns the full
lifecycle and calls set_phase() to update the label text.
"""

import logging
import time

from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QLabel, QProgressBar, QVBoxLayout, QWidget

from gui.scale import fs, ui_scale

log = logging.getLogger(__name__)


class StartupProgressBar(QWidget):
    """Unified startup loading bar: one continuous fill over the full wait."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._start_time: float = 0.0
        self._hard_cap_s: float = 45.0
        self._timer = QTimer(self)
        self._timer.setInterval(200)
        self._timer.timeout.connect(self._tick)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        self._label = QLabel("Starting backend...")
        self._label.setWordWrap(True)
        self._label.setStyleSheet(
            f"{fs('caption')}; color: #6c757d; background: transparent;"
        )
        layout.addWidget(self._label)

        self._bar = QProgressBar()
        self._bar.setMinimum(0)
        self._bar.setMaximum(1000)
        self._bar.setValue(0)
        self._bar.setTextVisible(False)
        self._bar.setFixedHeight(8)
        self._bar.setStyleSheet("""
            QProgressBar {
                background: #e9ecef;
                border: none;
                border-radius: 4px;
            }
            QProgressBar::chunk {
                background: #3498db;
                border-radius: 4px;
            }
        """)
        layout.addWidget(self._bar)

        self.refresh_ui_scale()
        self.hide()

    def start_unified(self, hard_cap_s: float = 45.0) -> None:
        """Show the bar and start filling based on wall-clock time.

        Called once when Start is pressed. The bar fills linearly from 0%
        to 100% over hard_cap_s seconds.
        """
        self._start_time = time.monotonic()
        self._hard_cap_s = hard_cap_s
        self._bar.setValue(0)
        self._label.setText("Starting backend...")
        self.refresh_ui_scale()
        self._timer.start()
        self.show()

    def set_phase(self, text: str) -> None:
        """Update the label text to reflect the current startup phase."""
        self._label.setText(text)
        self.refresh_ui_scale()

    def stop(self) -> None:
        """Stop the timer and hide the widget. Called by MainWindow only."""
        self._timer.stop()
        self.hide()

    def _tick(self) -> None:
        elapsed = time.monotonic() - self._start_time
        fraction = min(elapsed / self._hard_cap_s, 1.0)
        self._bar.setValue(int(fraction * 1000))

    def refresh_ui_scale(self) -> None:
        self._label.setStyleSheet(
            f"{fs('caption')}; color: #6c757d; background: transparent;"
        )
        self._label.setMinimumHeight(max(20, int(round(28 * ui_scale()))))
        self._bar.setFixedHeight(max(6, int(round(8 * ui_scale()))))
