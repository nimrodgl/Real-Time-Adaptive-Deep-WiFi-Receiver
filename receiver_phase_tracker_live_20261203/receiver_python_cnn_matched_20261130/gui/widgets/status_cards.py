"""
Top-row status cards â€” maps to the reference GUI's top card strip.

Cards:
  1. Start/Stop      â€” LIVE (controls backend subprocess)
  2. Backend Status   â€” LIVE (derived from session state, not hardware probe)
  3. Training        â€” DISABLED placeholder
  4. Channel SNR     â€” LIVE (from metrics_snapshot current_snr_db)
  5. Frame/BER Count â€” LIVE (from metrics_snapshot)
"""

import logging


import numpy as np
from gui.plotting import pg

from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QLineEdit, QPushButton, QSizePolicy,
    QVBoxLayout, QWidget,
)

log = logging.getLogger(__name__)

from contracts.hardware import PLUTO_HOST
from gui.scale import fs, ui_scale
from gui.snr import finite_snr_db, per_symbol_awgn_estimate_db, snr_hover_lines, SNR_CONVENTION_TOOLTIP


def _observed_constellation_classes(points: np.ndarray, ideal: np.ndarray) -> np.ndarray:
    """Assign colors by the nearest ideal point to each displayed sample."""
    distances = np.sum(
        (points[:, None, :] - ideal[None, :, :]) ** 2, axis=2
    )
    return np.argmin(distances, axis=1)
from gui.widgets.startup_progress import StartupProgressBar


# ---------------------------------------------------------------------------
# Shared card styling
# ---------------------------------------------------------------------------

_CARD_STYLE = """
QFrame.StatusCard {
    background: white;
    border: 1px solid #dde1e6;
    border-radius: 8px;
    padding: 8px 12px;
}
"""

_DISABLED_VALUE_STYLE = ""
_LIVE_VALUE_STYLE = ""
_LABEL_STYLE = ""
_CARD_TITLE_STYLE = ""
_DISABLED_CARD_TITLE_STYLE = ""
_BER_SCAN_IDLE_STYLE = ""
_BER_SCAN_ACTIVE_STYLE = ""
_TOGGLE_ON_STYLE = ""
_TOGGLE_OFF_STYLE = ""


def _refresh_style_globals() -> None:
    global _DISABLED_VALUE_STYLE
    global _LIVE_VALUE_STYLE
    global _LABEL_STYLE
    global _CARD_TITLE_STYLE
    global _DISABLED_CARD_TITLE_STYLE
    global _BER_SCAN_IDLE_STYLE
    global _BER_SCAN_ACTIVE_STYLE
    global _TOGGLE_ON_STYLE
    global _TOGGLE_OFF_STYLE

    _DISABLED_VALUE_STYLE = f"color: #adb5bd; {fs('value')}; font-weight: bold;"
    _LIVE_VALUE_STYLE = f"color: #212529; {fs('value')}; font-weight: bold;"
    _LABEL_STYLE = (
        f"color: #6c757d; {fs('label')}; font-weight: bold; text-transform: uppercase;"
    )
    _CARD_TITLE_STYLE = f"{fs('title')}; font-weight: bold; color: #212529;"
    _DISABLED_CARD_TITLE_STYLE = f"{fs('title')}; font-weight: bold; color: #adb5bd;"
    _BER_SCAN_IDLE_STYLE = (
        f"{fs('body')}; padding: 8px 12px; background: #007bff; color: white; "
        "border: none; border-radius: 4px; font-weight: bold;"
    )
    _BER_SCAN_ACTIVE_STYLE = (
        f"{fs('body')}; padding: 8px 12px; background: #dc3545; color: white; "
        "border: none; border-radius: 4px; font-weight: bold;"
    )
    _TOGGLE_ON_STYLE = (
        f"{fs('body')}; padding: 8px 12px; background: #28a745; color: white; "
        "border: none; border-radius: 4px; font-weight: bold;"
    )
    _TOGGLE_OFF_STYLE = (
        f"{fs('body')}; padding: 8px 12px; background: #6c757d; color: white; "
        "border: none; border-radius: 4px; font-weight: bold;"
    )


_refresh_style_globals()




# ---------------------------------------------------------------------------
# StartStopCard â€” LIVE
# ---------------------------------------------------------------------------

class StartStopCard(QFrame):
    """Start / Stop buttons with state-aware enable/disable."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.state = "idle"
        self.setObjectName("StatusCard")
        self.setProperty("class", "StatusCard")
        self.setStyleSheet(_CARD_STYLE)
        self.setFrameShape(QFrame.StyledPanel)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 6, 10, 6)
        self._layout = layout
        self.btn_start = QPushButton("START")
        self.btn_start.setMinimumHeight(26)
        self.btn_start.setStyleSheet(
            "QPushButton { background: #2ecc71; color: white; border: none; "
            f"border-radius: 3px; padding: 2px 14px; font-weight: bold; {fs('value')}; }}"
            "QPushButton:hover { background: #27ae60; }"
            "QPushButton:disabled { background: #95d5b2; }"
        )
        self.btn_stop = QPushButton("STOP")
        self.btn_stop.setMinimumHeight(26)
        self.btn_stop.setStyleSheet(
            "QPushButton { background: #e74c3c; color: white; border: none; "
            f"border-radius: 3px; padding: 2px 14px; font-weight: bold; {fs('value')}; }}"
            "QPushButton:hover { background: #c0392b; }"
            "QPushButton:disabled { background: #f5a5a0; }"
        )
        self.btn_stop.setEnabled(False)
        layout.addWidget(self.btn_start)
        layout.addWidget(self.btn_stop)

        # Calibrate button â€” runs full auto sweep to find optimal TX/RX gains
        # and sync threshold for the current RF path (cable or OTA).
        self.btn_calibrate = QPushButton("CALIBRATE RADIO")
        self.btn_calibrate.setMinimumHeight(24)
        self.btn_calibrate.setStyleSheet(
            "QPushButton { background: #3498db; color: white; border: none; "
            f"border-radius: 3px; padding: 2px 10px; font-weight: bold; {fs('body')}; }}"
            "QPushButton:hover { background: #2980b9; }"
            "QPushButton:disabled { background: #a6cef0; }"
        )
        self.btn_calibrate.setToolTip(
            "Auto-sweep TX/RX gains and sync threshold. "
            "Takes 5-10 minutes. Writes calibration/hardware_channel.npz."
        )
        layout.addWidget(self.btn_calibrate)

        self.startup_progress = StartupProgressBar()
        layout.addWidget(self.startup_progress)
        self.startup_progress.hide()
        self.refresh_ui_scale()

    def set_state(self, state: str) -> None:
        """Update button enable/disable based on session state."""
        self.state = str(state)
        if state in ("idle", "stopped", "error"):
            self.btn_start.setEnabled(True)
            self.btn_stop.setEnabled(False)
            self.btn_calibrate.setEnabled(True)
            self.btn_calibrate.show()
            self.startup_progress.hide()
        elif state == "starting":
            self.btn_start.setEnabled(False)
            self.btn_stop.setEnabled(True)
            self.btn_calibrate.setEnabled(False)
            self.btn_calibrate.hide()
            self.startup_progress.show()
        elif state == "running":
            self.btn_start.setEnabled(False)
            self.btn_stop.setEnabled(True)
            self.btn_calibrate.setEnabled(False)
            self.btn_calibrate.hide()
            self.startup_progress.hide()
        elif state == "stopping":
            self.btn_start.setEnabled(False)
            self.btn_stop.setEnabled(False)
            self.btn_calibrate.setEnabled(False)
            self.btn_calibrate.hide()
            self.startup_progress.hide()

    def refresh_ui_scale(self) -> None:
        _refresh_style_globals()
        self._layout.setContentsMargins(10, 6, 10, 6)
        self._layout.setSpacing(max(4, int(round(6 * ui_scale()))))
        btn_height = max(22, int(round(26 * ui_scale())))
        self.btn_start.setMinimumHeight(btn_height)
        self.btn_stop.setMinimumHeight(btn_height)
        self.btn_calibrate.setMinimumHeight(max(20, int(round(24 * ui_scale()))))
        self.btn_start.setStyleSheet(
            "QPushButton { background: #2ecc71; color: white; border: none; "
            f"border-radius: 3px; padding: 2px 14px; font-weight: bold; {fs('value')}; }}"
            "QPushButton:hover { background: #27ae60; }"
            "QPushButton:disabled { background: #95d5b2; }"
        )
        self.btn_stop.setStyleSheet(
            "QPushButton { background: #e74c3c; color: white; border: none; "
            f"border-radius: 3px; padding: 2px 14px; font-weight: bold; {fs('value')}; }}"
            "QPushButton:hover { background: #c0392b; }"
            "QPushButton:disabled { background: #f5a5a0; }"
        )
        self.btn_calibrate.setStyleSheet(
            "QPushButton { background: #3498db; color: white; border: none; "
            f"border-radius: 3px; padding: 2px 10px; font-weight: bold; {fs('body')}; }}"
            "QPushButton:hover { background: #2980b9; }"
            "QPushButton:disabled { background: #a6cef0; }"
        )
        self.btn_calibrate.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.startup_progress.refresh_ui_scale()


# ---------------------------------------------------------------------------
# DisabledCard â€” placeholder for SDR Link, Training, SNR
# ---------------------------------------------------------------------------

class DisabledCard(QFrame):
    """A card that shows a title and N/A value, visually greyed out."""

    def __init__(self, group_label: str, title: str, placeholder: str = "N/A",
                 tooltip: str = "Available in a future phase", parent=None):
        super().__init__(parent)
        self.setObjectName("StatusCard")
        self.setProperty("class", "StatusCard")
        self.setStyleSheet(_CARD_STYLE)
        self.setFrameShape(QFrame.StyledPanel)
        self.setToolTip(tooltip)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 6, 10, 6)
        self._layout = layout

        self._header = QLabel(group_label)
        self._header.setStyleSheet(_LABEL_STYLE)
        layout.addWidget(self._header)

        self._title_label = QLabel(title)
        self._title_label.setStyleSheet(_DISABLED_CARD_TITLE_STYLE)
        layout.addWidget(self._title_label)

        self._value_label = QLabel(placeholder)
        self._value_label.setStyleSheet(_DISABLED_VALUE_STYLE)
        layout.addWidget(self._value_label)

        self.setEnabled(False)
        self.refresh_ui_scale()

    def refresh_ui_scale(self) -> None:
        _refresh_style_globals()
        self._header.setStyleSheet(_LABEL_STYLE)
        self._title_label.setStyleSheet(_DISABLED_CARD_TITLE_STYLE)
        self._value_label.setStyleSheet(_DISABLED_VALUE_STYLE)


# ---------------------------------------------------------------------------
# SnrCard â€” LIVE (from metrics_snapshot current_snr_db)
# ---------------------------------------------------------------------------

class SnrCard(QFrame):
    """Show the recorded LTF metric and a separate AWGN-only approximation."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("StatusCard")
        self.setProperty("class", "StatusCard")
        self.setStyleSheet(_CARD_STYLE)
        self.setFrameShape(QFrame.StyledPanel)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 6, 10, 6)
        self._layout = layout

        self._header = QLabel("CHANNEL")
        self._header.setStyleSheet(_LABEL_STYLE)
        layout.addWidget(self._header)

        self.setToolTip(SNR_CONVENTION_TOOLTIP)
        self._title = QLabel("LTF SNR (input)")
        self._title.setStyleSheet(_CARD_TITLE_STYLE)
        layout.addWidget(self._title)

        self._value_label = QLabel("N/A")
        self._value_label.setStyleSheet(_LIVE_VALUE_STYLE)
        layout.addWidget(self._value_label)

        self._eff_title = QLabel("LTF SNR (applied)")
        self._eff_title.setStyleSheet(f"{fs('body')}; font-weight: bold; color: #495057;")
        layout.addWidget(self._eff_title)

        self._eff_value_label = QLabel("N/A")
        self._eff_value_label.setStyleSheet(
            f"{fs('value_sm')}; font-weight: bold; color: #495057;"
        )
        layout.addWidget(self._eff_value_label)
        self._awgn_value_label = QLabel("Symbol approx.: N/A")
        layout.addWidget(self._awgn_value_label)
        self.refresh_ui_scale()

    def update_snr(self, snr_db, effective_snr_db=None) -> None:
        """Update displayed SNR values. Pass None to show N/A."""
        snr_db = finite_snr_db(snr_db)
        effective_snr_db = finite_snr_db(effective_snr_db)
        if snr_db is not None:
            self._value_label.setText(f"{snr_db:.1f} dB")
        else:
            self._value_label.setText("N/A")
        if effective_snr_db is not None:
            self._eff_value_label.setText(f"{effective_snr_db:.1f} dB")
        else:
            self._eff_value_label.setText("N/A")
        self._value_label.setToolTip("\n".join(snr_hover_lines(snr_db)))
        self._eff_value_label.setToolTip("\n".join(snr_hover_lines(effective_snr_db)))
        displayed = effective_snr_db if effective_snr_db is not None else snr_db
        estimate = displayed - 0.90176630349088 if displayed is not None else None
        self._awgn_value_label.setText(
            "20 MHz (white-noise approx.): " +
            (f"{estimate:.1f} dB" if estimate is not None else "N/A")
        )
        self._awgn_value_label.setToolTip(
            "Uses the applied LTF SNR when available, otherwise the input LTF SNR. "
            + SNR_CONVENTION_TOOLTIP
        )

    def refresh_ui_scale(self) -> None:
        _refresh_style_globals()
        self._header.setStyleSheet(_LABEL_STYLE)
        self._title.setStyleSheet(_CARD_TITLE_STYLE)
        self._value_label.setStyleSheet(_LIVE_VALUE_STYLE)
        self._eff_title.setStyleSheet(f"{fs('body')}; font-weight: bold; color: #495057;")
        self._eff_value_label.setStyleSheet(
            f"{fs('value_sm')}; font-weight: bold; color: #495057;"
        )
        self._awgn_value_label.setStyleSheet(f"{fs('caption')}; color: #495057;")

    def update_preamble(self, measurement):
        """Corrected common input quality; smoothing is display-only."""
        if not measurement:
            self._title.setText('LTF SNR (input)')
            self._eff_title.setText('LTF SNR (applied)')
            return
        self._title.setText('LTF SNR (instantaneous)')
        count=int(measurement.get('packets',0))
        window=int(measurement.get('window_packets',10))
        self._eff_title.setText(f'LTF SNR ({count}/{window} packets)')
        for label,key in ((self._value_label,'instantaneous_active_esn0_db'),
                          (self._eff_value_label,'smoothed_active_esn0_db')):
            value=finite_snr_db(measurement.get(key))
            label.setText(f'{value:.1f} dB' if value is not None else 'N/A')
            label.setToolTip('Corrected active-carrier Es/N0 from both LTFs. '
                'Ten-packet display pools linear signal/noise powers; sweep points pool their own 100 packets. '
                'STF supports synchronization and repeatability diagnostics; no STF/LTF noise fusion.')
        full=finite_snr_db(measurement.get('smoothed_full_20mhz_snr_db'))
        self._awgn_value_label.setText('20 MHz (white-noise approx.): '+
            (f'{full:.1f} dB' if full is not None else 'N/A'))
        self._awgn_value_label.setToolTip('Active-carrier SNR + 10log10(52/64); '
            'requires approximately white noise. Not calibrated Galaxy S25 SNR.')
        self.setToolTip(self._value_label.toolTip())


# ---------------------------------------------------------------------------
# SdrLinkCard â€” SDR connectivity + backend session state
# ---------------------------------------------------------------------------

# Backend session state â†’ (display text, color).
_STATE_DISPLAY = {
    "starting": ("Starting...", "#f39c12"),
    "running":  ("Active",      "#27ae60"),
    "stopping": ("Stopping...", "#f39c12"),
    "idle":     ("Idle",        "#6c757d"),
    "stopped":  ("Idle",        "#6c757d"),
    "error":    ("Error",       "#e74c3c"),
}

# PlutoSDR+ host â€” imported from contracts.hardware (single source of truth).
# Edit contracts/hardware.py:PLUTO_HOST to change for a different PC.
_SDR_HOST = PLUTO_HOST
_SDR_PING_TIMEOUT_MS = 1000
_SDR_PROBE_INTERVAL_MS = 5000


def probe_sdr_connected() -> bool:
    """Check if the PlutoSDR+ is reachable via ICMP ping to the configured host.

    TCP connect is unreliable on Windows â€” the USB Ethernet adapter can
    accept connections even when the SDR is powered off or disconnected.
    Ping is fast (~1 ms) and authoritative.
    """
    import subprocess
    try:
        result = subprocess.run(
            ["ping", "-n", "1", "-w", str(_SDR_PING_TIMEOUT_MS), _SDR_HOST],
            capture_output=True,
            timeout=(_SDR_PING_TIMEOUT_MS / 1000) + 2,
        )
        return result.returncode == 0
    except (subprocess.TimeoutExpired, OSError):
        return False


class SdrLinkCard(QFrame):
    """SDR connectivity indicator + backend session state.

    When idle: probes the PlutoSDR+ every 5s and shows Connected/Disconnected.
    When a session is active: shows backend state (Starting, Active, etc.).
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("StatusCard")
        self.setProperty("class", "StatusCard")
        self.setStyleSheet(_CARD_STYLE)
        self.setFrameShape(QFrame.StyledPanel)
        self._session_active = False
        self._sdr_connected = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 6, 10, 6)
        self._layout = layout

        self._header = QLabel("SDR LINK")
        self._header.setStyleSheet(_LABEL_STYLE)
        layout.addWidget(self._header)

        self._title = QLabel("PlutoSDR+ Status")
        self._title.setStyleSheet(_CARD_TITLE_STYLE)
        layout.addWidget(self._title)

        self._value_label = QLabel("Checking...")
        self._value_label.setStyleSheet(
            f"color: #6c757d; {fs('value')}; font-weight: bold;"
        )
        layout.addWidget(self._value_label)

        # Periodic SDR probe (runs only when idle)
        self._probe_timer = QTimer(self)
        self._probe_timer.setInterval(_SDR_PROBE_INTERVAL_MS)
        self._probe_timer.timeout.connect(self._do_probe)
        self._probe_timer.start()
        # Initial probe on next event loop tick
        QTimer.singleShot(500, self._do_probe)
        self.refresh_ui_scale()

    @property
    def sdr_connected(self) -> bool:
        """Last known SDR connectivity state."""
        return self._sdr_connected

    def update_state(self, state: str) -> None:
        """Update display from backend session state string.

        During an active session, shows session state.
        When idle/stopped, resumes SDR probing.
        """
        if state in ("starting", "running", "stopping"):
            self._session_active = True
            self._probe_timer.stop()
            text, color = _STATE_DISPLAY[state]
            self._value_label.setText(text)
            self._value_label.setStyleSheet(
                f"color: {color}; {fs('value')}; font-weight: bold;"
            )
        elif state in ("idle", "stopped", "error"):
            self._session_active = False
            if state == "error":
                self._value_label.setText("Error")
                self._value_label.setStyleSheet(
                    f"color: #e74c3c; {fs('value')}; font-weight: bold;"
                )
            # Resume probing
            if not self._probe_timer.isActive():
                self._probe_timer.start()
                QTimer.singleShot(500, self._do_probe)

    def _do_probe(self) -> None:
        """Probe SDR and update display (only when idle)."""
        if self._session_active:
            return
        self._sdr_connected = probe_sdr_connected()
        if self._sdr_connected:
            self._value_label.setText("Connected")
            self._value_label.setStyleSheet(
                f"color: #27ae60; {fs('value')}; font-weight: bold;"
            )
        else:
            self._value_label.setText("Disconnected")
            self._value_label.setStyleSheet(
                f"color: #e74c3c; {fs('value')}; font-weight: bold;"
            )

    def refresh_ui_scale(self) -> None:
        _refresh_style_globals()
        self._header.setStyleSheet(_LABEL_STYLE)
        self._title.setStyleSheet(_CARD_TITLE_STYLE)
        current_text = self._value_label.text()
        if current_text == "Connected":
            color = "#27ae60"
        elif current_text in {"Disconnected", "Error"}:
            color = "#e74c3c"
        elif current_text in {"Starting...", "Stopping..."}:
            color = "#f39c12"
        elif current_text == "Active":
            color = "#27ae60"
        else:
            color = "#6c757d"
        self._value_label.setStyleSheet(
            f"color: {color}; {fs('value')}; font-weight: bold;"
        )


# ---------------------------------------------------------------------------
# TopCardsRow â€” assembles top cards
# ---------------------------------------------------------------------------

class TrainingCard(QFrame):
    """Training toggle card â€” user-controlled enable/disable for AI online training."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("StatusCard")
        self.setProperty("class", "StatusCard")
        self.setStyleSheet(_CARD_STYLE)
        self.setFrameShape(QFrame.StyledPanel)
        self._enabled = True  # local UI state (immediate feedback)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 6, 10, 6)
        self._layout = layout

        self._header = QLabel("AI TRAINING")
        self._header.setStyleSheet(_LABEL_STYLE)
        layout.addWidget(self._header)

        self._title = QLabel("Online Learning")
        self._title.setStyleSheet(_CARD_TITLE_STYLE)
        layout.addWidget(self._title)

        self._value_label = QLabel("Enabled")
        self._value_label.setStyleSheet(
            f"{fs('value')}; font-weight: bold; color: #28a745;"
        )
        layout.addWidget(self._value_label)

        self.btn_toggle = QPushButton("Disable")
        self.btn_toggle.setMinimumHeight(24)
        self.btn_toggle.setStyleSheet(
            "QPushButton { background: #6c757d; color: white; border: none; "
            f"border-radius: 3px; padding: 2px 10px; font-weight: bold; {fs('body')}; }}"
            "QPushButton:hover { background: #5a6268; }"
        )
        self.btn_toggle.clicked.connect(self._on_toggle)
        layout.addWidget(self.btn_toggle)

        # Callback set by main_window to write the signal file
        self._toggle_callback = None
        self.refresh_ui_scale()

    @property
    def training_enabled(self) -> bool:
        return self._enabled

    def set_toggle_callback(self, cb):
        """Set callback(enabled: bool) invoked on toggle."""
        self._toggle_callback = cb

    def _on_toggle(self) -> None:
        self._enabled = not self._enabled
        self._update_display()
        if self._toggle_callback is not None:
            self._toggle_callback(self._enabled)

    def _update_display(self) -> None:
        if self._enabled:
            self._value_label.setText("Enabled")
            self._value_label.setStyleSheet(
                f"{fs('value')}; font-weight: bold; color: #28a745;"
            )
            self.btn_toggle.setText("Disable")
        else:
            self._value_label.setText("Disabled")
            self._value_label.setStyleSheet(
                f"{fs('value')}; font-weight: bold; color: #e74c3c;"
            )
            self.btn_toggle.setText("Enable")


    def update_from_snapshot(self, snap: dict) -> None:
        """Sync button state to the backend's authoritative value.

        Called every snapshot tick so that any drift between local UI state
        and backend state (e.g. after a subprocess restart) is corrected
        within ~500 ms.
        """
        backend_state = snap.get("ai_training_enabled")
        if backend_state is None:
            return
        if bool(backend_state) != self._enabled:
            self._enabled = bool(backend_state)
            self._update_display()

    def refresh_ui_scale(self) -> None:
        _refresh_style_globals()
        self._header.setStyleSheet(_LABEL_STYLE)
        self._title.setStyleSheet(_CARD_TITLE_STYLE)
        self.btn_toggle.setMinimumHeight(max(20, int(round(24 * ui_scale()))))
        self.btn_toggle.setStyleSheet(
            "QPushButton { background: #6c757d; color: white; border: none; "
            f"border-radius: 3px; padding: 2px 10px; font-weight: bold; {fs('body')}; }}"
            "QPushButton:hover { background: #5a6268; }"
        )
        self._update_display()


class AiPipelineCard(QFrame):
    """Show paired AI coverage while inference is active."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("StatusCard")
        self.setProperty("class", "StatusCard")
        self.setStyleSheet(_CARD_STYLE)
        self.setFrameShape(QFrame.StyledPanel)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 6, 10, 6)
        self._layout = layout

        self._header = QLabel("AI PIPELINE")
        self._header.setStyleSheet(_LABEL_STYLE)
        layout.addWidget(self._header)

        self._title = QLabel("Coverage")
        self._title.setStyleSheet(_CARD_TITLE_STYLE)
        layout.addWidget(self._title)

        self._coverage_label = QLabel("N/A")
        self._coverage_label.setStyleSheet(_LIVE_VALUE_STYLE)
        layout.addWidget(self._coverage_label)
        self.refresh_ui_scale()

    def update_pipeline(self, availability: float, tuning: bool = False) -> None:
        if tuning:
            self._coverage_label.setText("Tuning")
        elif availability is not None:
            pct = availability * 100.0
            self._coverage_label.setText(f"{pct:.1f}%")
        else:
            self._coverage_label.setText("N/A")

    def refresh_ui_scale(self) -> None:
        _refresh_style_globals()
        self._header.setStyleSheet(_LABEL_STYLE)
        self._title.setStyleSheet(_CARD_TITLE_STYLE)
        self._coverage_label.setStyleSheet(_LIVE_VALUE_STYLE)


class TxPacketTextCard(QFrame):
    """Editable transmitter text for the first packet in the TX loop."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("StatusCard")
        self.setProperty("class", "StatusCard")
        self.setStyleSheet(_CARD_STYLE)
        self.setFrameShape(QFrame.StyledPanel)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 6, 10, 6)
        self._layout = layout

        self._header = QLabel("TRANSMITTER")
        layout.addWidget(self._header)

        self._title = QLabel("TX Packet")
        layout.addWidget(self._title)

        self._input = QLineEdit()
        self._input.setPlaceholderText("Enter text for packet 0")
        self._input.setText(
            "This is a wifi AI receiver demo, based on  BONG and demonstrates "
            "the performance of LS, CNN-SGD and CNN-BONG"
        )
        self._input.setCursorPosition(0)
        layout.addWidget(self._input)

        self._note = QLabel("")
        self._note.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self._note_full_text = ""
        layout.addWidget(self._note)
        self._set_fallback_preview()
        self.refresh_ui_scale()

    @property
    def packet_text(self) -> str:
        return self._input.text().strip()

    def _set_fallback_preview(self) -> None:
        self._set_preview("Waiting for decoded payload...")

    def _set_preview(self, text: str) -> None:
        self._note_full_text = text
        self._note.setToolTip(text)
        self._render_preview()

    def _render_preview(self) -> None:
        available = max(0, self._note.width() - 2)
        self._note.setText(self._note.fontMetrics().elidedText(
            self._note_full_text, Qt.ElideRight, available))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._render_preview()

    def update_from_snapshot(self, snap: dict) -> None:
        payload_text = str(snap.get("latest_decoded_payload_text", "") or "").strip()
        if snap.get('arm_frontend'):
            for method in ('classical','ai'):
                if snap.get(f'latest_{method}_decode_success'):
                    payload_text=str(snap.get(f'latest_{method}_decoded_payload_text','') or '').strip();break
        frame_number = (snap.get("suppression") or {}).get("total_processed")
        try:
            frame_number = int(frame_number)
        except (TypeError, ValueError):
            frame_number = 0
        if payload_text:
            first_line = payload_text.splitlines()[0].strip()
            if first_line.startswith("pkt_0000"):
                self._set_preview(f"({frame_number}) - {first_line}")
            else:
                self._set_fallback_preview()
        else:
            self._set_fallback_preview()

    def refresh_ui_scale(self) -> None:
        _refresh_style_globals()
        self._header.setStyleSheet(_LABEL_STYLE)
        self._title.setStyleSheet(_CARD_TITLE_STYLE)
        self._input.setStyleSheet(
            "QLineEdit { border: 1px solid #dde1e6; border-radius: 4px; "
            f"padding: 6px 10px; {fs('body')}; background: white; color: #212529; }}"
            "QLineEdit:disabled { background: #f0f2f5; color: #6c757d; }"
        )
        self._input.setMinimumWidth(max(80, int(round(105 * ui_scale()))))
        self._note.setStyleSheet(f"{fs('caption')}; color: #6c757d; border: none;")
        self._render_preview()


class BongConstellationHeatmapCard(QFrame):
    """Live adapted-symbol density with ideal constellation references."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("StatusCard")
        self.setProperty("class", "StatusCard")
        self.setStyleSheet(
            "QFrame.StatusCard { background: white; border: 1px solid #dde1e6; "
            "border-radius: 8px; padding: 0; }"
        )
        self.setFrameShape(QFrame.StyledPanel)
        self._last_frame_index = 0
        self._last_training_count = 0
        self._session_id = ""
        self._modulation = ""

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self._layout = layout

        self._caption = QLabel("CNN EQ")
        self._caption.setAlignment(Qt.AlignCenter)
        self._caption.setFixedHeight(18)
        layout.addWidget(self._caption)

        self._plot = pg.PlotWidget(background="w")
        self._plot.setFrameShape(QFrame.NoFrame)
        self._plot.setContentsMargins(0, 0, 0, 0)
        self._plot.setMouseEnabled(x=False, y=False)
        self._plot.setAspectLocked(True, ratio=1.0)
        self._plot.showGrid(x=True, y=True, alpha=0.18)
        self._plot.hideAxis("left")
        self._plot.hideAxis("bottom")
        self._plot.setMenuEnabled(False)
        self._plot.getPlotItem().layout.setContentsMargins(0, 0, 0, 0)
        self._plot.getViewBox().setDefaultPadding(0.0)
        self._cloud = pg.ScatterPlotItem(pxMode=True, size=3, pen=None)
        self._ideal = pg.ScatterPlotItem(
            pxMode=True,
            size=12,
            symbol="x",
            pen=pg.mkPen((10, 10, 10, 255), width=2.2),
            brush=None,
        )
        self._plot.addItem(self._cloud)
        self._plot.addItem(self._ideal)
        layout.addWidget(self._plot, stretch=1)
        self.refresh_ui_scale()

    def _clear_plot(self) -> None:
        self._cloud.setData([], [])
        self._ideal.setData([], [])
        self._last_frame_index = 0

    def reset(self) -> None:
        """Clear all visual and session state before a new receiver run."""
        self._clear_plot()
        self._last_training_count = 0
        self._session_id = ""
        self._modulation = ""

    def update_from_snapshot(self, snap: dict) -> None:
        session_id = str(snap.get("session_id", "") or "")
        try:
            training_count = int(snap.get(
                "successful_bong_adaptations",
                snap.get("ai_training_updates_published", 0),
            ) or 0)
        except (TypeError, ValueError):
            training_count = 0
        if self._session_id and session_id and session_id != self._session_id:
            self._clear_plot()
            self._modulation = ""
        elif training_count < self._last_training_count:
            self._clear_plot()
            self._modulation = ""
        if session_id:
            self._session_id = session_id
        self._last_training_count = training_count

        heatmap = snap.get("ai_constellation_heatmap")
        if not heatmap:
            return
        try:
            frame_index = int(
                heatmap.get("frame_index", heatmap.get("update_index", 0))
            )
            modulation = str(heatmap.get("modulation", "") or "")
            points = np.asarray(heatmap["points"], dtype=np.float64)
            ideal = np.asarray(heatmap["ideal_points"], dtype=np.float64)
        except (KeyError, TypeError, ValueError):
            return
        if self._modulation and modulation != self._modulation:
            self._clear_plot()
        self._modulation = modulation
        if (
            frame_index <= self._last_frame_index
            or points.ndim != 2
            or points.shape[1:] != (2,)
            or ideal.ndim != 2
            or ideal.shape[1:] != (2,)
            or ideal.shape[0] == 0
        ):
            return

        color_mode = str(heatmap.get("color_mode", "") or "")


        equalizer_title = (
            "CNN-BONG EQ"
        )
        backend_classes = np.asarray(
            heatmap.get("point_classes", []), dtype=np.int64
        ).ravel()
        backend_errors = np.asarray(
            heatmap.get("error_mask", []), dtype=bool
        ).ravel()
        if (
            color_mode == "transmitted_truth"
            and backend_classes.size == points.shape[0]
            and backend_errors.size == points.shape[0]
            and np.all(
                (backend_classes >= 0)
                & (backend_classes < ideal.shape[0])
            )
        ):
            # Preserve the transmitted-symbol color after a point crosses a
            # decision boundary. The red outline makes that error explicit.
            point_classes = backend_classes
            error_mask = backend_errors
            title = f"{equalizer_title} | color: TX symbol"
            tooltip = (
                f"{equalizer_title} constellation. Colors identify transmitted "
                f"symbols; red outlines mark {int(np.count_nonzero(error_mask))} "
                "wrong decision-region samples."
            )
        else:
            # External/recorded packets may have no local truth ledger. Keep
            # the old useful view, but label its semantics unambiguously.
            point_classes = _observed_constellation_classes(points, ideal)
            error_mask = np.zeros(points.shape[0], dtype=bool)
            title = f"{equalizer_title} | color: RX decision (no truth)"
            tooltip = (
                "Transmitted truth is unavailable; colors identify the "
                "nearest received decision region."
            )

        palette = (
            (31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40),
            (148, 103, 189), (140, 86, 75), (227, 119, 194), (95, 95, 95),
            (188, 189, 34), (23, 190, 207), (70, 130, 180), (255, 152, 90),
            (90, 180, 110), (230, 90, 100), (170, 130, 210), (80, 180, 190),
        )
        brushes = [
            pg.mkBrush(*palette[int(index) % len(palette)], 62)
            for index in point_classes
        ]
        error_pen = pg.mkPen(185, 0, 0, 230, width=1.1)
        clear_pen = pg.mkPen(0, 0, 0, 0)
        pens = [error_pen if is_error else clear_pen for is_error in error_mask]
        sizes = np.where(error_mask, 5.5, 3.0)
        self._cloud.setData(
            x=points[:, 0], y=points[:, 1], brush=brushes,
            pen=pens, size=sizes,
        )
        self._ideal.setData(x=ideal[:, 0], y=ideal[:, 1])
        self._caption.setText(
            "CNN-BONG EQ"
        )
        self._caption.setToolTip(title)
        self._plot.setToolTip(tooltip)

        combined = np.concatenate((points, ideal), axis=0)
        finite = np.abs(combined[np.isfinite(combined)])
        observed = float(np.percentile(finite, 99.0)) if finite.size else 1.0
        ideal_extent = float(np.max(np.abs(ideal))) if ideal.size else 1.0
        limit = max(1.15, ideal_extent * 1.28, min(observed * 1.08, 2.5))
        self._plot.setXRange(-limit, limit, padding=0.0)
        self._plot.setYRange(-limit, limit, padding=0.0)
        self._last_frame_index = frame_index

    def refresh_ui_scale(self) -> None:
        # Match TopCardsRow's full height so no unused band remains above or
        # below the square heatmap.
        heatmap_size = max(108, int(round(140 * ui_scale())))
        self.setFixedSize(heatmap_size, heatmap_size)
        self._caption.setStyleSheet(
            f"{fs('caption')}; color: #495057; border: none; font-weight: bold;"
        )
        self._caption.setFixedHeight(max(16, int(round(18 * ui_scale()))))


class ActionButtonsBlock(QFrame):
    """Top-right action block for BER scan, synthetic scan, and ai_raw save."""

    ber_scan_requested = pyqtSignal(bool)
    synthetic_noise_scan_requested = pyqtSignal(bool)
    ai_raw_save_requested = pyqtSignal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("StatusCard")
        self.setProperty("class", "StatusCard")
        self.setStyleSheet(_CARD_STYLE)
        self.setFrameShape(QFrame.StyledPanel)
        self._ber_scan_active = False
        self._synthetic_noise_scan_active = False
        self._ai_raw_save_enabled = True

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(4)
        self._layout = layout

        idle_style = (
            f"{fs('caption')}; padding: 5px 8px; background: #007bff; color: white; "
            "border: none; border-radius: 4px; font-weight: bold;"
        )
        active_style = (
            f"{fs('caption')}; padding: 5px 8px; background: #dc3545; color: white; "
            "border: none; border-radius: 4px; font-weight: bold;"
        )
        toggle_on_style = (
            f"{fs('caption')}; padding: 5px 8px; background: #28a745; color: white; "
            "border: none; border-radius: 4px; font-weight: bold;"
        )
        toggle_off_style = (
            f"{fs('caption')}; padding: 5px 8px; background: #6c757d; color: white; "
            "border: none; border-radius: 4px; font-weight: bold;"
        )
        self._idle_style = idle_style
        self._active_style = active_style
        self._toggle_on_style = toggle_on_style
        self._toggle_off_style = toggle_off_style

        self._ber_scan_button = QPushButton("Start BER Scan")
        self._ber_scan_button.setStyleSheet(self._idle_style)
        self._ber_scan_button.clicked.connect(self._on_ber_scan_clicked)
        layout.addWidget(self._ber_scan_button)

        self._synthetic_noise_scan_button = QPushButton("Start Synthetic Noise Scan")
        self._synthetic_noise_scan_button.setStyleSheet(self._idle_style)
        self._synthetic_noise_scan_button.clicked.connect(
            self._on_synthetic_noise_scan_clicked
        )
        layout.addWidget(self._synthetic_noise_scan_button)

        self._ai_raw_save_button = QPushButton()
        self._ai_raw_save_button.clicked.connect(self._on_ai_raw_save_clicked)
        layout.addWidget(self._ai_raw_save_button)
        self.set_ai_raw_save_enabled(True)
        self.refresh_ui_scale()

    def _on_ber_scan_clicked(self) -> None:
        self.ber_scan_requested.emit(not self._ber_scan_active)

    def _on_synthetic_noise_scan_clicked(self) -> None:
        self.synthetic_noise_scan_requested.emit(not self._synthetic_noise_scan_active)

    def _on_ai_raw_save_clicked(self) -> None:
        self.ai_raw_save_requested.emit(not self._ai_raw_save_enabled)

    def set_ber_scan_active(self, active: bool) -> None:
        self._ber_scan_active = bool(active)
        self._ber_scan_button.setText("Stop BER Scan" if active else "Start BER Scan")
        self._ber_scan_button.setStyleSheet(
            self._active_style if active else self._idle_style
        )

    def set_synthetic_noise_scan_active(self, active: bool) -> None:
        self._synthetic_noise_scan_active = bool(active)
        self._synthetic_noise_scan_button.setText(
            "Stop Synthetic Noise Scan" if active else "Start Synthetic Noise Scan"
        )
        self._synthetic_noise_scan_button.setStyleSheet(
            self._active_style if active else self._idle_style
        )

    def set_ai_raw_save_enabled(self, enabled: bool) -> None:
        self._ai_raw_save_enabled = bool(enabled)
        self._ai_raw_save_button.setText(
            "Save ai_raw_packets: ON" if enabled else "Save ai_raw_packets: OFF"
        )
        self._ai_raw_save_button.setStyleSheet(
            self._toggle_on_style if enabled else self._toggle_off_style
        )

    def update_from_snapshot(self, snap: dict) -> None:
        scan = snap.get("ber_snr_scan") or {}
        scan_status = scan.get("status", "")
        scan_type = scan.get("scan_type", "")
        self.set_ber_scan_active(scan_status == "running" and scan_type == "rf")
        self.set_synthetic_noise_scan_active(
            scan_status == "running" and scan_type == "synthetic_noise"
        )
        self.set_ai_raw_save_enabled(bool(snap.get("save_ai_raw_packets", True)))

    def refresh_ui_scale(self) -> None:
        self._layout.setSpacing(max(2, int(round(4 * ui_scale()))))
        self._idle_style = (
            f"{fs('caption')}; padding: 5px 8px; background: #007bff; color: white; "
            "border: none; border-radius: 4px; font-weight: bold;"
        )
        self._active_style = (
            f"{fs('caption')}; padding: 5px 8px; background: #dc3545; color: white; "
            "border: none; border-radius: 4px; font-weight: bold;"
        )
        self._toggle_on_style = (
            f"{fs('caption')}; padding: 5px 8px; background: #28a745; color: white; "
            "border: none; border-radius: 4px; font-weight: bold;"
        )
        self._toggle_off_style = (
            f"{fs('caption')}; padding: 5px 8px; background: #6c757d; color: white; "
            "border: none; border-radius: 4px; font-weight: bold;"
        )
        self.set_ber_scan_active(self._ber_scan_active)
        self.set_synthetic_noise_scan_active(self._synthetic_noise_scan_active)
        self.set_ai_raw_save_enabled(self._ai_raw_save_enabled)


class TopCardsRow(QWidget):
    """Horizontal row of status cards matching the reference GUI top strip."""

    def __init__(self, parent=None):
        super().__init__(parent)
        # Ceiling on how much vertical space the top strip can eat â€” leftover
        # goes to the BER chart.
        self.setMaximumHeight(140)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        self._layout = layout

        self.start_stop = StartStopCard()
        self.sdr_link = SdrLinkCard()
        self.training = TrainingCard()
        self.snr = SnrCard()
        self.ai_pipeline = AiPipelineCard()
        self.tx_packet_text = TxPacketTextCard()
        self.bong_constellation_heatmap = BongConstellationHeatmapCard()
        self.action_buttons = ActionButtonsBlock()

        layout.addWidget(self.start_stop)
        layout.addWidget(self.sdr_link)
        layout.addWidget(self.training)
        layout.addWidget(self.snr)
        layout.addWidget(self.ai_pipeline)
        layout.addWidget(self.tx_packet_text)
        layout.addWidget(self.bong_constellation_heatmap)
        layout.addWidget(self.action_buttons)
        self.refresh_ui_scale()

    def update_from_snapshot(self, snap: dict) -> None:
        state = snap.get("state", "idle")
        self.start_stop.set_state(state)
        self.sdr_link.update_state(state)
        # Training card syncs to backend authoritative state every tick.
        self.training.update_from_snapshot(snap)
        self.snr.update_snr(snap.get("current_snr_db"), snap.get("effective_snr_db"))
        self.snr.update_preamble(snap.get('preamble_snr'))
        self.ai_pipeline.update_pipeline(
            snap.get("ai_path_availability"),
            tuning=bool(snap.get("ai_inference_suppressed", False)),
        )
        self.tx_packet_text.update_from_snapshot(snap)
        self.bong_constellation_heatmap.update_from_snapshot(snap)
        self.action_buttons.update_from_snapshot(snap)

    def refresh_ui_scale(self) -> None:
        self.setMaximumHeight(max(108, int(round(140 * ui_scale()))))
        self._layout.setSpacing(max(6, int(round(10 * ui_scale()))))
        self.start_stop.setMaximumWidth(max(160, int(round(195 * ui_scale()))))
        transmitter_width = max(100, int(round(120 * ui_scale())))
        self.tx_packet_text.setMinimumWidth(transmitter_width)
        self.tx_packet_text.setMaximumWidth(max(120, int(round(145 * ui_scale()))))
        for widget in (
            self.start_stop,
            self.sdr_link,
            self.training,
            self.snr,
            self.ai_pipeline,
            self.tx_packet_text,
            self.bong_constellation_heatmap,
            self.action_buttons,
        ):
            refresh = getattr(widget, "refresh_ui_scale", None)
            if callable(refresh):
                refresh()
