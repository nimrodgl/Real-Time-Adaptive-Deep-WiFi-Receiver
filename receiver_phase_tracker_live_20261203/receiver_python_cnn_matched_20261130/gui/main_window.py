"""
Main dashboard window — assembles all widgets into the reference GUI layout.

Layout (top to bottom):
  - Title bar
  - Top cards row (start/stop, SDR, training, SNR, frame count)
  - Center split: BER chart (left 2/3) | Controls and timing (right 1/3)
  - Bottom control strip (source, recorded files, TX rate)
  - Status bar (session ID, state, BER summary, suppression)

The window owns the BackendLauncher and SnapshotPoller. It connects
signals between them and the widgets. No computation happens here.

Startup flow:
  One unified loading bar remains visible until receiver readiness or its
  bounded timeout. During this time, metrics widgets are suppressed.
  After warmup, frame/BER counters start from zero (post-warmup baseline).
"""

import json
import logging
import tempfile
import time
from pathlib import Path
from typing import Optional

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (
    QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPushButton,
    QScrollArea, QSplitter, QVBoxLayout, QWidget,
)

from contracts.hardware import PLUTO_HOST
from gui.backend_launcher import BackendLauncher
from gui.scale import fs, set_ui_scale_for_size, ui_scale
from gui.snapshot_poller import SnapshotPoller
from gui.widgets.ber_chart import BerChart
from gui.widgets.channel_panel import ChannelPanel
from gui.widgets.control_strip import ControlStrip
from gui.widgets.status_cards import TopCardsRow
from gui.widgets.timing_panel import TimingPanel

log = logging.getLogger(__name__)

# Default session config — locked operating point (5 MSPS, ISS-023).
_DEFAULT_CONFIG = {
    "session_id": "",  # will be overwritten by backend
    "mode": "live",
    "modulation": "qam64_2_3",
    "carrier_freq_hz": 2412000000.0,
    "sample_rate_hz": 20000000.0,
    "tx_gain_db": -20.0,
    "rx_gain_db": 30.0,
    "tx_rate_pps": 8.0,
    "tx_psdu_bytes": 512,
    # One selected logical PSDU, repeated six times in the radio waveform loop.
    "packet_loop_length": 1,
    "tx_packet_selection": 0,
    "tx_packet_repeat_count": 6,
    "tx_same_length_payloads": True,
    "sync_short_threshold": 0.74,
    "sync_short_min_plateau": 1,
    "frame_lock_mode": True,
    "ai_training_enabled": True,
    "viterbi_enabled": True,
    "tx_packet_1_text": "",
    "ai_model_key": "bong_baseline",
    "equalizer_architecture": "legacy",
    "cnn_pilot_sgd_enabled": True,
    "rx_gain_mode": "manual",
    "rx_transport": "edge_udp",
    "recorded_run_path": None,
}

# Backend readiness timeout; also used to pace the startup progress display.
_READINESS_TIMEOUT_S = 45.0


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self._last_applied_ui_scale = None
        self.setWindowTitle("Host IQ Receiver - November 15/16 baseline")
        # Keep the window usable on smaller displays.
        self.setMinimumSize(760, 480)

        # Core services
        self._launcher = BackendLauncher(self)
        self._poller = SnapshotPoller(poll_interval_ms=500, parent=self)
        self._run_folder: Optional[Path] = None
        self._tx_control_file: Optional[Path] = None
        self._shutdown_watchdog = QTimer(self)
        self._shutdown_watchdog.setSingleShot(True)
        self._shutdown_watchdog.setInterval(8000)
        self._shutdown_watchdog.timeout.connect(self._on_watchdog_timeout)
        self._last_synthetic_scan_status: Optional[str] = None
        self._active_modulation_label: str = "BPSK"
        self._pending_modulation_restart = False
        self._live_modulation_switching_enabled = True
        self._constellation_viewer: Optional[QWidget] = None
        self._constellation_viewer_label: Optional[QLabel] = None
        self._constellation_live_refresh = False
        self._constellation_capture_background = False
        self._const_timer = QTimer(self)
        self._const_timer.setInterval(300)
        self._const_timer.timeout.connect(self._poll_constellation)
        self._constellation_refresh_timer = QTimer(self)
        self._constellation_refresh_timer.setInterval(1000)
        self._constellation_refresh_timer.setTimerType(Qt.PreciseTimer)
        self._constellation_refresh_timer.timeout.connect(
            self._refresh_live_constellation
        )

        # Warmup gating: suppress metrics display until backend reports
        # warmup_complete=True or the hard cap expires.
        self._warmup_complete: bool = False
        # Post-warmup baselines: frame/BER counters displayed as offsets
        # from these values so the GUI starts counting from zero.
        self._ber_baseline: int = 0
        self._frame_baseline: int = 0
        self._ber_computed_baseline: int = 0

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(4)
        self._root_layout = root

        # Background
        central.setStyleSheet("background: #f0f2f5;")
        self._central_widget = central

        # Title row with optional university logo (right-aligned)
        title_row = QHBoxLayout()
        title_row.setSpacing(10)
        self._title_row = title_row

        self._title_label = QLabel("AI Receiver Live Demo Dashboard")
        self._title_label.setStyleSheet(
            f"{fs('value')}; font-weight: bold; color: #212529; background: transparent;"
        )
        title_row.addWidget(self._title_label)
        title_row.addStretch(1)

        logo_path = Path(__file__).resolve().parent / "assets" / "bgu_logo.png"
        self._logo_pixmap = None
        self._logo_label = None
        if logo_path.exists():
            pixmap = QPixmap(str(logo_path))
            if not pixmap.isNull():
                self._logo_pixmap = pixmap
                self._logo_label = QLabel()
                self._logo_label.setPixmap(
                    pixmap.scaledToHeight(32, Qt.SmoothTransformation)
                )
                self._logo_label.setStyleSheet("border: none; background: transparent;")
                title_row.addWidget(self._logo_label)

        root.addLayout(title_row)

        # Top cards row
        self._top_cards = TopCardsRow()
        root.addWidget(self._top_cards)

        # Center split: BER chart | Timing panel
        splitter = QSplitter(Qt.Horizontal)
        splitter.setStyleSheet("QSplitter { background: transparent; border: none; }")
        splitter.setChildrenCollapsible(False)
        self._center_splitter = splitter
        self._ber_chart = BerChart()
        self._ber_chart.setMinimumHeight(150)
        self._timing_panel = TimingPanel()
        self._timing_panel.setMinimumHeight(120)
        self._timing_panel.setMinimumWidth(320)
        splitter.addWidget(self._ber_chart)
        splitter.addWidget(self._timing_panel)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 1)
        root.addWidget(splitter, stretch=4)

        # Constellation capture button
        self._constellation_btn = QPushButton("Capture Constellation")
        self._constellation_btn.setMaximumHeight(26)
        self._constellation_btn.setStyleSheet(
            "QPushButton { background: #6c757d; color: white; border: none; "
            f"border-radius: 4px; padding: 2px 12px; {fs('body')}; font-weight: bold; }}"
            "QPushButton:hover { background: #5a6268; }"
            "QPushButton:disabled { background: #ced4da; }"
        )
        self._constellation_btn.setEnabled(False)
        self._constellation_btn.clicked.connect(self._on_constellation_capture)
        root.addWidget(self._constellation_btn)

        # Channel overlay panel (synthetic post-FFT frequency-selective overlay)
        self._channel_panel = ChannelPanel()
        root.addWidget(self._channel_panel)

        # Bottom control strip
        self._control_strip = ControlStrip()
        root.addWidget(self._control_strip)
        self._channel_panel.set_center_frequency_hz(self._control_strip.carrier_freq_hz)

        # Status bar
        self._status_label = QLabel(
            "Session: --  |  Frames: 0  |  Successful BONG adaptations: 0  |  Suppressed: 0"
        )
        self._status_label.setStyleSheet(
            f"{fs('body')}; color: #495057; background: white; "
            "border: 1px solid #dde1e6; border-radius: 4px; padding: 6px 12px;"
        )
        root.addWidget(self._status_label)

        # Wire signals
        self._top_cards.start_stop.btn_start.clicked.connect(self._on_start)
        self._top_cards.start_stop.btn_stop.clicked.connect(self._on_stop)
        self._top_cards.start_stop.btn_calibrate.clicked.connect(self._on_calibrate)
        self._launcher.started.connect(self._on_backend_started)
        self._launcher.stopped.connect(self._on_backend_stopped)
        self._launcher.launch_error.connect(self._on_launch_error)
        self._poller.new_snapshot.connect(self._on_snapshot)
        self._control_strip.modulation_changed.connect(
            self._on_modulation_changed
        )

        # Load latest radio calibration into runtime config overrides
        self._calibrated_overrides = self._load_latest_setup_config()
        if self._calibrated_overrides and "tx_gain_db" in self._calibrated_overrides:
            self._timing_panel.set_tx_power_db(self._calibrated_overrides["tx_gain_db"])
        if self._calibrated_overrides and "rx_gain_db" in self._calibrated_overrides:
            self._timing_panel.set_rx_gain_db(self._calibrated_overrides["rx_gain_db"])
        if self._calibrated_overrides and "sync_short_threshold" in self._calibrated_overrides:
            self._timing_panel.set_ltf_threshold(
                self._calibrated_overrides["sync_short_threshold"]
            )

        # The isolated experiment starts with explicit, visible RF defaults.
        self._timing_panel.set_tx_power_db(-20.)
        self._timing_panel.set_rx_gain_db(30.)
        self._control_strip._packet_rate_combo.setCurrentIndex(self._control_strip._packet_rate_combo.findData(20.))
        self._control_strip._mod_combo.setCurrentIndex(self._control_strip._mod_combo.findData('qam64_2_3'))

        # Training toggle callback — writes signal file for backend
        self._top_cards.training.set_toggle_callback(self._on_training_toggle)
        self._timing_panel.tx_power_changed.connect(self._on_tx_power_changed)
        self._timing_panel.rx_gain_changed.connect(self._on_rx_gain_changed)
        self._timing_panel.ltf_threshold_changed.connect(self._on_ltf_threshold_changed)
        self._top_cards.action_buttons.ber_scan_requested.connect(
            self._on_ber_scan_requested
        )
        self._top_cards.action_buttons.synthetic_noise_scan_requested.connect(
            self._on_synthetic_noise_scan_requested
        )
        self._top_cards.action_buttons.ai_raw_save_requested.connect(
            self._on_ai_raw_save_requested
        )
        self._control_strip.viterbi_toggled.connect(self._on_viterbi_toggled)
        self._control_strip.frequency_changed.connect(
            self._channel_panel.set_center_frequency_hz
        )
        # BER chart click → constellation for that packet
        self._ber_chart.packet_clicked.connect(self._on_ber_dot_clicked)
        self._last_applied_ui_scale = None
        self._apply_responsive_scale(force=True)

    # ------------------------------------------------------------------
    # Start / Stop
    # ------------------------------------------------------------------

    def _on_start(self) -> None:
        # Check SDR connectivity before starting (live mode only)
        if not self._control_strip.is_recorded_mode:
            if not self._top_cards.sdr_link.sdr_connected:
                QMessageBox.warning(
                    self, "SDR Not Connected",
                    f"PlutoSDR+ is not reachable ({PLUTO_HOST}).\n\n"
                    "Check that the SDR is plugged in via USB and the\n"
                    "USB Ethernet adapter is active.",
                )
                return

        # Validate recorded source if in recorded mode
        if self._control_strip.is_recorded_mode:
            valid, msg = self._control_strip.validate_recorded_source()
            if not valid:
                QMessageBox.warning(self, "Invalid Recorded Source", msg)
                return

        # Reset all warmup/baseline state
        self._ber_baseline = 0
        self._frame_baseline = 0
        self._ber_computed_baseline = 0
        self._last_synthetic_scan_status = None
        # Detach the panel from the completed run before startup. Any control
        # edits made while the new backend launches are published when its new
        # run folder is assigned, without modifying the previous run artifacts.
        self._channel_panel.set_run_folder(None)

        # Reset display widgets. Preserve the selected channel-memory alpha
        # across Start/Stop so a new run does not overwrite
        # the previous run's evidence files with defaults.
        self._ber_chart.reset()
        self._top_cards.bong_constellation_heatmap.reset()
        self._top_cards.snr.update_snr(None, None)

        is_recorded = self._control_strip.is_recorded_mode

        if is_recorded:
            # Recorded mode: skip warmup/loading — go straight to active display
            self._warmup_complete = True
            self._top_cards.start_stop.set_state("running")
            self._constellation_btn.setEnabled(True)
        else:
            # Live mode: start unified loading bar (one continuous bar, capped at 45s)
            self._warmup_complete = False
            self._top_cards.start_stop.set_state("starting")
            self._top_cards.start_stop.startup_progress.start_unified(
                _READINESS_TIMEOUT_S
            )

        self._control_strip.set_power_control_enabled(False)
        self._control_strip.set_modulation_control_enabled(False)
        self._control_strip.set_model_control_enabled(False)
        self._control_strip.set_frequency_control_enabled(False)
        self._control_strip.set_source_controls_enabled(False)
        self._timing_panel.set_tx_power_enabled(True)
        self._timing_panel.set_rx_gain_enabled(True)
        self._timing_panel.set_ltf_threshold_enabled(True)
        self._update_status_text("starting" if not is_recorded else "running",
                                 "--", 0, 0, None, 0)

        # Build config from GUI controls
        cfg = dict(_DEFAULT_CONFIG)
        # Apply calibration overrides (from latest setup_radio.py run or Calibrate button)
        # These are authoritative for tx_gain_db / rx_gain_db / threshold / gain_mode
        if self._calibrated_overrides:
            for k, v in self._calibrated_overrides.items():
                cfg[k] = v
        cfg["rx_gain_db"] = self._timing_panel.rx_gain_db
        cfg["tx_gain_db"] = self._timing_panel.tx_power_db
        # Retain the measured per-modulation defaults; users may lower them.
        cfg["tx_rate_pps"] = self._control_strip.tx_rate_pps
        from contracts.receiver_policy import gui_rate
        cfg['tx_rate_pps']=gui_rate(self._control_strip.modulation_value,cfg['tx_rate_pps'])
        cfg["packet_loop_length"] = self._control_strip.packet_loop_length
        cfg["tx_packet_selection"] = self._control_strip.tx_packet_selection
        cfg["tx_packet_repeat_count"] = self._control_strip.tx_packet_repeat_count
        from tx.schedule import MAX_CYCLIC_SAMPLES
        cfg["tx_packet_repeat_count"] = min(cfg["tx_packet_repeat_count"], max(1, int(MAX_CYCLIC_SAMPLES*cfg["tx_rate_pps"]/cfg["sample_rate_hz"])))
        cfg["carrier_freq_hz"] = self._control_strip.carrier_freq_hz
        cfg["sync_short_threshold"] = float(self._timing_panel.ltf_threshold)
        cfg["modulation"] = self._control_strip.modulation_value
        cfg["ai_training_enabled"] = self._top_cards.training.training_enabled
        cfg["viterbi_enabled"] = self._control_strip.viterbi_enabled
        cfg["tx_packet_1_text"] = self._top_cards.tx_packet_text.packet_text
        cfg["ai_model_key"] = self._control_strip.model_key
        cfg["cnn_pilot_sgd_enabled"] = (
            self._control_strip.cnn_pilot_sgd_enabled
        )

        if self._control_strip.is_recorded_mode:
            cfg["mode"] = "recorded"
            cfg["recorded_run_path"] = str(self._control_strip.recorded_run_path)
            # Show recording's modulation in the disabled selector
            try:
                rc_path = self._control_strip.recorded_run_path / "run_config.json"
                rc_data = json.loads(rc_path.read_text(encoding="utf-8"))
                rec_mod = self._extract_recorded_modulation(rc_data)
                if rec_mod:
                    self._control_strip.show_recorded_modulation(rec_mod)
                    cfg["modulation"] = rec_mod
            except Exception:
                pass
            # Warn if recording lacks AI raw data (older recordings)
            if not self._control_strip.recorded_has_ai_data:
                QMessageBox.information(
                    self, "AI Data Not Available",
                    "This recording does not contain AI raw data\n"
                    "(ai_raw_packets.jsonl).\n\n"
                    "Only classical BER will be shown.\n"
                    "Re-record a live session to capture AI data.",
                )
        else:
            cfg["mode"] = "live"
            cfg["recorded_run_path"] = None

        self._active_modulation_label = self._modulation_filename_label(
            cfg.get("modulation", "")
        )

        tmp = tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", prefix="gui_session_",
            delete=False, encoding="utf-8",
        )
        json.dump(cfg, tmp, indent=2)
        tmp.close()

        self._launcher.start_backend(Path(tmp.name))

    def _on_stop(self) -> None:
        self._top_cards.start_stop.set_state("stopping")
        self._launcher.stop_backend()
        self._shutdown_watchdog.start()

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------

    def _on_calibrate(self) -> None:
        """Open the calibration dialog and apply results on success."""
        from gui.widgets.calibration_dialog import CalibrationDialog

        dlg = CalibrationDialog(
            freq_hz=self._control_strip.carrier_freq_hz,
            sample_rate_hz=_DEFAULT_CONFIG["sample_rate_hz"],
            pps=self._control_strip.tx_rate_pps,
            parent=self,
        )
        dlg.start()
        result_code = dlg.exec_()

        if result_code == dlg.Accepted:
            result = dlg.get_result()
            if result:
                overrides = {
                    "tx_gain_db": result["tx_gain_db"],
                    "rx_gain_db": result["rx_gain_db"],
                    "sync_short_threshold": result["sync_short_threshold"],
                    "rx_gain_mode": result.get("rx_gain_mode", "manual"),
                }
                self._calibrated_overrides = overrides
                self._timing_panel.set_tx_power_db(overrides["tx_gain_db"])
                self._timing_panel.set_rx_gain_db(overrides["rx_gain_db"])
                self._timing_panel.set_ltf_threshold(overrides["sync_short_threshold"])
                # Persist for next GUI startup
                try:
                    out = Path("tools/_setup_auto.json")
                    out.parent.mkdir(parents=True, exist_ok=True)
                    session_cfg = dict(_DEFAULT_CONFIG)
                    session_cfg.update(overrides)
                    out.write_text(json.dumps(session_cfg, indent=2), encoding="utf-8")
                    log.info("Calibration saved to %s", out)
                except Exception as exc:
                    log.warning("Failed to persist calibration config: %s", exc)

                QMessageBox.information(
                    self, "Calibration Complete",
                    f"Calibration applied.\n\n"
                    f"TX atten: {-overrides['tx_gain_db']:.0f} dB\n"
                    f"RX gain:  {overrides['rx_gain_db']:.0f} dB\n"
                    f"Threshold: {overrides['sync_short_threshold']:.2f}\n\n"
                    f"These settings will be used on the next Start."
                )
        elif result_code == dlg.Rejected and dlg.get_error():
            QMessageBox.critical(
                self, "Calibration Failed",
                f"Calibration sweep failed:\n\n{dlg.get_error()}"
            )

    def _load_latest_setup_config(self) -> dict:
        """Load the most recent tools/_setup_*.json as calibration overrides.

        Returns dict with tx_gain_db, rx_gain_db, sync_short_threshold,
        rx_gain_mode — or empty dict if no setup file is found.
        """
        candidates = [
            Path("tools/_setup_auto.json"),
            Path("tools/_setup_ota.json"),
            Path("tools/_setup_cable.json"),
        ]
        existing = [p for p in candidates if p.exists()]
        if not existing:
            return {}

        # Pick the most recently modified one
        existing.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        latest = existing[0]
        try:
            raw = json.loads(latest.read_text(encoding="utf-8"))
            out = {
                "tx_gain_db": float(raw.get("tx_gain_db", _DEFAULT_CONFIG["tx_gain_db"])),
                "rx_gain_db": float(raw.get("rx_gain_db", _DEFAULT_CONFIG["rx_gain_db"])),
                "rx_gain_mode": raw.get("rx_gain_mode", "manual"),
                "sync_short_threshold": float(raw.get("sync_short_threshold", 0.74)),
            }
            log.info("Loaded radio calibration from %s: %s", latest, out)
            return out
        except Exception as exc:
            log.warning("Failed to load setup config %s: %s", latest, exc)
            return {}

    def _on_backend_started(self, run_folder_str: str) -> None:
        self._run_folder = Path(run_folder_str)
        self._tx_control_file = self._run_folder / "tx_control.json"
        log.info("Backend started, run folder: %s", self._run_folder)
        # Update loading bar phase — radio is now starting
        self._top_cards.start_stop.startup_progress.set_phase(
            "Starting radio...")
        self._poller.set_run_folder(self._run_folder)
        self._poller.start()
        self._channel_panel.set_run_folder(self._run_folder)
        log.info("Poller started")

    def _on_tx_power_changed(self, tx_power_db: float) -> None:
        if self._tx_control_file is None:
            return
        self._write_tx_control_file({
            "seq": int(time.time() * 1000),
            "tx_atten_db": abs(float(tx_power_db)),
            "rx_gain_db": float(self._timing_panel.rx_gain_db),
            "ltf_threshold": float(self._timing_panel.ltf_threshold),
        })

    def _on_rx_gain_changed(self, rx_gain_db: float) -> None:
        if self._tx_control_file is None:
            return
        self._write_tx_control_file({
            "seq": int(time.time() * 1000),
            "tx_atten_db": abs(float(self._timing_panel.tx_power_db)),
            "rx_gain_db": float(rx_gain_db),
            "ltf_threshold": float(self._timing_panel.ltf_threshold),
        })

    def _on_ltf_threshold_changed(self, ltf_threshold: float) -> None:
        if self._tx_control_file is None:
            return
        self._write_tx_control_file({
            "seq": int(time.time() * 1000),
            "tx_atten_db": abs(float(self._timing_panel.tx_power_db)),
            "rx_gain_db": float(self._timing_panel.rx_gain_db),
            "ltf_threshold": float(ltf_threshold),
        })

    def _on_modulation_changed(self, modulation: str) -> None:
        """Restart an active live session with the newly selected PHY mode.

        Modulation determines the waveform, truth ledger, decoder settings,
        and modulation-specific AI state, so changing all of them at a clean
        run boundary is both safer and more reproducible than mutating only
        the running transmitter.
        """
        if (
            not self._live_modulation_switching_enabled
            or self._control_strip.is_recorded_mode
        ):
            return
        state = getattr(self._top_cards.start_stop, "state", "")
        if state != "running" or self._run_folder is None:
            return

        modulation_label = self._modulation_filename_label(modulation)
        log.info(
            "Live modulation changed to %s; restarting SDR session",
            modulation,
        )
        self._pending_modulation_restart = True
        self._control_strip.set_modulation_control_enabled(False)
        self._status_label.setText(
            f"Switching modulation to {modulation_label} — restarting SDR..."
        )
        self._on_stop()

    def _on_ber_scan_requested(self, start_scan: bool) -> None:
        """Start/stop BER vs SNR scan by writing a GUI command file."""
        if self._run_folder is None:
            return
        cmd_path = self._run_folder / "gui_command.json"
        try:
            payload = {"type": "start_ber_scan" if start_scan else "stop_ber_scan"}
            temp_path = cmd_path.with_suffix(".tmp.json")
            temp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            temp_path.replace(cmd_path)
            self._top_cards.action_buttons.set_ber_scan_active(start_scan)
            log.info(
                "Requested BER scan %s via command file: %s",
                "start" if start_scan else "stop",
                cmd_path,
            )
        except Exception as exc:
            log.warning("Failed to write BER scan command file: %s", exc)

    def _on_synthetic_noise_scan_requested(self, start_scan: bool) -> None:
        """Start/stop the synthetic-noise SNR scan via the GUI command file."""
        if self._run_folder is None:
            return
        cmd_path = self._run_folder / "gui_command.json"
        try:
            if start_scan:
                from gui.widgets.synthetic_scan_dialog import SyntheticScanDialog
                channel = self._channel_panel.channel_config()
                dialog = SyntheticScanDialog(
                    channel, self, modulation=self._control_strip.modulation_value,
                )
                if not dialog.exec_():
                    return
                self._last_synthetic_scan_status = None
            payload = {
                "type": (
                    "start_synthetic_noise_scan"
                    if start_scan else
                    "stop_synthetic_noise_scan"
                )
            }
            if start_scan:
                payload.update(channel_config=channel, scan_settings=dialog.settings())
            temp_path = cmd_path.with_suffix(".tmp.json")
            temp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            temp_path.replace(cmd_path)
            self._top_cards.action_buttons.set_synthetic_noise_scan_active(start_scan)
            self._channel_panel.set_controls_enabled(not start_scan)
            log.info(
                "Requested synthetic noise scan %s via command file: %s",
                "start" if start_scan else "stop",
                cmd_path,
            )
        except Exception as exc:
            log.warning("Failed to write synthetic noise scan command file: %s", exc)

    def _on_ai_raw_save_requested(self, enabled: bool) -> None:
        """Toggle live ai_raw_packets persistence via the GUI command file."""
        if self._run_folder is None:
            return
        cmd_path = self._run_folder / "gui_command.json"
        try:
            payload = {
                "type": "set_ai_raw_save",
                "enabled": bool(enabled),
            }
            temp_path = cmd_path.with_suffix(".tmp.json")
            temp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            temp_path.replace(cmd_path)
            self._timing_panel.set_ai_raw_save_enabled(enabled)
            log.info(
                "Requested ai_raw_packets save=%s via command file: %s",
                enabled,
                cmd_path,
            )
        except Exception as exc:
            log.warning("Failed to write ai_raw save command file: %s", exc)

    def _on_viterbi_toggled(self, enabled: bool) -> None:
        """Record the desired Viterbi state without touching live txrx wiring."""
        start_stop = getattr(self._top_cards, "start_stop", None)
        state = getattr(start_stop, "state", "")
        if self._run_folder is not None and state == "running":
            log.info(
                "Viterbi toggled to %s while running; change will apply on next Start",
                "enabled" if enabled else "disabled",
            )
        else:
            log.info("Viterbi toggled to %s", "enabled" if enabled else "disabled")

    def _write_tx_control_file(self, payload: dict) -> None:
        if self._tx_control_file is None:
            return
        try:
            temp_path = self._tx_control_file.with_suffix(".tmp.json")
            temp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            temp_path.replace(self._tx_control_file)
            log.info("Wrote TX control file: %s", self._tx_control_file)
        except Exception as exc:
            log.warning("Failed to write TX control file %s: %s", self._tx_control_file, exc)

    def _on_backend_stopped(self, rc: int) -> None:
        if getattr(self, "_closing", False):
            return
        restart_for_modulation = self._pending_modulation_restart
        self._shutdown_watchdog.stop()
        self._poller.stop()
        self._const_timer.stop()
        self._constellation_refresh_timer.stop()
        self._constellation_btn.setEnabled(False)
        self._top_cards.start_stop.startup_progress.stop()
        # Final snapshot read — ensures results display even for fast-exiting
        # recorded mode sessions where the backend exits before poller fires.
        self._read_final_snapshot()
        # A deliberate modulation switch may happen before the first decoded
        # frame. Do not misreport that controlled stop as an SDR failure.
        if not restart_for_modulation:
            self._maybe_report_zero_frame_failure()
        log.info("Backend stopped (rc=%d)", rc)
        self._top_cards.start_stop.set_state("idle")
        self._control_strip.set_power_control_enabled(True)
        self._control_strip.set_modulation_control_enabled(
            self._live_modulation_switching_enabled
            and not restart_for_modulation
        )
        self._control_strip.set_model_control_enabled(True)
        self._control_strip.set_frequency_control_enabled(True)
        self._control_strip.set_source_controls_enabled(True)
        self._timing_panel.set_tx_power_enabled(True)
        self._timing_panel.set_rx_gain_enabled(True)
        self._timing_panel.set_ltf_threshold_enabled(True)
        self._top_cards.action_buttons.set_ber_scan_active(False)
        self._top_cards.action_buttons.set_synthetic_noise_scan_active(False)
        self._tx_control_file = None
        if restart_for_modulation:
            self._pending_modulation_restart = False
            QTimer.singleShot(0, self._on_start)

    def _on_launch_error(self, msg: str) -> None:
        self._top_cards.start_stop.startup_progress.stop()
        self._top_cards.start_stop.set_state("error")
        self._control_strip.set_power_control_enabled(True)
        self._control_strip.set_modulation_control_enabled(
            self._live_modulation_switching_enabled
        )
        self._control_strip.set_model_control_enabled(True)
        self._control_strip.set_frequency_control_enabled(True)
        self._control_strip.set_source_controls_enabled(True)
        self._top_cards.action_buttons.set_ber_scan_active(False)
        self._top_cards.action_buttons.set_synthetic_noise_scan_active(False)
        self._timing_panel.set_tx_power_enabled(True)
        log.error("Launch error: %s", msg)
        QMessageBox.critical(self, "Backend Launch Error", msg)
        self._top_cards.start_stop.set_state("idle")

    def _on_watchdog_timeout(self) -> None:
        """Backend did not exit within timeout — force kill."""
        log.warning("Backend did not stop within timeout, killing")
        self._launcher.kill_backend()

    # ------------------------------------------------------------------
    # Snapshot handling
    # ------------------------------------------------------------------

    def _on_snapshot(self, snap: dict) -> None:
        """Route snapshot data to all live widgets (exception-safe wrapper)."""
        try:
            self._on_snapshot_inner(snap)
        except Exception:
            log.exception("[SNAP] Exception in snapshot handler")

    def _on_snapshot_inner(self, snap: dict) -> None:
        """Route snapshot data to all live widgets.

        During warmup, snapshots are received but metrics widgets are NOT
        updated — only the unified loading bar phase label is updated.
        Once the backend reports readiness (or its bounded degraded-mode
        timeout), normal metrics display begins with counters starting from
        zero (post-warmup baselines).
        """
        state = snap.get("state", "idle")
        seq = snap.get("snapshot_seq", "?")
        n_proc = self._display_frame_count_for_snapshot(snap)
        wu = snap.get("warmup_complete", "?")
        log.info("[SNAP] seq=%s frames=%s warmup_complete=%s gui_warmup_done=%s state=%s",
                 seq, n_proc, wu, self._warmup_complete, state)

        # --- Warmup gating ---
        if not self._warmup_complete:
            backend_warmup_done = snap.get("warmup_complete", False)
            if backend_warmup_done:
                # Exit warmup: hide progress bar, record baselines
                self._warmup_complete = True
                self._constellation_btn.setEnabled(True)
                self._top_cards.start_stop.startup_progress.stop()
                self._top_cards.start_stop.set_state("running")
                self._control_strip.set_modulation_control_enabled(
                    self._live_modulation_switching_enabled
                    and not self._pending_modulation_restart
                )
                self._ber_baseline = len(snap.get("ber_series", []))
                self._frame_baseline = self._display_frame_count_for_snapshot(snap)
                supp = snap.get("suppression", {})
                self._ber_computed_baseline = supp.get("total_ber_computed", 0)
                if snap.get("warmup_timed_out", False):
                    log.warning(
                        "Startup readiness timed out; entering degraded display "
                        "(readiness=%s, ber_baseline=%d, frame_baseline=%d)",
                        snap.get("startup_readiness", {}),
                        self._ber_baseline,
                        self._frame_baseline,
                    )
                else:
                    log.info(
                        "Receiver ready; entering active display "
                        "(ber_baseline=%d, frame_baseline=%d)",
                        self._ber_baseline,
                        self._frame_baseline,
                    )
            else:
                # Still in warmup: update loading bar phase label, suppress metrics.
                readiness = snap.get("startup_readiness", {})
                if not readiness.get("radio_ready", False):
                    phase = "Starting radio..."
                elif not readiness.get("calibration_complete", False):
                    phase = (
                        "Calibrating packet LTF... "
                        f"{readiness.get('calibration_packets', 0)}/"
                        f"{readiness.get('calibration_packets_required', 20)}"
                    )
                else:
                    phase = (
                        "Validating receiver outputs... "
                        f"{readiness.get('post_calibration_ber_points', 0)}/"
                        f"{readiness.get('post_calibration_ber_points_required', 3)}"
                    )
                self._top_cards.start_stop.startup_progress.set_phase(phase)
                self._top_cards.sdr_link.update_state(state)
                self._update_status_text("warming up", snap.get("session_id", "--") or "--",
                                         0, 0, None, 0)
                # Detect terminal states even during warmup
                if state in ("stopped", "error"):
                    self._warmup_complete = True
                    self._top_cards.start_stop.startup_progress.stop()
                    self._poller.stop()
                    self._top_cards.start_stop.set_state(state)
                    self._control_strip.set_power_control_enabled(True)
                    self._control_strip.set_modulation_control_enabled(
                        self._live_modulation_switching_enabled
                        and not self._pending_modulation_restart
                    )
                    self._control_strip.set_model_control_enabled(True)
                    self._control_strip.set_frequency_control_enabled(True)
                    self._control_strip.set_source_controls_enabled(True)
                    self._timing_panel.set_tx_power_enabled(True)
                return

        # --- Normal active display ---
        # Post-warmup BER: slice ber_series from the baseline so the GUI
        # average and chart reflect only the stable operating period.
        full_ber_series = snap.get("ber_series", [])
        post_warmup_series = full_ber_series[self._ber_baseline:]

        # Keep the displayed frame count tied to the backend's actual
        # processed-frame count.  Subtracting a warmup baseline can make
        # the GUI show "Frames: 0" even when decode/BER are working.
        supp = snap.get("suppression", {})
        display_frames = self._display_frame_count_for_snapshot(snap)
        display_ber_computed = max(0, supp.get("total_ber_computed", 0) - self._ber_computed_baseline)

        # Build a display-only snapshot view with post-warmup data
        display_snap = dict(snap)
        display_snap["ber_series"] = post_warmup_series
        # Weighted BER comes from the engine (total_errors / total_bits)
        display_snap["average_ber"] = snap.get("average_ber")
        # Override suppression counts for display
        display_snap["suppression"] = dict(supp)
        display_snap["suppression"]["total_processed"] = display_frames
        display_snap["suppression"]["total_ber_computed"] = display_ber_computed

        self._top_cards.update_from_snapshot(display_snap)
        self._ber_chart.update_from_snapshot(display_snap)
        self._timing_panel.update_from_snapshot(display_snap)
        self._channel_panel.update_from_snapshot(display_snap)
        scan = display_snap.get("ber_snr_scan") or {}
        synthetic_scan_running = (
            scan.get("scan_type") == "synthetic_noise"
            and scan.get("status") == "running"
        )
        self._channel_panel.set_controls_enabled(not synthetic_scan_running)
        self._control_strip.update_from_snapshot(display_snap)
        self._control_strip.set_modulation_control_enabled(
            self._live_modulation_switching_enabled
            and state == "running"
            and not self._pending_modulation_restart
        )
        self._capture_synthetic_scan_completion(display_snap)

        # Status bar
        session_id = snap.get("session_id", "--") or "--"
        n_ber = len(post_warmup_series) if post_warmup_series else display_ber_computed
        avg = display_snap.get("average_ber")
        avg_ai = display_snap.get("average_ai_ber")
        n_supp = supp.get("total_suppressed", 0)
        self._update_status_text(
            state, session_id, display_frames, n_ber, avg, n_supp, avg_ai,
            snap.get(
                "successful_bong_adaptations",
                snap.get("ai_training_updates_published", 0),
            ),
            snap.get("ai_adaptation_weight_delta", {}),
            architecture=snap.get("equalizer_architecture", "legacy"),
        )

        # Show suppression reasons in tooltip on status bar
        reasons = supp.get("suppression_reasons", {})
        if reasons:
            tip_lines = [f"{k}: {v}" for k, v in reasons.items() if v > 0]
            self._status_label.setToolTip("Suppression reasons:\n" + "\n".join(tip_lines))

        # Detect terminal states
        if state in ("stopped", "error"):
            self._poller.stop()
            self._top_cards.start_stop.set_state(state)
            self._control_strip.set_power_control_enabled(True)
            self._control_strip.set_modulation_control_enabled(
                self._live_modulation_switching_enabled
                and not self._pending_modulation_restart
            )
            self._control_strip.set_model_control_enabled(True)
            self._control_strip.set_frequency_control_enabled(True)
            self._control_strip.set_source_controls_enabled(True)
            self._timing_panel.set_tx_power_enabled(True)

    def _capture_synthetic_scan_completion(self, snap: dict) -> None:
        """Save a full-window screenshot once per synthetic scan completion."""
        scan = snap.get("ber_snr_scan") or {}
        if scan.get("scan_type") != "synthetic_noise":
            return
        status = str(scan.get("status") or "")
        if (
            status == "completed"
            and self._last_synthetic_scan_status != "completed"
        ):
            modulation = self._modulation_filename_label(
                scan.get("modulation") or snap.get("modulation") or ""
            )
            if modulation == "UNKNOWN":
                modulation = self._active_modulation_label or "UNKNOWN"
            channel_display_state = None
            channel_panel = getattr(self, "_channel_panel", None)
            if channel_panel is not None and hasattr(
                channel_panel, "show_completed_scan"
            ):
                channel_display_state = channel_panel.show_completed_scan(scan)

            def save_completed_scan() -> None:
                try:
                    self._save_demo_screenshot(
                        "synthetic_noise_scan_completed", modulation
                    )
                finally:
                    if channel_display_state is not None:
                        channel_panel.restore_display(channel_display_state)

            # Let the completed title and recorded scan channel reach the
            # native window surface before screen.grabWindow captures it.
            self.repaint()
            QTimer.singleShot(150, save_completed_scan)
        self._last_synthetic_scan_status = status

    def _save_demo_screenshot(
        self, stem: str, modulation: Optional[str] = None
    ) -> None:
        """Save the complete native GUI window into the active run folder."""
        if self._run_folder is None:
            return
        self._run_folder.mkdir(parents=True, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        modulation_label = modulation or self._active_modulation_label or "UNKNOWN"
        out_path = self._run_folder / f"{stem}_{modulation_label}_{timestamp}.png"
        window_handle = self.windowHandle()
        screen = window_handle.screen() if window_handle is not None else None
        pixmap = (
            screen.grabWindow(int(self.winId()))
            if screen is not None
            else QPixmap()
        )
        if pixmap.isNull() or pixmap.width() <= 1 or pixmap.height() <= 1:
            pixmap = self.grab()
        if pixmap.isNull() or pixmap.width() <= 1 or pixmap.height() <= 1:
            log.warning("Failed to capture demo screenshot: invalid pixmap")
            return
        if pixmap.save(str(out_path), "PNG"):
            log.info("Saved demo screenshot: %s", out_path)
        else:
            log.warning("Failed to save demo screenshot: %s", out_path)

    def _read_final_snapshot(self) -> None:
        """Read the snapshot file one last time after backend exit.

        Recorded mode backends exit almost immediately. The poller may not
        have fired before _on_backend_stopped, so we do one forced read here
        to ensure all widgets see the final results.
        """
        if self._run_folder is None:
            return
        snap_path = self._run_folder / "metrics_snapshot.json"
        if not snap_path.exists():
            return
        try:
            snap = json.loads(snap_path.read_text(encoding="utf-8"))
            self._on_snapshot(snap)
        except Exception:
            pass

    def _maybe_report_zero_frame_failure(self) -> None:
        """Show a clearer warning when txrx dies before any frames are processed."""
        if self._run_folder is None or self._control_strip.is_recorded_mode:
            return

        snap_path = self._run_folder / "metrics_snapshot.json"
        txrx_log_path = self._run_folder / "txrx.log"
        if not snap_path.exists() or not txrx_log_path.exists():
            return

        try:
            snap = json.loads(snap_path.read_text(encoding="utf-8"))
        except Exception:
            return

        try:
            txrx_log = txrx_log_path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            return

        total_processed = int((snap.get("suppression") or {}).get("total_processed") or 0)
        if total_processed > 0:
            return

        transport_markers = (
            "Unable to refill buffer",
            "Unable to push buffer",
            "ERROR: READ LINE: -10053",
            "ERROR: READ LINE: -10054",
            "ERROR: READ INTEGER: -10054",
            "[AI-EXTRACT] SHUTDOWN: 0 packets emitted",
        )
        if not any(marker in txrx_log for marker in transport_markers):
            return

        log.warning(
            "Session ended with zero processed frames and txrx transport errors; "
            "likely Pluto/IIO stream drop"
        )
        QMessageBox.warning(
            self,
            "No Frames Processed",
            "The TXRX flowgraph stopped before any frames were processed.\n\n"
            "Detected Pluto/IIO transport errors in txrx.log "
            "(for example 10053/10054 and buffer refill/push failures).\n\n"
            "This looks like an SDR stream/connection failure, not a BER graph bug.",
        )

    def _update_status_text(self, state, session_id, n_proc, n_ber, avg, n_supp,
                            avg_ai=None, successful_bong_adaptations=0,
                            adaptation_weight_delta=None,
                            architecture="legacy"):
        run_info = ""
        if self._run_folder is not None:
            run_info = f"  |  Folder: {self._run_folder.name}"
        weight_delta = max(
            (
                float(values.get("absolute_l2", 0.0) if name.startswith("waveform_bong_")
                      else values.get("relative_l2", 0.0))
                for name, values in (adaptation_weight_delta or {}).items()
            ),
            default=0.0,
        )
        change_label = (
            "BONG weight change (L2)" if any(
                name.startswith("waveform_bong_") for name in (adaptation_weight_delta or {})
            ) else "BONG weight change"
        )
        self._status_label.setText(
            f"Session: {session_id}{run_info}  |  "
            f"Frames: {n_proc:,}  |  Successful BONG adaptations: "
            f"{int(successful_bong_adaptations or 0):,}  |  "
            f"{change_label}: {weight_delta:.3e}  |  Suppressed: {n_supp:,}"
        )

    @staticmethod
    def _modulation_filename_label(modulation: str) -> str:
        """Map internal modulation values to compact screenshot labels."""
        mapping = {
            "bpsk_1_2": "BPSK",
            "qpsk_1_2": "QPSK",
            "qam16_1_2": "16QAM",
            "qam64_2_3": "64QAM",
        }
        return mapping.get(str(modulation).strip().lower(), "UNKNOWN")

    @staticmethod
    def _extract_recorded_modulation(run_config: dict) -> str:
        """Return modulation from either top-level or nested session_config."""
        modulation = run_config.get("modulation")
        if modulation:
            return str(modulation)
        session_cfg = run_config.get("session_config") or {}
        modulation = session_cfg.get("modulation")
        return str(modulation) if modulation else ""

    def _display_frame_count_for_snapshot(self, snap: dict) -> int:
        """Return the best available frame count for live or recorded display."""
        supp = snap.get("suppression", {}) or {}
        if snap.get('arm_frontend'):
            return int(snap.get('ai_packets_processed',0) or 0)
        total_processed = supp.get("total_processed")
        if total_processed is not None:
            try:
                total_processed_i = int(total_processed)
            except (TypeError, ValueError):
                total_processed_i = 0
            if total_processed_i > 0 or not self._control_strip.is_recorded_mode:
                return total_processed_i

        # Recorded replays can still surface progress through the ai_raw-only
        # path even when bundle-style suppression accounting is sparse.
        if self._control_strip.is_recorded_mode:
            for key in ("classical_computed_count", "paired_count", "ai_packets_processed"):
                value = snap.get(key)
                if value is not None:
                    try:
                        return int(value)
                    except (TypeError, ValueError):
                        continue
            ber_series = snap.get("ber_series") or []
            return len(ber_series)

        return 0

    # ------------------------------------------------------------------
    # Training toggle
    # ------------------------------------------------------------------

    def _on_training_toggle(self, enabled: bool) -> None:
        """Write signal file to toggle AI training in the backend.

        The TrainingCard updates its display immediately (user intent).
        The backend picks up the file on its next snapshot tick (~500ms).
        """
        if self._run_folder is None:
            return
        toggle_path = self._run_folder / "ai_training_toggle"
        try:
            toggle_path.write_text("1" if enabled else "0", encoding="utf-8")
        except OSError as exc:
            log.warning("Failed to write training toggle: %s", exc)

    # ------------------------------------------------------------------
    # Constellation capture
    # ------------------------------------------------------------------

    def _on_ber_dot_clicked(self, packet_id: int, display_index: int) -> None:
        """User clicked a BER dot — show constellation for that packet.

        If the backend is running, triggers live capture.
        If stopped, loads from the saved constellation buffer on disk.
        """
        if self._run_folder is None:
            return
        if self._launcher.is_running:
            self._constellation_live_refresh = False
            self._constellation_refresh_timer.stop()
            self._trigger_constellation_capture(
                f"capture:{packet_id}:{display_index}"
            )
        else:
            self._load_constellation_from_buffer(packet_id, display_index)

    def _on_constellation_capture(self) -> None:
        """Write trigger file for latest packet, wait for backend, then plot."""
        if self._run_folder is None:
            return
        self._constellation_live_refresh = True
        self._trigger_constellation_capture("capture")

    def _trigger_constellation_capture(
        self, trigger_content: str, background: bool = False
    ) -> None:
        """Shared trigger: write file, poll for result, then plot."""
        if self._const_timer.isActive():
            return
        self._constellation_capture_background = background
        if not background:
            self._constellation_btn.setEnabled(False)
            self._constellation_btn.setText("Capturing...")

        # Remove old capture so we can detect the fresh one
        old_npz = self._run_folder / "constellation_capture.npz"
        if old_npz.exists():
            old_npz.unlink()

        # Write trigger (e.g. "capture" or "capture:123")
        trigger = self._run_folder / "constellation_trigger"
        trigger.write_text(trigger_content, encoding="utf-8")

        # Poll for the result file (backend generates on next snapshot tick)
        self._const_poll_count = 0
        self._const_timer.start()

    def _refresh_live_constellation(self) -> None:
        """Refresh the latest noisy-IQ constellation once per second."""
        viewer_visible = (
            self._constellation_viewer is not None
            and self._constellation_viewer.isVisible()
        )
        if not viewer_visible or not self._launcher.is_running:
            self._constellation_refresh_timer.stop()
            return
        self._trigger_constellation_capture("capture", background=True)

    def _poll_constellation(self) -> None:
        self._const_poll_count += 1
        npz_path = self._run_folder / "constellation_capture.npz"

        if npz_path.exists():
            self._const_timer.stop()
            if not self._constellation_capture_background:
                self._constellation_btn.setText("Capture Constellation")
                self._constellation_btn.setEnabled(True)
            try:
                self._plot_constellation(npz_path)
                if self._constellation_live_refresh:
                    self._constellation_refresh_timer.start()
            except Exception:
                log.exception("Failed to plot constellation")
            return

        if self._const_poll_count > 20:  # 6 second timeout
            self._const_timer.stop()
            if not self._constellation_capture_background:
                self._constellation_btn.setText("Capture Constellation")
                self._constellation_btn.setEnabled(True)
            log.warning("Constellation capture timed out")

    def _plot_constellation(self, npz_path: Path) -> None:
        """Generate constellation plot with an LTF view plus 4×N DATA views."""
        import numpy as np

        data = np.load(str(npz_path), allow_pickle=False)

        # --- Error check: backend wrote an error sentinel ---
        if "error" in data:
            msg = str(data["error_msg"]) if "error_msg" in data else (
                "No AI constellation data available yet.\n"
                "Wait for at least one packet to be processed before capturing."
            )
            QMessageBox.warning(self, "Constellation Capture Failed", msg)
            return

        n_bpsc = int(data["n_bpsc"])
        n_frames = int(data["n_frames"])
        ltf_is_single = (
            "ltf_input" in data and np.asarray(data["ltf_input"]).size > 0
        )

        ltf_avg = (
            data["ltf_input"] if ltf_is_single
            else data["ltf_avg"] if "ltf_avg" in data
            else None
        )
        ltf_ref = (data["ltf_ref"] if "ltf_ref" in data else None)
        ltf_expanded = (
            data["ltf_expanded"] if "ltf_expanded" in data else None
        )
        ltf_expanded_ideal = (
            data["ltf_expanded_ideal"]
            if "ltf_expanded_ideal" in data else None
        )
        raw = data["raw"]        # (n, 48) complex
        preeq = data["preeq"]    # (n, 48) complex
        ai_eq = data["ai_eq"]    # (n, 48) complex
        ls_eq = data["ls_eq"]    # (n, 48) complex
        packet_id = int(data["packet_id"]) if "packet_id" in data else -1
        display_index = int(data["display_index"]) if "display_index" in data else -1
        ai_frame_ber = (np.asarray(data["ai_frame_ber"], dtype=np.float64)
                        if "ai_frame_ber" in data
                        else np.full(n_frames, np.nan, dtype=np.float64))
        cl_frame_ber = (np.asarray(data["cl_frame_ber"], dtype=np.float64)
                        if "cl_frame_ber" in data
                        else np.full(n_frames, np.nan, dtype=np.float64))
        frame_indices = (np.asarray(data["frame_indices"], dtype=np.int64)
                         if "frame_indices" in data
                         else np.arange(n_frames, dtype=np.int64))

        def _mean_or_nan(arr: np.ndarray) -> float:
            valid = arr[np.isfinite(arr)] if arr.size else arr
            return float(valid.mean()) if valid.size else float("nan")

        ai_total_ber = _mean_or_nan(ai_frame_ber)
        cl_total_ber = _mean_or_nan(cl_frame_ber)
        n_total_frames = int(ai_frame_ber.size if ai_frame_ber.size else cl_frame_ber.size)

        # --- Validate data integrity ---
        if n_frames == 0 or raw.size == 0:
            QMessageBox.warning(
                self, "Constellation Capture Failed",
                "Captured packet contains no DATA frames.\n"
                "This can happen if the packet was too short.",
            )
            return

        # Check for degenerate data (all zeros / near-zero)
        all_symbols = np.concatenate([raw.ravel(), preeq.ravel(),
                                       ai_eq.ravel(), ls_eq.ravel()])
        if np.all(np.abs(all_symbols) < 1e-10):
            QMessageBox.warning(
                self, "Constellation Capture Failed",
                "All captured symbols are zero — the data is invalid.\n"
                "Try capturing again after the system has stabilised.",
            )
            return

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # Ideal constellation points
        if n_bpsc == 1:
            ideal = np.array([-1, 1], dtype=complex)
            mod_name = "BPSK"
        elif n_bpsc == 2:
            s = 1.0 / np.sqrt(2)
            ideal = np.array([s+1j*s, s-1j*s, -s+1j*s, -s-1j*s])
            mod_name = "QPSK"
        elif n_bpsc == 4:
            s = 1.0 / np.sqrt(10)
            pts = []
            for i_sign in [1, -1]:
                for i_mag in [1, 3]:
                    for q_sign in [1, -1]:
                        for q_mag in [1, 3]:
                            pts.append(i_sign * i_mag * s + 1j * q_sign * q_mag * s)
            ideal = np.array(pts)
            mod_name = "16-QAM"
        else:
            ideal = np.array([-1, 1], dtype=complex)
            mod_name = f"n_bpsc={n_bpsc}"

        views = [
            ("Noisy IQ (post-overlay FFT)", raw),
            ("After Phase Correction", preeq),
            ("After AI Equalization", ai_eq),
            ("After LS-MMSE Equalization", ls_eq),
        ]

        # Build title with packet identification
        if display_index >= 0:
            pkt_label = f"Packet #{display_index}"
        elif packet_id >= 0:
            pkt_label = f"Packet (latest, id={packet_id})"
        else:
            pkt_label = "Packet (latest)"

        fig = plt.figure(figsize=(3 * n_frames, 14))
        gs = fig.add_gridspec(5, n_frames, height_ratios=[1.15, 1, 1, 1, 1])
        ltf_gs = gs[0, :].subgridspec(1, 2)
        ax_ltf = fig.add_subplot(ltf_gs[0, 0])
        ax_ltf_expanded = fig.add_subplot(ltf_gs[0, 1])
        axes = np.empty((4, n_frames), dtype=object)
        for row in range(4):
            for col in range(n_frames):
                axes[row, col] = fig.add_subplot(gs[row + 1, col])

        def _fmt_ber(v: float) -> str:
            return "—" if not np.isfinite(v) else f"{v * 100:.1f}%"

        title = f"Constellation — {mod_name} — {pkt_label}"
        if n_total_frames:
            title += (
                f"\nPacket-total BER over {n_total_frames} DATA frames:  "
                f"AI {_fmt_ber(ai_total_ber)}   LMMSE {_fmt_ber(cl_total_ber)}   "
                f"(showing {n_frames} highest-BER frames)"
            )
        fig.suptitle(title, fontsize=13, fontweight="bold")

        colors = plt.cm.tab10(np.linspace(0, 1, len(ideal)))

        if ltf_avg is not None and ltf_ref is not None:
            ltf_avg = np.asarray(ltf_avg, dtype=np.complex128).ravel()
            ltf_ref = np.asarray(ltf_ref, dtype=np.complex128).ravel()
            if ltf_avg.size and ltf_ref.size:
                for idx, pt in enumerate(ltf_ref):
                    ax_ltf.plot(
                        pt.real, pt.imag, "x", color=colors[idx % len(colors)],
                        markersize=8, markeredgewidth=1.8, zorder=5,
                    )
                dists = np.abs(ltf_avg[:, None] - ltf_ref[None, :])
                nearest = np.argmin(dists, axis=1)
                for idx in range(len(ltf_ref)):
                    mask = nearest == idx
                    if mask.any():
                        ax_ltf.scatter(
                            ltf_avg[mask].real, ltf_avg[mask].imag,
                            s=18, c=[colors[idx % len(colors)]], alpha=0.65, zorder=3,
                        )
                ax_ltf.axhline(0, color="#ccc", linewidth=0.5)
                ax_ltf.axvline(0, color="#ccc", linewidth=0.5)
                ax_ltf.set_aspect("equal")
                ax_ltf.grid(True, alpha=0.2)
                ax_ltf.set_title(
                    (
                        "BONG Input: one packet LTF field (post-Y/H, 52 active carriers)"
                        if ltf_is_single
                        else "Legacy LTF Avg (2 symbols, post-Y/H, 52 active carriers)"
                    ),
                    fontsize=10,
                )
                ax_ltf.set_ylabel("LTF", fontsize=10)
                ltf_pts = np.concatenate([ltf_avg, ltf_ref])
                lim = max(
                    float(np.max(np.abs(ltf_pts.real))) if ltf_pts.size else 1.0,
                    float(np.max(np.abs(ltf_pts.imag))) if ltf_pts.size else 1.0,
                ) * 1.3
                lim = max(lim, 1.0)
                ax_ltf.set_xlim(-lim, lim)
                ax_ltf.set_ylim(-lim, lim)

        if (
            ltf_expanded is not None
            and ltf_expanded_ideal is not None
            and np.asarray(ltf_expanded).size
            and np.asarray(ltf_expanded_ideal).size
        ):
            expanded = np.asarray(ltf_expanded, dtype=np.complex128).ravel()
            expanded_ideal = np.asarray(
                ltf_expanded_ideal, dtype=np.complex128
            ).ravel()
            expanded_colors = plt.cm.tab20(
                np.linspace(0, 1, len(expanded_ideal))
            )
            nearest = np.argmin(
                np.abs(expanded[:, None] - expanded_ideal[None, :]), axis=1
            )
            for idx, pt in enumerate(expanded_ideal):
                ax_ltf_expanded.plot(
                    pt.real, pt.imag, "x", color=expanded_colors[idx],
                    markersize=10, markeredgewidth=2.0, zorder=5,
                )
                mask = nearest == idx
                if mask.any():
                    ax_ltf_expanded.scatter(
                        expanded[mask].real, expanded[mask].imag,
                        s=12, c=[expanded_colors[idx]], alpha=0.55, zorder=3,
                    )
                if len(expanded_ideal) <= 4 and mask.any():
                    ax_ltf_expanded.annotate(
                        f"{int(mask.sum())} samples",
                        (pt.real, pt.imag), xytext=(8, 8),
                        textcoords="offset points", fontsize=8,
                        color=expanded_colors[idx],
                    )
            ax_ltf_expanded.axhline(0, color="#ccc", linewidth=0.5)
            ax_ltf_expanded.axvline(0, color="#ccc", linewidth=0.5)
            ax_ltf_expanded.set_aspect("equal")
            ax_ltf_expanded.grid(True, alpha=0.2)
            ax_ltf_expanded.set_title(
                f"Measured LTF Expansion to {mod_name}: {len(expanded_ideal)} clusters",
                fontsize=10,
            )
            ax_ltf_expanded.set_ylabel("Expanded target", fontsize=10)
            expanded_all = np.concatenate((expanded, expanded_ideal))
            expanded_lim = max(
                float(np.max(np.abs(expanded_all.real))),
                float(np.max(np.abs(expanded_all.imag))),
                1.0,
            ) * 1.2
            ax_ltf_expanded.set_xlim(-expanded_lim, expanded_lim)
            ax_ltf_expanded.set_ylim(-expanded_lim, expanded_lim)
        else:
            ax_ltf_expanded.axis("off")
            ax_ltf_expanded.set_title(
                "LTF expansion unavailable for this legacy capture",
                fontsize=10,
            )

        for row, (title, frames) in enumerate(views):
            for col in range(n_frames):
                ax = axes[row, col]
                symbols = frames[col]  # (48,) complex

                # Color each symbol by nearest ideal point
                for idx, pt in enumerate(ideal):
                    ax.plot(pt.real, pt.imag, "x", color=colors[idx],
                            markersize=10, markeredgewidth=2, zorder=5)

                dists = np.abs(symbols[:, None] - ideal[None, :])  # (48, n_ideal)
                nearest = np.argmin(dists, axis=1)

                for idx in range(len(ideal)):
                    mask = nearest == idx
                    if mask.any():
                        ax.scatter(symbols[mask].real, symbols[mask].imag,
                                   s=12, c=[colors[idx]], alpha=0.6, zorder=3)

                ax.axhline(0, color="#ccc", linewidth=0.5)
                ax.axvline(0, color="#ccc", linewidth=0.5)
                ax.set_aspect("equal")
                ax.grid(True, alpha=0.2)

                if row == 0:
                    frame_idx = int(frame_indices[col]) if col < frame_indices.size else col
                    ai_txt = _fmt_ber(float(ai_frame_ber[frame_idx])
                                      if 0 <= frame_idx < ai_frame_ber.size
                                      else float("nan"))
                    ls_txt = _fmt_ber(float(cl_frame_ber[frame_idx])
                                      if 0 <= frame_idx < cl_frame_ber.size
                                      else float("nan"))
                    ax.set_title(
                        f"DATA frame {frame_idx}\nAI {ai_txt}  |  LMMSE {ls_txt}",
                        fontsize=9,
                    )
                if col == 0:
                    ax.set_ylabel(title, fontsize=10)

                # Set axis limits based on data range with padding
                all_pts = np.concatenate([symbols, ideal])
                lim = max(np.abs(all_pts.real).max(), np.abs(all_pts.imag).max()) * 1.3
                ax.set_xlim(-lim, lim)
                ax.set_ylim(-lim, lim)

        plt.tight_layout(rect=[0, 0, 1, 0.95])

        # Save and open
        out_path = self._run_folder / "constellation_capture.png"
        fig.savefig(str(out_path), dpi=120, bbox_inches="tight")
        plt.close(fig)

        pixmap = QPixmap(str(out_path))
        if self._constellation_viewer is None:
            self._constellation_viewer = QWidget(self, Qt.Window)
            self._constellation_viewer.setWindowTitle(
                "Live Constellation Capture - refreshes every second"
            )
            viewer_layout = QVBoxLayout(self._constellation_viewer)
            scroll = QScrollArea(self._constellation_viewer)
            scroll.setWidgetResizable(False)
            self._constellation_viewer_label = QLabel()
            self._constellation_viewer_label.setAlignment(
                Qt.AlignLeft | Qt.AlignTop
            )
            scroll.setWidget(self._constellation_viewer_label)
            viewer_layout.addWidget(scroll)
            self._constellation_viewer.resize(1500, 850)
        self._constellation_viewer_label.setPixmap(pixmap)
        self._constellation_viewer_label.resize(pixmap.size())
        self._constellation_viewer.show()
        self._constellation_viewer.raise_()
        self._constellation_viewer.activateWindow()
        log.info("Constellation plot saved and refreshed: %s", out_path)

    def _load_constellation_from_buffer(
        self, packet_id: int, display_index: int = -1
    ) -> None:
        """Load constellation for a specific packet from the saved buffer file."""
        buf_path = self._run_folder / "constellation_buffer.npz"
        if not buf_path.exists():
            QMessageBox.warning(
                self, "Constellation Capture Failed",
                "No constellation buffer file found.\n"
                "The session may not have processed any packets.",
            )
            return
        try:
            import numpy as np
            buf = np.load(str(buf_path), allow_pickle=False)
            prefix = f"pid_{packet_id}"
            key = f"{prefix}_raw"
            if key not in buf:
                QMessageBox.warning(
                    self, "Constellation Capture Failed",
                    f"Packet {packet_id} is no longer in the "
                    f"constellation buffer (evicted).",
                )
                return
            # Write a temporary .npz in the same format _plot_constellation expects
            tmp_path = self._run_folder / "constellation_capture.npz"
            n_frames_out = int(buf[f"{prefix}_n_frames"])
            ai_fb_key = f"{prefix}_ai_frame_ber"
            cl_fb_key = f"{prefix}_cl_frame_ber"
            fi_key = f"{prefix}_frame_indices"
            ai_fb = (buf[ai_fb_key] if ai_fb_key in buf
                     else np.full(n_frames_out, np.nan, dtype=np.float64))
            cl_fb = (buf[cl_fb_key] if cl_fb_key in buf
                     else np.full(n_frames_out, np.nan, dtype=np.float64))
            frame_indices = (buf[fi_key] if fi_key in buf
                             else np.arange(n_frames_out, dtype=np.int64))
            np.savez(
                str(tmp_path),
                n_bpsc=int(buf[f"{prefix}_n_bpsc"]),
                n_frames=n_frames_out,
                ltf_input=(buf[f"{prefix}_ltf_input"] if f"{prefix}_ltf_input" in buf else np.array([], dtype=np.complex128)),
                ltf_avg=(buf[f"{prefix}_ltf_avg"] if f"{prefix}_ltf_avg" in buf else np.array([], dtype=np.complex128)),
                ltf_ref=(buf[f"{prefix}_ltf_ref"] if f"{prefix}_ltf_ref" in buf else np.array([], dtype=np.complex128)),
                ltf_training_target=(buf[f"{prefix}_ltf_training_target"] if f"{prefix}_ltf_training_target" in buf else np.array([], dtype=np.complex128)),
                ltf_expanded=(buf[f"{prefix}_ltf_expanded"] if f"{prefix}_ltf_expanded" in buf else np.array([], dtype=np.complex128)),
                ltf_expanded_ideal=(buf[f"{prefix}_ltf_expanded_ideal"] if f"{prefix}_ltf_expanded_ideal" in buf else np.array([], dtype=np.complex128)),
                raw=buf[f"{prefix}_raw"],
                preeq=buf[f"{prefix}_preeq"],
                ai_eq=buf[f"{prefix}_ai_eq"],
                ls_eq=buf[f"{prefix}_ls_eq"],
                ai_frame_ber=ai_fb,
                cl_frame_ber=cl_fb,
                frame_indices=frame_indices,
                packet_id=packet_id,
                display_index=display_index,
            )
            self._plot_constellation(tmp_path)
        except Exception:
            log.exception("Failed to load constellation from buffer")

    # ------------------------------------------------------------------
    # Screen changes
    # ------------------------------------------------------------------

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._apply_responsive_scale()

    def _set_center_splitter_ratio(self) -> None:
        """Give plots two-thirds and receiver controls one-third of the row."""
        available = self._center_splitter.width() - self._center_splitter.handleWidth()
        if available <= 0:
            return
        right_width = max(
            self._timing_panel.minimumWidth(),
            int(round(available / 3.0)),
        )
        right_width = min(right_width, available)
        self._center_splitter.setSizes([available - right_width, right_width])

    def _apply_responsive_scale(self, force: bool = False) -> None:
        width = max(self.width(), self.minimumWidth())
        height = max(self.height(), self.minimumHeight())
        changed = set_ui_scale_for_size(width, height)
        current_scale = ui_scale()
        if not force and not changed and self._last_applied_ui_scale == current_scale:
            return
        self._last_applied_ui_scale = current_scale

        self._root_layout.setContentsMargins(10, 8, 10, 8)
        self._root_layout.setSpacing(max(3, int(round(4 * current_scale))))
        self._title_row.setSpacing(max(6, int(round(10 * current_scale))))
        self._title_label.setStyleSheet(
            f"{fs('value')}; font-weight: bold; color: #212529; background: transparent;"
        )
        if self._logo_label is not None and self._logo_pixmap is not None:
            self._logo_label.setPixmap(
                self._logo_pixmap.scaledToHeight(
                    max(24, int(round(32 * current_scale))),
                    Qt.SmoothTransformation,
                )
            )
        self._ber_chart.setMinimumHeight(max(120, int(round(150 * current_scale))))
        self._timing_panel.setMinimumHeight(max(96, int(round(120 * current_scale))))
        self._constellation_btn.setMaximumHeight(max(22, int(round(26 * current_scale))))
        self._constellation_btn.setStyleSheet(
            "QPushButton { background: #6c757d; color: white; border: none; "
            f"border-radius: 4px; padding: 2px 12px; {fs('body')}; font-weight: bold; }}"
            "QPushButton:hover { background: #5a6268; }"
            "QPushButton:disabled { background: #ced4da; }"
        )
        self._status_label.setStyleSheet(
            f"{fs('body')}; color: #495057; background: white; "
            "border: 1px solid #dde1e6; border-radius: 4px; padding: 6px 12px;"
        )
        for widget in (
            self._top_cards,
            self._ber_chart,
            self._timing_panel,
            self._channel_panel,
            self._control_strip,
        ):
            refresh = getattr(widget, "refresh_ui_scale", None)
            if callable(refresh):
                refresh()

    def showEvent(self, event):
        """Wire up screen-change handling once the native window exists."""
        super().showEvent(event)
        handle = self.windowHandle()
        if handle is not None and not getattr(self, "_screen_signal_wired", False):
            handle.screenChanged.connect(self._on_screen_changed)
            self._screen_signal_wired = True
        self._apply_responsive_scale(force=True)
        # Size hints differ greatly between the chart and the text panel, so
        # stretch factors alone do not produce the requested 2:1 proportion.
        QTimer.singleShot(0, self._set_center_splitter_ratio)

    def _on_screen_changed(self, screen) -> None:
        """Re-fit the window to the new screen so content isn't clipped.

        Qt keeps the window's physical size when it crosses monitors. On a
        smaller display that can leave rows clipped below the visible area,
        so we shrink the window to the new screen's available geometry with
        a 4% safe margin and re-center it.
        """
        if screen is None:
            return
        avail = screen.availableGeometry()
        margin_x = max(24, int(avail.width() * 0.06))
        margin_y = max(24, int(avail.height() * 0.06))
        target_w = min(self.width(), avail.width() - 2 * margin_x)
        target_h = min(self.height(), avail.height() - 2 * margin_y)
        self.resize(target_w, target_h)
        self.move(
            avail.x() + (avail.width() - target_w) // 2,
            avail.y() + (avail.height() - target_h) // 2,
        )
        self._apply_responsive_scale(force=True)
        QTimer.singleShot(0, self._set_center_splitter_ratio)

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def closeEvent(self, event):
        """Ensure backend is stopped when the GUI window closes."""
        if getattr(self, '_closing', False):
            event.ignore()
            return
        self._closing = True
        if not getattr(self, '_display_only_dashboard', False):
            import os
            exit_path = os.environ.get('WIFI_APPLICATION_EXIT_FILE')
            if exit_path:
                try:
                    Path(exit_path).write_text('exit\n', encoding='utf8')
                except OSError:
                    log.exception('Cannot write application exit request')
        self._pending_modulation_restart = False
        self._shutdown_watchdog.stop()
        self._const_timer.stop()
        self._constellation_refresh_timer.stop()
        if self._launcher.is_running:
            self._launcher.stop_backend()
            deadline = time.monotonic()+15
            while self._launcher.is_running and time.monotonic()<deadline:
                from PyQt5.QtWidgets import QApplication
                QApplication.processEvents()
                time.sleep(.05)
            self._launcher.kill_backend()
        self._poller.stop()
        super().closeEvent(event)
