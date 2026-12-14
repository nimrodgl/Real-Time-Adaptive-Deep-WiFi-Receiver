"""
Receiver controls and decoded MAC payload panel.
"""

from contracts.hardware import (
    PLUTO_RX_GAIN_MAX_DB,
    PLUTO_RX_GAIN_MIN_DB,
    PLUTO_RX_GAIN_STEP_DB,
    PLUTO_TX_ATTENUATION_MAX_DB,
    PLUTO_TX_ATTENUATION_MIN_DB,
    PLUTO_TX_ATTENUATION_STEP_DB,
)
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QSizePolicy,
    QVBoxLayout,
)

from gui.scale import fs, pt as role_pt, ui_scale


class TimingPanel(QFrame):
    """Right-side receiver controls and decoded payload panel."""

    tx_power_changed = pyqtSignal(float)
    rx_gain_changed = pyqtSignal(float)
    ltf_threshold_changed = pyqtSignal(float)

    _TX_POWER_MIN_DB = -PLUTO_TX_ATTENUATION_MAX_DB
    _TX_POWER_MAX_DB = -PLUTO_TX_ATTENUATION_MIN_DB
    _TX_POWER_DEFAULT_DB = -20
    _RX_GAIN_MIN_DB = PLUTO_RX_GAIN_MIN_DB
    _RX_GAIN_MAX_DB = PLUTO_RX_GAIN_MAX_DB
    _RX_GAIN_DEFAULT_DB = 30
    _LTF_THRESHOLD_MIN = 0.1
    _LTF_THRESHOLD_MAX = 1.0
    _LTF_THRESHOLD_DEFAULT = 0.74
    _PAYLOAD_EXTRA_VISIBLE_LINES = 4

    @staticmethod
    def _combo_style() -> str:
        return (
            "QComboBox { border: 1px solid #dde1e6; border-radius: 4px; "
            f"padding: 2px 8px; {fs('body')}; background: white; color: #212529; }}"
            "QComboBox:disabled { background: #f0f2f5; color: #6c757d; }"
            "QComboBox::drop-down { border: none; }"
            "QComboBox QAbstractItemView { "
            "  background: white; color: #212529; "
            "  selection-background-color: #3498db; selection-color: white; "
            "  border: 1px solid #dde1e6; outline: none; "
            "}"
            "QComboBox QAbstractItemView::item { "
            "  padding: 2px 8px; min-height: 20px; "
            "}"
            "QComboBox QAbstractItemView::item:hover { "
            "  background: #e8f4fd; color: #212529; "
            "}"
            "QComboBox QAbstractItemView::item:selected { "
            "  background: #3498db; color: white; "
            "}"
        )

    def _active_value_style(self) -> str:
        value_pt = 6 if self._compact_layout else max(
            6, min(7, role_pt("caption"))
        )
        return (
            f"font-size: {value_pt}pt; font-weight: bold; "
            "color: #495057; border: none;"
        )

    def _inactive_value_style(self) -> str:
        value_pt = 6 if self._compact_layout else max(
            6, min(7, role_pt("caption"))
        )
        return (
            f"font-size: {value_pt}pt; font-weight: bold; "
            "color: #ced4da; border: none;"
        )

    def __init__(self, parent=None):
        super().__init__(parent)
        self._compact_layout = False
        self.setStyleSheet(
            "QFrame { background: white; border: 1px solid #dde1e6; border-radius: 8px; }"
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 4, 10, 4)
        layout.setSpacing(3)
        self._layout = layout

        self._tx_power_title = QLabel("TX Attenuation (dB)")
        self._tx_power_title.setStyleSheet(
            f"{fs('body')}; font-weight: bold; color: #495057; border: none;"
        )

        self._tx_power_combo = QComboBox()
        tx_steps = int(
            round(
                (PLUTO_TX_ATTENUATION_MAX_DB - PLUTO_TX_ATTENUATION_MIN_DB)
                / PLUTO_TX_ATTENUATION_STEP_DB
            )
        )
        for step in range(tx_steps + 1):
            db = -(PLUTO_TX_ATTENUATION_MIN_DB + step * PLUTO_TX_ATTENUATION_STEP_DB)
            db = round(db, 2)
            self._tx_power_combo.addItem(f"{db:+.2f}", db)
        self._tx_power_combo.setStyleSheet(self._combo_style())
        self.set_tx_power_db(self._TX_POWER_DEFAULT_DB)
        self._tx_power_combo.currentIndexChanged.connect(
            self._on_tx_power_changed)
        self._tx_power_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._tx_power_row = self._build_control_row(
            self._tx_power_title, self._tx_power_combo
        )

        self._rx_gain_title = QLabel("RX Gain (dB)")
        self._rx_gain_title.setStyleSheet(
            f"{fs('body')}; font-weight: bold; color: #495057; border: none;"
        )

        self._rx_gain_combo = QComboBox()
        rx_steps = int(
            round((PLUTO_RX_GAIN_MAX_DB - PLUTO_RX_GAIN_MIN_DB) / PLUTO_RX_GAIN_STEP_DB)
        )
        for step in range(rx_steps + 1):
            db = PLUTO_RX_GAIN_MIN_DB + step * PLUTO_RX_GAIN_STEP_DB
            db = round(db, 2)
            self._rx_gain_combo.addItem(f"{db:+.2f}", db)
        self._rx_gain_combo.setStyleSheet(self._combo_style())
        self.set_rx_gain_db(self._RX_GAIN_DEFAULT_DB)
        self._rx_gain_combo.currentIndexChanged.connect(
            self._on_rx_gain_changed)
        self._rx_gain_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._rx_gain_row = self._build_control_row(
            self._rx_gain_title, self._rx_gain_combo
        )

        self._ltf_threshold_title = QLabel("LTF Threshold")
        self._ltf_threshold_title.setStyleSheet(
            f"{fs('body')}; font-weight: bold; color: #495057; border: none;"
        )

        self._ltf_threshold_combo = QComboBox()
        for threshold_steps in range(
            int(round(self._LTF_THRESHOLD_MIN * 100)),
            int(round(self._LTF_THRESHOLD_MAX * 100)) + 1,
        ):
            threshold = threshold_steps / 100.0
            self._ltf_threshold_combo.addItem(f"{threshold:.2f}", float(threshold))
        self._ltf_threshold_combo.setStyleSheet(self._combo_style())
        self.set_ltf_threshold(self._LTF_THRESHOLD_DEFAULT)
        self._ltf_threshold_combo.currentIndexChanged.connect(
            self._on_ltf_threshold_changed)
        self._ltf_threshold_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._ltf_threshold_row = self._build_control_row(
            self._ltf_threshold_title, self._ltf_threshold_combo
        )

        layout.addLayout(self._tx_power_row)
        layout.addLayout(self._rx_gain_row)
        layout.addLayout(self._ltf_threshold_row)

        self._payload_title = QLabel("MAC Payload")
        self._payload_title.setStyleSheet(
            f"{fs('body')}; font-weight: bold; color: #495057; border: none; margin-top: 2px;"
        )
        layout.addWidget(self._payload_title)

        self._mac_payload_text = QPlainTextEdit()
        self._mac_payload_text.setReadOnly(True)
        self._mac_payload_text.setMinimumHeight(110)
        self._mac_payload_text.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._mac_payload_text.setStyleSheet(
            f"{fs('caption')}; color: #212529; background: #f8f9fa; "
            "border: 1px solid #e9ecef; border-radius: 4px; padding: 6px;"
        )
        self._mac_payload_text.setPlainText("Waiting for decoded payload...")
        layout.addWidget(self._mac_payload_text, 1)

        self._per_frame_header = QLabel("Host packet comparison (ms)")
        self._per_frame_header.setToolTip(
            "AI enqueue to completion of the LS, BONG, and SGD comparison, "
            "including FEC and bookkeeping. RF TX-to-FEC is not measured: "
            "the transmitter records no per-packet RF TX timestamp."
        )
        self._per_frame_header.setStyleSheet(
            f"{fs('body')}; font-weight: bold; color: #495057; "
            "border: none; margin-top: 4px;"
        )
        layout.addWidget(self._per_frame_header)

        per_frame_grid = QGridLayout()
        per_frame_grid.setHorizontalSpacing(4)
        per_frame_grid.setVerticalSpacing(2)
        self._per_frame_grid = per_frame_grid
        self._kpi_labels = {}
        self._kpi_name_labels = {}
        self._kpi_cells = []
        self._kpi_cell_layouts = []
        for metric_key, display_text, row, col in (
            ("packet_last_latency", "Last Queue→done", 0, 0),
            ("packet_avg_latency", "Avg Queue→done", 0, 1),
            ("packet_p95_latency", "P95 Queue→done", 1, 0),
            ("packet_avg_service", "Avg Worker→done", 1, 1),
            ("host_ls_avg", "LS-MMSE Avg Host→FEC", 2, 0),
            ("host_ls_p95", "LS-MMSE P95 Host→FEC", 2, 1),
            ("host_bong_avg", "CNN-BONG Avg Host→FEC", 3, 0),
            ("host_bong_p95", "CNN-BONG P95 Host→FEC", 3, 1),
            ("host_sgd_avg", "CNN-SGD Avg Host→FEC", 4, 0),
            ("host_sgd_p95", "CNN-SGD P95 Host→FEC", 4, 1),
        ):
            self._add_timing_cell(
                per_frame_grid, metric_key, display_text, row, col
            )
        layout.addLayout(per_frame_grid)
        for key, label in self._kpi_labels.items():
            if key.startswith("host_"):
                tooltip = (
                    "Milliseconds from the same raw-packet host ingest start to "
                    "this method's actual FEC completion (or header rejection). "
                    "Includes shared ingest, branch queue wait and decoding; "
                    "excludes RF acquisition and comparison bookkeeping. "
                    "The Queue→done figures above start later, at AI enqueue."
                )
                label.setToolTip(tooltip)
                self._kpi_name_labels[key].setToolTip(tooltip)

        self._optimizer_header = QLabel(
            "Receiver timing per symbol (µs)"
        )
        self._optimizer_header.setStyleSheet(
            f"{fs('body')}; font-weight: bold; color: #6f2c91; "
            "border: none; margin-top: 1px;"
        )
        layout.addWidget(self._optimizer_header)
        self._ltf_bong_summary = QLabel()
        self._ltf_bong_summary.setStyleSheet(
            f"{fs('caption')}; color: #a02672; border: none;"
        )
        self._ltf_bong_summary.setVisible(False)
        layout.addWidget(self._ltf_bong_summary)
        optimizer_grid = QGridLayout()
        optimizer_grid.setHorizontalSpacing(4)
        optimizer_grid.setVerticalSpacing(2)
        self._optimizer_grid = optimizer_grid
        for metric_key, display_text, row, col in (
            ("ls_estimation", "LS-MMSE Avg Est", 0, 0),
            ("ls_inference", "LS-MMSE Avg Eq", 0, 1),
            ("bong_learning", "CNN-BONG Avg Learn", 1, 0),
            ("bong_inference", "CNN-BONG Avg Infer", 1, 1),
            ("cnn_learning", "CNN-SGD Avg Learn", 2, 0),
            ("cnn_inference", "CNN-SGD Avg Infer", 2, 1),
        ):
            self._add_timing_cell(
                optimizer_grid, metric_key, display_text, row, col,
            )
        layout.addLayout(optimizer_grid)
        ls_estimate_tooltip=("Measured closed-form channel estimate from the two LTF repetitions, "
            "computed once per packet and divided by its DATA-symbol count; average in microseconds. "
            "LS has no iterative online learning.")
        ls_equalize_tooltip=("Measured Y/H, pilot CPE correction, LTF normalization and hard slicing, "
            "divided by the packet's DATA-symbol count; average in microseconds. Includes packet setup, "
            "excludes SNR estimation, L-SIG decoding, FEC, queueing and IPC.")
        for key,tip in (("ls_estimation",ls_estimate_tooltip),("ls_inference",ls_equalize_tooltip)):
            self._kpi_name_labels[key].setToolTip(tip)
            self._kpi_labels[key].setToolTip(tip)
        self.refresh_ui_scale()

    def _build_control_row(self, label: QLabel, combo: QComboBox) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        label.setMinimumWidth(136)
        row.addWidget(label, 0)
        row.addWidget(combo, 1)
        return row

    def _add_timing_cell(
        self,
        grid: QGridLayout,
        metric_key: str,
        display_text: str,
        row: int,
        col: int,
    ) -> None:
        cell = QFrame()
        cell.setStyleSheet(
            "QFrame { background: #f8f9fa; border: 1px solid #e9ecef; "
            "border-radius: 4px; padding: 2px; }"
        )
        cell.setMinimumHeight(26)
        self._kpi_cells.append(cell)
        cell_layout = QHBoxLayout(cell)
        cell_layout.setContentsMargins(5, 1, 5, 1)
        cell_layout.setSpacing(4)
        self._kpi_cell_layouts.append(cell_layout)

        name = QLabel(display_text)
        name.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        name.setWordWrap(False)
        name.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._kpi_name_labels[metric_key] = name
        cell_layout.addWidget(name, 1)

        value = QLabel("--")
        value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        # Reserve enough room for the leading zero and decimal point.  At
        # Windows display scaling, the old 38 px minimum clipped ``0.250`` to
        # ``250``, making sub-millisecond timings look like milliseconds.
        value.setMinimumWidth(54)
        value.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        value.setStyleSheet(self._inactive_value_style())
        self._kpi_labels[metric_key] = value
        cell_layout.addWidget(value, 0)
        grid.addWidget(cell, row, col)

    def reset(self) -> None:
        """Reset the decoded payload display."""
        self.set_mac_payload_text("Waiting for decoded payload...")
        for label in self._kpi_labels.values():
            label.setText("--")
            label.setStyleSheet(self._inactive_value_style())
        self._optimizer_header.setToolTip("")

    @property
    def tx_power_db(self) -> float:
        """Current TX power selection in dB."""
        return float(self._tx_power_combo.currentData())

    def set_tx_power_db(self, value: float) -> None:
        """Select the nearest available TX power entry."""
        idx = self._find_nearest_data_index(self._tx_power_combo, value)
        if idx >= 0:
            was_blocked = self._tx_power_combo.blockSignals(True)
            self._tx_power_combo.setCurrentIndex(idx)
            self._tx_power_combo.blockSignals(was_blocked)

    def set_tx_power_enabled(self, enabled: bool) -> None:
        """Enable/disable the pre-run TX power selector."""
        self._tx_power_combo.setEnabled(enabled)

    def _on_tx_power_changed(self, index: int) -> None:
        self.tx_power_changed.emit(self.tx_power_db)

    @property
    def rx_gain_db(self) -> float:
        """Current RX gain selection in dB."""
        return float(self._rx_gain_combo.currentData())

    def set_rx_gain_db(self, value: float) -> None:
        """Select the nearest available RX gain entry."""
        idx = self._find_nearest_data_index(self._rx_gain_combo, value)
        if idx >= 0:
            was_blocked = self._rx_gain_combo.blockSignals(True)
            self._rx_gain_combo.setCurrentIndex(idx)
            self._rx_gain_combo.blockSignals(was_blocked)

    def set_rx_gain_enabled(self, enabled: bool) -> None:
        """Enable/disable the RX gain selector."""
        self._rx_gain_combo.setEnabled(enabled)

    def _on_rx_gain_changed(self, index: int) -> None:
        self.rx_gain_changed.emit(self.rx_gain_db)

    @property
    def ltf_threshold(self) -> float:
        """Current LTF threshold selection."""
        return float(self._ltf_threshold_combo.currentData())

    def set_ltf_threshold(self, value: float) -> None:
        """Select the nearest available LTF threshold entry."""
        idx = self._find_nearest_data_index(self._ltf_threshold_combo, value)
        if idx >= 0:
            was_blocked = self._ltf_threshold_combo.blockSignals(True)
            self._ltf_threshold_combo.setCurrentIndex(idx)
            self._ltf_threshold_combo.blockSignals(was_blocked)

    def set_ltf_threshold_enabled(self, enabled: bool) -> None:
        """Enable/disable the LTF threshold selector."""
        self._ltf_threshold_combo.setEnabled(enabled)

    def _on_ltf_threshold_changed(self, index: int) -> None:
        self.ltf_threshold_changed.emit(self.ltf_threshold)

    def set_mac_payload_text(self, text: str) -> None:
        """Display the latest decoded MAC payload text."""
        payload = str(text or "").strip()
        if not payload:
            payload = "Waiting for decoded payload..."
        self._mac_payload_text.setPlainText(payload)

    @staticmethod
    def _find_nearest_data_index(combo: QComboBox, value: float) -> int:
        """Return the index whose numeric itemData is closest to value."""
        best_idx = -1
        best_err = float("inf")
        for idx in range(combo.count()):
            data = combo.itemData(idx)
            if data is None:
                continue
            err = abs(float(data) - float(value))
            if err < best_err:
                best_err = err
                best_idx = idx
        return best_idx

    @staticmethod
    def _format_timing_us(value_ms: float) -> str:
        """Format millisecond telemetry as compact microseconds for display."""
        value_us = float(value_ms) * 1000.0
        magnitude = abs(value_us)
        if magnitude >= 100.0:
            return f"{value_us:.0f}"
        if magnitude >= 10.0:
            return f"{value_us:.1f}"
        return f"{value_us:.2f}"

    def update_from_snapshot(self, snap: dict) -> None:
        """Update controls and decoded payload from a backend snapshot."""
        if not bool(snap.get("viterbi_enabled", True)):
            self.set_mac_payload_text("Viterbi disabled for this session.")
        else:
            packet_id = snap.get("latest_comparison_packet_id")
            classical_text = str(
                snap.get("latest_classical_decoded_payload_text", "") or ""
            )
            classical_success = snap.get("latest_classical_decode_success")
            classical_errors = snap.get("latest_classical_pre_viterbi_errors")
            classical_total = snap.get("latest_classical_pre_viterbi_total_bits")
            classical_metric = snap.get("latest_classical_viterbi_path_metric")
            classical_post_errors = snap.get(
                "latest_classical_post_viterbi_errors"
            )
            classical_post_total = snap.get(
                "latest_classical_post_viterbi_total_bits"
            )
            ai_text = str(
                snap.get("latest_ai_decoded_payload_text", "") or ""
            )
            ai_success = snap.get("latest_ai_decode_success")
            ai_errors = snap.get("latest_ai_pre_viterbi_errors")
            ai_total = snap.get("latest_ai_pre_viterbi_total_bits")
            ai_metric = snap.get("latest_ai_viterbi_path_metric")
            ai_post_errors = snap.get("latest_ai_post_viterbi_errors")
            ai_post_total = snap.get("latest_ai_post_viterbi_total_bits")
            cnn_success = snap.get("latest_original_cnn_decode_success")
            cnn_errors = snap.get("latest_original_cnn_pre_viterbi_errors")
            cnn_total = snap.get("latest_original_cnn_pre_viterbi_total_bits")
            cnn_metric = snap.get("latest_original_cnn_viterbi_path_metric")
            cnn_post_errors = snap.get(
                "latest_original_cnn_post_viterbi_errors"
            )
            cnn_post_total = snap.get(
                "latest_original_cnn_post_viterbi_total_bits"
            )
            classical_status = (
                "PASS" if classical_success is True
                else "FAIL" if classical_success is False
                else "WAITING"
            )
            ai_status = (
                "PASS" if ai_success is True
                else "FAIL" if ai_success is False
                else "WAITING"
            )
            cnn_status = (
                "PASS" if cnn_success is True
                else "FAIL" if cnn_success is False
                else "WAITING"
            )
            packet_suffix = f" | packet {packet_id}" if packet_id is not None else ""
            classical_error_text = (
                f"Pre-Viterbi errors: {int(classical_errors)}/{int(classical_total)}"
                if classical_errors is not None and classical_total
                else "Pre-Viterbi errors: Waiting..."
            )
            ai_error_text = (
                f"Pre-Viterbi errors: {int(ai_errors)}/{int(ai_total)}"
                if ai_errors is not None and ai_total
                else "Pre-Viterbi errors: Waiting..."
            )
            classical_viterbi_text = (
                f"Viterbi path metric: {int(classical_metric)} | "
                f"Post-Viterbi PSDU errors: "
                f"{int(classical_post_errors)}/{int(classical_post_total)}"
                if classical_metric is not None
                and classical_post_errors is not None
                and classical_post_total
                else "Viterbi diagnostics: Waiting..."
            )
            ai_viterbi_text = (
                f"Viterbi path metric: {int(ai_metric)} | "
                f"Post-Viterbi PSDU errors: {int(ai_post_errors)}/{int(ai_post_total)}"
                if ai_metric is not None and ai_post_errors is not None and ai_post_total
                else "Viterbi diagnostics: Waiting..."
            )
            cnn_error_text = (
                f"Pre-Viterbi errors: {int(cnn_errors)}/{int(cnn_total)}"
                if cnn_errors is not None and cnn_total
                else "Pre-Viterbi errors: Waiting..."
            )
            cnn_viterbi_text = (
                f"Viterbi path metric: {int(cnn_metric)} | "
                f"Post-Viterbi PSDU errors: {int(cnn_post_errors)}/{int(cnn_post_total)}"
                if cnn_metric is not None
                and cnn_post_errors is not None
                and cnn_post_total
                else "Viterbi diagnostics: Waiting..."
            )
            combined = (
                f"LS — DECODED PAYLOAD AFTER SOFT FEC [{classical_status}{packet_suffix}]\n"
                f"{classical_text or ('<decode failed>' if classical_success is False else 'Waiting...')}\n"
                f"{classical_error_text}\n{classical_viterbi_text}\n\n"
                f"CNN-BONG — DECODED PAYLOAD AFTER SOFT FEC [{ai_status}{packet_suffix}]\n"
                f"{ai_text or ('<decode failed>' if ai_success is False else 'Waiting...')}\n"
                f"{ai_error_text}\n{ai_viterbi_text}\n\n"
                f"CNN-SGD — DECODED PAYLOAD AFTER SOFT FEC [{cnn_status}{packet_suffix}]\n"
                f"{cnn_error_text}\n{cnn_viterbi_text}"
            )
            self.set_mac_payload_text(combined)
        # Keep manual combo-box selections user-authoritative during normal
        # operation. Automated scans are launched from stored configurations,
        # so show their actual backend RF settings instead of stale widget
        # defaults.
        scan = snap.get("ber_snr_scan") or {}
        scan_status = scan.get("status", "")
        scan_type = scan.get("scan_type", "")
        automated_scan_running = (
            scan_status == "running"
            and scan_type in {"rf", "synthetic_noise"}
        )
        if automated_scan_running or snap.get('arm_frontend'):
            if snap.get("tx_gain_db") is not None:
                self.set_tx_power_db(float(snap["tx_gain_db"]))
            if snap.get("rx_gain_db") is not None:
                self.set_rx_gain_db(float(snap["rx_gain_db"]))
        if snap.get('arm_frontend'):
            self.set_tx_power_enabled(False);self.set_rx_gain_enabled(False)
            self._ltf_threshold_title.hide();self._ltf_threshold_combo.hide()
        timing_fields = {
            "packet_last_latency": "timing_packet_last_latency_ms",
            "packet_avg_latency": "timing_packet_avg_latency_ms",
            "packet_p95_latency": "timing_packet_p95_latency_ms",
            "packet_avg_service": "timing_packet_avg_service_ms",
            "host_ls_avg": "timing_host_ls_avg_ms",
            "host_ls_p95": "timing_host_ls_p95_ms",
            "host_bong_avg": "timing_host_bong_avg_ms",
            "host_bong_p95": "timing_host_bong_p95_ms",
            "host_sgd_avg": "timing_host_sgd_avg_ms",
            "host_sgd_p95": "timing_host_sgd_p95_ms",
            "ls_estimation": "ls_avg_estimation_per_symbol_ms",
            "ls_inference": "ls_avg_inference_per_symbol_ms",
            "bong_learning": "pilot_bong_avg_learning_per_symbol_ms",
            "bong_inference": "pilot_bong_avg_inference_per_symbol_ms",
            "cnn_learning": "cnn_comparison_avg_learning_per_symbol_ms",
            "cnn_inference": "cnn_comparison_avg_inference_per_symbol_ms",
        }
        comparison_label = str(
            snap.get("cnn_comparison_label") or "CNN-SGD"
        )

        self._ltf_bong_summary.setVisible(False)
        parallel_pilots = bool(snap.get("parallel_pilot_enabled"))
        self._optimizer_header.setText(
            "LS-MMSE / BONG / SGD per symbol (µs)"
            if parallel_pilots else "Receiver timing per symbol (µs)"
        )
        if parallel_pilots:
            copied = snap.get("parallel_pilot_avg_input_copy_ms")
            joined = snap.get("parallel_pilot_avg_join_ms")
            self._optimizer_header.setToolTip(
                "Separate ordered BONG and SGD CPU processes; one shared "
                "post-FFT input per packet. Packets: %d; average input "
                "copy: %s ms; average join: %s ms."
                % (int(snap.get("parallel_pilot_packet_count") or 0),
                   "--" if copied is None else f"{float(copied):.2f}",
                   "--" if joined is None else f"{float(joined):.2f}")
            )
        else:
            self._optimizer_header.setToolTip("")
        short_label = (
            "1-step SGD"
            if comparison_label in {"Pilot CNN (SGD)", "CNN-SGD"}
            else "Frozen CNN"
        )
        self._kpi_name_labels["cnn_learning"].setText(
            f"{short_label} Avg Learn"
        )
        self._kpi_name_labels["cnn_inference"].setText(
            f"{short_label} Avg Infer"
        )
        self._kpi_name_labels["cnn_inference"].setToolTip("")
        for metric_key, snapshot_key in timing_fields.items():
            value = snap.get(snapshot_key)
            label = self._kpi_labels[metric_key]
            if value is None:
                label.setText("--")
                label.setStyleSheet(self._inactive_value_style())
                continue
            label.setText(
                f"{float(value):.2f}"
                if metric_key.startswith(("packet_", "host_"))
                else self._format_timing_us(float(value))
            )
            label.setStyleSheet(self._active_value_style())

        packet_airtime = snap.get("timing_packet_last_airtime_us")
        if packet_airtime is not None:
            self._per_frame_header.setToolTip(
                "Host queue→comparison completion includes queue wait, all "
                "three FEC branches, and bookkeeping. RF TX-to-FEC is not "
                "measured; the transmitter has no per-packet RF timestamp. "
                f"Latest packet airtime: {float(packet_airtime):.0f} µs."
            )
        else:
            self._per_frame_header.setToolTip(
                "Host queue→comparison completion includes queue wait, all "
                "three FEC branches, and bookkeeping. RF TX-to-FEC is not "
                "measured; the transmitter has no per-packet RF timestamp."
            )

        stage_timing = snap.get("timing_training_stages") or {}
        stage_labels = {
            "preprocessing": "Preprocessing",
            "before_validation": "Pre-update telemetry",
            "bong_update": "BONG update total",
            "jacobian": "  Jacobian",
            "posterior_update": "  Posterior update",
            "after_validation": "After validation",
            "model_copy": "Model copy",
            "publication": "Publication",
        }
        stage_sections = []
        for values_key, heading in (
            ("last_ms", "Last training stage split"),
            ("ema_ms", "EMA training stage split"),
        ):
            values = stage_timing.get(values_key) or {}
            lines = [heading]
            for stage, label_text in stage_labels.items():
                if stage in values:
                    lines.append(
                        f"{label_text}: {float(values[stage]) * 1000.0:.1f} µs"
                    )
            if len(lines) > 1:
                stage_sections.append("\n".join(lines))
        self._optimizer_header.setToolTip("\n\n".join(stage_sections))

    def resizeEvent(self, event) -> None:
        """Keep the dense KPI area within the height assigned by the splitter."""
        super().resizeEvent(event)
        compact = self.height() < max(540, int(round(600 * ui_scale())))
        if compact != self._compact_layout:
            self._compact_layout = compact
            self._apply_responsive_layout()

    def refresh_ui_scale(self) -> None:
        # Before the widget is shown, retain the roomy layout.  Once Qt has
        # assigned its real splitter geometry, resizeEvent selects compact mode
        # when needed.
        if self.isVisible():
            self._compact_layout = (
                self.height() < max(540, int(round(600 * ui_scale())))
            )
        self._apply_responsive_layout()

    def _apply_responsive_layout(self) -> None:
        compact = self._compact_layout
        scale = ui_scale()
        side_margin = 7 if compact else 10
        vertical_margin = 2 if compact else 4
        self._layout.setContentsMargins(
            side_margin, vertical_margin, side_margin, vertical_margin
        )
        self._layout.setSpacing(
            max(1, int(round((1 if compact else 3) * scale)))
        )
        body_pt = max(7, role_pt("body") - (1 if compact else 0))
        # Payload diagnostics are deliberately denser than the surrounding
        # controls so LS, BONG and comparison Viterbi results remain
        # visible together in the fixed-height right panel.
        payload_pt = max(5, role_pt("caption") - (2 if compact else 1))
        caption_pt = 6 if compact else max(6, min(7, role_pt("caption")))
        body_style = f"font-size: {body_pt}pt"
        self._tx_power_title.setStyleSheet(
            f"{body_style}; font-weight: bold; color: #495057; border: none;"
        )
        self._rx_gain_title.setStyleSheet(
            f"{body_style}; font-weight: bold; color: #495057; border: none;"
        )
        self._ltf_threshold_title.setStyleSheet(
            f"{body_style}; font-weight: bold; color: #495057; border: none;"
        )
        self._payload_title.setStyleSheet(
            f"{body_style}; font-weight: bold; color: #495057; border: none; "
            f"margin-top: {0 if compact else 2}px;"
        )
        self._per_frame_header.setStyleSheet(
            f"{body_style}; font-weight: bold; color: #495057; "
            f"border: none; margin-top: {0 if compact else 1}px;"
        )
        self._optimizer_header.setStyleSheet(
            f"{body_style}; font-weight: bold; color: #6f2c91; "
            f"border: none; margin-top: {0 if compact else 1}px;"
        )
        header_height = max(12, int(round((13 if compact else 16) * scale)))
        self._per_frame_header.setMaximumHeight(header_height)
        self._optimizer_header.setMaximumHeight(header_height)
        compact_combo_height = max(
            18, int(round((19 if compact else 22) * scale))
        )
        for combo in (self._tx_power_combo, self._rx_gain_combo, self._ltf_threshold_combo):
            combo.setStyleSheet(self._combo_style())
            combo.setMinimumHeight(compact_combo_height)
            combo.setMaximumHeight(compact_combo_height)
        label_width = max(
            104 if compact else 120,
            int(round((116 if compact else 136) * scale)),
        )
        self._tx_power_title.setMinimumWidth(label_width)
        self._rx_gain_title.setMinimumWidth(label_width)
        self._ltf_threshold_title.setMinimumWidth(label_width)
        self._mac_payload_text.setStyleSheet(
            f"font-size: {payload_pt}pt; color: #212529; background: #f8f9fa; "
            "border: 1px solid #e9ecef; border-radius: 4px; padding: 4px;"
        )
        payload_line_height = max(
            12, self._mac_payload_text.fontMetrics().lineSpacing()
        )
        if compact:
            payload_minimum_height = max(82, int(round(96 * scale)))
        else:
            payload_minimum_height = (
                max(90, int(round(110 * scale)))
                + self._PAYLOAD_EXTRA_VISIBLE_LINES * payload_line_height
            )
        self._mac_payload_text.setMinimumHeight(payload_minimum_height)
        grid_spacing = max(1, int(round((1 if compact else 2) * scale)))
        self._per_frame_grid.setVerticalSpacing(grid_spacing)
        self._optimizer_grid.setVerticalSpacing(grid_spacing)
        for metric_key, name in self._kpi_name_labels.items():
            name.setStyleSheet(
                f"font-size: {caption_pt}pt; "
                "color: #495057; border: none; line-height: 1.0em;"
            )
            name.setMaximumHeight(
                max(12, int(round((13 if compact else 15) * scale)))
            )
            value = self._kpi_labels[metric_key]
            value_height = max(
                12, int(round((13 if compact else 15) * scale))
            )
            value.setMinimumHeight(value_height)
            value.setMaximumHeight(value_height)
            value.setStyleSheet(
                self._active_value_style()
                if value.text() != "--"
                else self._inactive_value_style()
            )
            value.setMinimumWidth(
                max(54, value.fontMetrics().horizontalAdvance("888888") + 4)
            )
        for cell, cell_layout in zip(self._kpi_cells, self._kpi_cell_layouts):
            cell.setMinimumHeight(
                max(20 if compact else 22,
                    int(round((21 if compact else 25) * scale)))
            )
            cell.setMaximumHeight(
                max(22 if compact else 26,
                    int(round((23 if compact else 27) * scale)))
            )
            cell_layout.setContentsMargins(
                3 if compact else 5,
                0 if compact else 1,
                3 if compact else 5,
                0 if compact else 1,
            )
            cell_layout.setSpacing(3 if compact else 4)
        self.updateGeometry()
