"""
Bottom control strip — maps to the reference GUI's bottom panel.

Three sections:
  1. Input Source selection (Real-time default, Recorded enabled)
  2. Recorded Source run folder picker (enabled when Recorded selected)
  3. TX Power Control (LIVE — pre-run only, demo-safe range)

All controls are pre-run only — disabled while a session is active.
No synthetic mode.
"""

from pathlib import Path
from typing import List, Optional, Tuple

from ai.common.model_store import ModelEntry, discover_models

from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QPainter, QPen
from PyQt5.QtWidgets import QCheckBox, QComboBox, QDialog, QFileDialog, QFrame, QHBoxLayout, QLabel, QPushButton, QRadioButton, QSizePolicy, QVBoxLayout, QWidget

from gui.scale import fs, pt as role_pt, ui_scale

# Demo-safe TX gain limits for cable-loopback setup.
# Upper bound is the known-good demo default; lower bound allows
# exploring weak-SNR / classical-failure regimes.
_TX_GAIN_MIN_DB = -65
_TX_GAIN_MAX_DB = -5
_TX_GAIN_DEFAULT_DB = -30

# TX rate is selected before a session and displayed from live telemetry.
_TX_PPS_DEFAULT = 8
_TX_PACKET_LOOP_LENGTH_DEFAULT = 1
_TX_PACKET_REPEAT_COUNT = 6

# Validated modulation options — label, internal value.
_MODULATION_OPTIONS = [
    ("BPSK", "BPSK", "bpsk_1_2"),
    ("QPSK", "QPSK", "qpsk_1_2"),
    ("16QAM", "16-QAM", "qam16_1_2"),
    ("64QAM", "64-QAM 2/3", "qam64_2_3"),
]

_WIFI_CHANNEL_OPTIONS = [
    {"band": "2.4 GHz", "channel": channel, "freq_mhz": 2412 + 5 * (channel - 1)}
    for channel in range(1, 14)
] + [
    {"band": "2.4 GHz", "channel": 14, "freq_mhz": 2484}
] + [
    {"band": "5 GHz", "channel": channel, "freq_mhz": 5000 + 5 * channel}
    for channel in (
        36, 40, 44, 48,
        52, 56, 60, 64,
        100, 104, 108, 112, 116, 120, 124, 128, 132, 136, 140, 144,
        149, 153, 157, 161, 165, 169, 173,
    )
]


def _combo_style(compact: bool = False) -> str:
    font_pt = max(7, role_pt("body") - (1 if compact else 0))
    vertical_padding = 2 if compact else 6
    item_height = 18 if compact else 24
    return (
        "QComboBox { border: 1px solid #dde1e6; border-radius: 4px; "
        f"padding: {vertical_padding}px 7px; font-size: {font_pt}pt; "
        "background: white; color: #212529; }"
        "QComboBox:disabled { background: #f0f2f5; color: #6c757d; }"
        "QComboBox::drop-down { border: none; }"
        "QComboBox QAbstractItemView { "
        "  background: white; color: #212529; "
        "  selection-background-color: #3498db; selection-color: white; "
        "  border: 1px solid #dde1e6; outline: none; "
        "}"
        "QComboBox QAbstractItemView::item { "
        f"  padding: 2px 7px; min-height: {item_height}px; "
        "}"
        "QComboBox QAbstractItemView::item:hover { "
        "  background: #e8f4fd; color: #212529; "
        "}"
        "QComboBox QAbstractItemView::item:selected { "
        "  background: #3498db; color: white; "
        "}"
    )

_CARD_STYLE = (
    "background: white; border: 1px solid #dde1e6; border-radius: 8px;"
)


def _load_model_options() -> List[ModelEntry]:
    """Load model entries from the ai/models/ folder store.

    Returns a list of ``ModelEntry`` objects.  Entries whose live
    checkpoint is missing are returned with ``.available == False`` so
    the GUI can grey them out rather than hiding them — the user should
    see that a model exists but cannot be used.
    """
    repo_root = Path(__file__).resolve().parents[2]
    models_root = repo_root / "ai" / "models"
    try:
        return discover_models(models_root)
    except Exception:
        return []








class ResidualArchitectureDialog(QDialog):
    """Architecture of the current pilot-driven neural equalizer."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Neural equalizer and symbol-level BONG")
        self.resize(760, 340)
        layout = QVBoxLayout(self)
        description = QLabel(
            "<h3>Analytical LTF equalizer + direct-IQ residual CNN</h3>"
            "Two LTF symbols set the analytical equalizer and residual-feature reference. "
            "Each OFDM symbol supplies 64 synchronized complex IQ samples. "
            "Complex Conv1D, kernel 3; two frozen-threshold channels for PSK, "
            "four adaptive-threshold channels for QAM; "
            "depthwise circular kernel 3; FFT and LTF anchoring."
            "<h3>Matched CNN-SGD and CNN-BONG</h3>"
            "16-QAM: 16 complex residual coefficients + 4 real thresholds (36 real). "
            "BPSK/QPSK: two frozen CNN channels; 6 complex coefficients (12 real). "
            "64-QAM: 8 complex coefficients + 4 thresholds (20 real). "
            "Both use four polynomial features, identical initial states and four known pilots. "
            "CNN-SGD takes one gradient step; CNN-BONG takes one Gaussian update per DATA symbol. "
            "QAM thresholds start adapting after 16 updates. Both share clipping, gain calibration "
            "and native soft Viterbi; no posterior variance enters the common demapper. "
            "State persists across packets and resets at sweep-point generation boundaries."
        )
        description.setWordWrap(True)
        layout.addWidget(description)


class ControlStrip(QWidget):
    """Bottom control strip with source select, file picker, power control."""

    viterbi_toggled = pyqtSignal(bool)
    frequency_changed = pyqtSignal(float)
    modulation_changed = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._recorded_path: Optional[Path] = None
        self._viterbi_enabled: bool = True
        self._viterbi_runtime_enabled: bool = True
        self._viterbi_change_pending: bool = False
        self._architecture_dialog: Optional[ResidualArchitectureDialog] = None
        self._card_layouts = []
        self._section_headers = []
        self._card_titles = []
        self._helper_labels = []
        # Cap the bottom strip height so leftover space flows to the BER chart.
        self.setMaximumHeight(138)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        self._layout = layout

        layout.addWidget(self._build_source_card(), stretch=1)
        layout.addWidget(self._build_recorded_card(), stretch=1)
        layout.addWidget(self._build_model_card(), stretch=1)
        layout.addWidget(self._build_modulation_card(), stretch=1)
        layout.addWidget(self._build_packet_card(), stretch=1)
        layout.addWidget(self._build_frequency_card(), stretch=1)
        layout.addWidget(self._build_power_card(), stretch=1)

        # Toggle recorded card when source radio changes
        self._radio_recorded.toggled.connect(self._on_source_changed)
        self._model_combo.currentIndexChanged.connect(
            self._on_model_selection_changed
        )
        self._mod_combo.currentIndexChanged.connect(
            self._on_modulation_selection_changed
        )
        self._refresh_deployed_modulations()
        self._on_modulation_selection_changed()
        self.refresh_ui_scale()

    def _build_source_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("sourceCard")
        card.setStyleSheet(f"#sourceCard {{ {_CARD_STYLE} }}")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(12, 8, 12, 8)
        self._card_layouts.append(layout)

        header = QLabel("DEMO MODE")
        self._section_headers.append(header)
        header.setStyleSheet(
            f"{fs('label')}; font-weight: bold; color: #6c757d; "
            "text-transform: uppercase; border: none;"
        )
        layout.addWidget(header)

        title = QLabel("Input Source Selection")
        self._card_titles.append(title)
        title.setStyleSheet(
            f"{fs('title')}; font-weight: bold; color: #212529; border: none;"
        )
        layout.addWidget(title)

        self._radio_realtime = QRadioButton("Real-time")
        self._radio_realtime.setChecked(True)
        self._radio_realtime.setStyleSheet("border: none;")
        layout.addWidget(self._radio_realtime)

        self._radio_recorded = QRadioButton("Recorded Data")
        self._radio_recorded.setStyleSheet("border: none;")
        layout.addWidget(self._radio_recorded)

        layout.addStretch()
        return card

    def _build_recorded_card(self) -> QFrame:
        self._recorded_card = QFrame()
        self._recorded_card.setObjectName("recordedCard")
        self._recorded_card.setStyleSheet(f"#recordedCard {{ {_CARD_STYLE} }}")

        layout = QVBoxLayout(self._recorded_card)
        layout.setContentsMargins(12, 8, 12, 8)
        self._card_layouts.append(layout)

        header = QLabel("RECORDED DATA")
        self._section_headers.append(header)
        header.setStyleSheet(
            f"{fs('label')}; font-weight: bold; color: #6c757d; "
            "text-transform: uppercase; border: none;"
        )
        layout.addWidget(header)

        title = QLabel("Source Run Folder")
        self._card_titles.append(title)
        title.setStyleSheet(
            f"{fs('title')}; font-weight: bold; color: #212529; border: none;"
        )
        layout.addWidget(title)

        # Path display + browse button
        picker_row = QHBoxLayout()
        self._path_label = QLabel("No Folder Selected")
        self._path_label.setStyleSheet(
            f"color: #6c757d; {fs('body')}; border: 1px dashed #dee2e6; "
            "border-radius: 4px; padding: 4px 8px; background: #f8f9fa;"
        )
        self._path_label.setMinimumHeight(28)
        picker_row.addWidget(self._path_label, stretch=1)

        self._browse_btn = QPushButton("Browse...")
        self._browse_btn.setStyleSheet(
            "QPushButton { background: #3498db; color: white; border: none; "
            f"border-radius: 4px; padding: 6px 12px; {fs('body')}; font-weight: bold; }}"
            "QPushButton:hover { background: #2980b9; }"
            "QPushButton:disabled { background: #adb5bd; }"
        )
        self._browse_btn.clicked.connect(self._on_browse)
        picker_row.addWidget(self._browse_btn)
        layout.addLayout(picker_row)

        layout.addStretch()

        # Starts disabled — enabled when Recorded radio is selected
        self._recorded_card.setEnabled(False)

        return self._recorded_card

    def _build_modulation_card(self) -> QFrame:
        self._mod_card = QFrame()
        self._mod_card.setObjectName("modCard")
        self._mod_card.setStyleSheet(f"#modCard {{ {_CARD_STYLE} }}")
        layout = QVBoxLayout(self._mod_card)
        layout.setContentsMargins(12, 8, 12, 8)
        self._card_layouts.append(layout)

        title = QLabel("Modulation")
        self._card_titles.append(title)
        title.setStyleSheet(
            f"{fs('title')}; font-weight: bold; color: #212529; border: none;"
        )
        layout.addWidget(title)

        self._mod_combo = QComboBox()
        for _name, label, value in _MODULATION_OPTIONS:
            self._mod_combo.addItem(label, value)
        self._mod_combo.setCurrentIndex(0)  # BPSK 1/2 default
        self._mod_combo.setStyleSheet(_combo_style())
        layout.addWidget(self._mod_combo)

        self._mod_note = QLabel("")
        self._helper_labels.append(self._mod_note)
        self._mod_note.setStyleSheet(
            f"color: #6c757d; {fs('body')}; border: none;"
        )
        self._mod_note.hide()
        layout.addWidget(self._mod_note)

        layout.addStretch()
        return self._mod_card

    def _build_model_card(self) -> QFrame:
        self._model_card = QFrame()
        self._model_card.setObjectName("modelCard")
        self._model_card.setStyleSheet(f"#modelCard {{ {_CARD_STYLE} }}")
        layout = QVBoxLayout(self._model_card)
        layout.setContentsMargins(12, 8, 12, 8)
        self._card_layouts.append(layout)

        header = QLabel("AI MODEL")
        self._section_headers.append(header)
        header.setStyleSheet(
            f"{fs('label')}; font-weight: bold; color: #6c757d; "
            "text-transform: uppercase; border: none;"
        )
        layout.addWidget(header)

        self._model_title = QPushButton("Neural equalizer + BONG")
        self._card_titles.append(self._model_title)
        self._model_title.setStyleSheet(
            f"{fs('title')}; font-weight: bold; color: #212529; border: none; "
            "text-align: left; padding: 0;"
        )
        self._model_title.setCursor(Qt.PointingHandCursor)
        self._model_title.setToolTip(
            "Click for the current receiver architecture"
        )
        self._model_title.clicked.connect(self._show_residual_architecture)
        layout.addWidget(self._model_title)

        self._model_combo = QComboBox()
        self._model_entries = {
            entry.key: entry for entry in _load_model_options()
        }
        # The deployed GUI receiver has one authoritative equalizer pipeline.
        # Legacy full-CNN checkpoints remain internal comparison controls and
        # must not be presented as alternative active architectures.
        self._model_combo.addItem(
            "Symbol-level BONG (8 real coefficients)", "bong_baseline"
        )
        self._configured_model_labels = {
            self._model_combo.itemData(index): self._model_combo.itemText(index)
            for index in range(self._model_combo.count())
        }
        self._model_combo.setCurrentIndex(0)
        self._model_combo.setStyleSheet(_combo_style())
        self._model_combo.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self._model_combo.setMinimumContentsLength(12)
        self._model_combo.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self._model_combo.setMinimumWidth(150)
        self._model_combo.setToolTip(
            "Pilot-driven neural correction for BPSK, QPSK and 16QAM. "
            "CNN-SGD and CNN-BONG adapt 12 (PSK), 36 (16-QAM) or 20 (64-QAM) real parameters. Click for architecture."
        )
        layout.addWidget(self._model_combo)

        self._cnn_pilot_sgd_checkbox = QCheckBox(
            "Compare matched CNN-BONG vs CNN-SGD", self._model_card
        )
        self._cnn_pilot_sgd_checkbox.setChecked(True)
        self._cnn_pilot_sgd_checkbox.setStyleSheet(
            f"{fs('caption')}; color: #6f2c91; border: none;"
        )
        self._cnn_pilot_sgd_checkbox.setToolTip(
            "Compare symbol-level BONG against one-step pilot SGD on the same packet."
        )
        # Retain the configured comparison flag for existing session callers,
        # but remove this control from the visible GUI.
        self._cnn_pilot_sgd_checkbox.hide()

        layout.addStretch()
        return self._model_card

    def _show_residual_architecture(self) -> None:
        """Open a non-modal architecture window so live telemetry continues."""
        if self._architecture_dialog is None:
            self._architecture_dialog = ResidualArchitectureDialog(self)
        self._architecture_dialog.show()
        self._architecture_dialog.raise_()
        self._architecture_dialog.activateWindow()

    def _build_packet_card(self) -> QFrame:
        self._packet_card = QFrame()
        self._packet_card.setObjectName("packetCard")
        self._packet_card.setStyleSheet(f"#packetCard {{ {_CARD_STYLE} }}")
        layout = QVBoxLayout(self._packet_card)
        layout.setContentsMargins(12, 8, 12, 8)
        self._card_layouts.append(layout)

        title = QLabel("TX Packet")
        self._card_titles.append(title)
        title.setStyleSheet(
            f"{fs('title')}; font-weight: bold; color: #212529; border: none;"
        )
        layout.addWidget(title)

        self._packet_combo = QComboBox()
        self._packet_combo.addItem("Packet 0", 0)
        self._packet_combo.addItem("Packet 1", 1)
        self._packet_combo.addItem("Packet 2", 2)
        self._packet_combo.setCurrentIndex(0)
        self._packet_combo.setStyleSheet(_combo_style())
        self._packet_combo.setToolTip(
            "Choose one packet template; it repeats at the TX rate shown below."
        )
        layout.addWidget(self._packet_combo)

        self._packet_size_label = QLabel("PSDU: --")
        self._packet_size_label.setStyleSheet(
            f"color: #495057; {fs('body')}; border: none;"
        )
        self._packet_size_label.setToolTip(
            "Packet size includes the 24-byte MAC header and 4-byte FCS."
        )
        layout.addWidget(self._packet_size_label)

        self._packet_rate_combo = QComboBox()
        for rate in range(1, 21):
            self._packet_rate_combo.addItem(f"TX: {rate} packets/s", float(rate))
        self._packet_rate_combo.setCurrentIndex(_TX_PPS_DEFAULT - 1)
        self._packet_rate_combo.setStyleSheet(_combo_style(compact=True))
        self._packet_rate_combo.setToolTip(
            "Choose the real TX packet rate before starting the SDR."
        )
        layout.addWidget(self._packet_rate_combo)
        layout.addStretch()
        return self._packet_card

    def _refresh_deployed_modulations(self, _index: int = -1) -> None:
        """Expose only checkpoint families approved for the selected model."""
        current_value = self._mod_combo.currentData()
        entry = self._model_entries.get(self.model_key)
        deployed = (
            set(entry.deployed_modulations)
            if entry is not None
            else {name for name, _label, _value in _MODULATION_OPTIONS}
        )

        self._mod_combo.blockSignals(True)
        self._mod_combo.clear()
        for name, label, value in _MODULATION_OPTIONS:
            if name in deployed:
                self._mod_combo.addItem(label, value)
        previous_index = self._mod_combo.findData(current_value)
        self._mod_combo.setCurrentIndex(previous_index if previous_index >= 0 else 0)
        self._mod_combo.blockSignals(False)

        deployed_labels = [
            label for name, label, _value in _MODULATION_OPTIONS
            if name in deployed
        ]
        self._mod_combo.setToolTip(
            "Deployed BONG families: " + ", ".join(deployed_labels)
        )

    def _on_model_selection_changed(self, index: int = -1) -> None:
        """Restore selector metadata when the user chooses the next model."""
        self._restore_configured_model_labels()
        self._model_title.setText("Unified CNN–BONG Architecture")
        self._refresh_deployed_modulations(index)

    def _on_modulation_selection_changed(self, _index: int = -1) -> None:
        """Publish an explicit modulation selection to the owning window."""
        modulation = self.modulation_value
        if hasattr(self,'_packet_rate_combo'):
            from contracts.receiver_policy import RATES
            rate=RATES.get(modulation,4.)
            self._packet_rate_combo.setCurrentIndex(self._packet_rate_combo.findData(rate))
        if modulation:
            self.modulation_changed.emit(str(modulation))

    def _restore_configured_model_labels(self) -> None:
        for index in range(self._model_combo.count()):
            key = self._model_combo.itemData(index)
            configured = self._configured_model_labels.get(key)
            if configured is not None and self._model_combo.itemText(index) != configured:
                self._model_combo.setItemText(index, configured)

    def _build_frequency_card(self) -> QFrame:
        self._freq_card = QFrame()
        self._freq_card.setObjectName("freqCard")
        self._freq_card.setStyleSheet(f"#freqCard {{ {_CARD_STYLE} }}")
        layout = QVBoxLayout(self._freq_card)
        layout.setContentsMargins(12, 8, 12, 8)
        self._card_layouts.append(layout)

        title = QLabel("Wi-Fi Channel")
        self._card_titles.append(title)
        title.setStyleSheet(
            f"{fs('title')}; font-weight: bold; color: #212529; border: none;"
        )
        layout.addWidget(title)

        self._freq_combo = QComboBox()
        for option in _WIFI_CHANNEL_OPTIONS:
            label = (
                f"{option['band']}  Ch {option['channel']}  "
                f"{option['freq_mhz']:.0f} MHz"
            )
            self._freq_combo.addItem(label, float(option["freq_mhz"]) * 1e6)
        default_idx = self._find_frequency_index(2412e6)
        self._freq_combo.setCurrentIndex(default_idx if default_idx >= 0 else 0)
        self._freq_combo.setStyleSheet(_combo_style())
        self._freq_combo.currentIndexChanged.connect(self._emit_frequency_changed)
        layout.addWidget(self._freq_combo)

        note = QLabel("20 MHz Wi-Fi center frequencies")
        self._helper_labels.append(note)
        note.setStyleSheet(f"color: #6c757d; {fs('body')}; border: none;")
        layout.addWidget(note)

        layout.addStretch()
        return self._freq_card

    def _build_power_card(self) -> QFrame:
        self._power_card = QFrame()
        self._power_card.setObjectName("powerCard")
        self._power_card.setStyleSheet(f"#powerCard {{ {_CARD_STYLE} }}")
        self._last_frame_count: Optional[int] = None
        self._last_frame_ts: Optional[float] = None
        self._avg_frame_start_count: Optional[int] = None
        self._avg_frame_start_ts: Optional[float] = None

        layout = QVBoxLayout(self._power_card)
        layout.setContentsMargins(12, 8, 12, 8)
        self._card_layouts.append(layout)

        fps_title = QLabel("AI comparisons / sec")
        self._card_titles.append(fps_title)
        fps_title.setStyleSheet(
            f"{fs('title')}; font-weight: bold; color: #212529; border: none;"
        )
        layout.addWidget(fps_title)

        self._rf_rate_label = QLabel('RF avg: -- /s')
        self._rf_rate_label.setToolTip('All received IQ packets per second, including SNR tuning. '
            'Separate from AI comparisons, which pause during tuning.')
        layout.addWidget(self._rf_rate_label)

        self._decode_fps_label = QLabel("--")
        self._decode_fps_label.setStyleSheet(
            f"color: #212529; {fs('value')}; font-weight: bold; border: none;"
        )
        layout.addWidget(self._decode_fps_label)

        self._decode_avg_label = QLabel("Avg: --")
        self._decode_avg_label.setToolTip('AI comparisons divided by elapsed display time. '
            'Includes tuning pauses; this is not RF reception rate.')
        self._decode_avg_label.setStyleSheet(
            f"color: #6c757d; {fs('body')}; font-weight: bold; border: none;"
        )
        layout.addWidget(self._decode_avg_label)

        self._viterbi_btn = QPushButton()
        self._viterbi_btn.clicked.connect(self._on_viterbi_clicked)
        self._viterbi_btn.setStyleSheet(
            "QPushButton { border: none; border-radius: 4px; "
            f"padding: 4px 8px; {fs('caption')}; font-weight: bold; }}"
        )
        self._refresh_viterbi_button()
        layout.addWidget(self._viterbi_btn)

        layout.addStretch()
        return self._power_card

    # ------------------------------------------------------------------
    # Source mode controls
    # ------------------------------------------------------------------

    def _on_source_changed(self) -> None:
        """Toggle recorded card and modulation selector when source changes."""
        is_recorded = self._radio_recorded.isChecked()
        self._recorded_card.setEnabled(is_recorded)
        self._mod_combo.setEnabled(not is_recorded)
        self._packet_combo.setEnabled(not is_recorded)
        self._packet_rate_combo.setEnabled(not is_recorded)
        if not is_recorded:
            self._mod_note.hide()
            self._refresh_deployed_modulations()
        else:
            self._mod_combo.setToolTip("Determined by recording")

    def _on_browse(self) -> None:
        """Open folder picker for recorded run source."""
        # Default to runs/ directory relative to repo root
        repo_root = Path(__file__).resolve().parents[2]
        runs_dir = repo_root / "runs"
        start = str(runs_dir) if runs_dir.is_dir() else ""
        path = QFileDialog.getExistingDirectory(
            self, "Select Recorded Run Folder", start,
        )
        if path:
            self._recorded_path = Path(path)
            self._path_label.setText(self._recorded_path.name)
            self._path_label.setToolTip(str(self._recorded_path))

    @property
    def is_recorded_mode(self) -> bool:
        """True if the user selected Recorded Data mode."""
        return self._radio_recorded.isChecked()

    @property
    def recorded_run_path(self) -> Optional[Path]:
        """Selected recorded run folder, or None."""
        return self._recorded_path

    def validate_recorded_source(self) -> Tuple[bool, str]:
        """Validate the selected recorded run folder. Returns (valid, error_msg)."""
        if self._recorded_path is None:
            return False, "No recorded run folder selected."
        p = self._recorded_path
        if not p.is_dir():
            return False, f"Selected path is not a directory:\n{p}"
        required = ["run_config.json", "truth_ledger.json", "tx_payload.json",
                     "packet_bundles.jsonl"]
        missing = [f for f in required if not (p / f).exists()]
        if missing:
            return False, (
                f"Missing required files in {p.name}:\n"
                + "\n".join(f"  - {f}" for f in missing)
            )
        return True, ""

    @property
    def recorded_has_ai_data(self) -> bool:
        """True if the selected recorded run folder contains AI raw data."""
        if self._recorded_path is None:
            return False
        return (self._recorded_path / "ai_raw_packets.jsonl").exists()

    # ------------------------------------------------------------------
    # Pre-run control locking
    # ------------------------------------------------------------------

    @property
    def tx_gain_db(self) -> float:
        """TX gain (dB) — fixed at the demo-safe default."""
        return float(_TX_GAIN_DEFAULT_DB)

    def set_power_control_enabled(self, enabled: bool) -> None:
        """Keep the decoded-FPS display visually active in all session states."""
        color = "#212529"
        self._decode_fps_label.setStyleSheet(
            f"color: {color}; {fs('value')}; font-weight: bold; border: none;"
        )
        self._decode_avg_label.setStyleSheet(
            f"color: #6c757d; {fs('body')}; font-weight: bold; border: none;"
        )
        self._viterbi_btn.setEnabled(False)
        self._refresh_viterbi_button()

    @property
    def tx_rate_pps(self) -> float:
        """Selected real TX packet rate for the next SDR session."""
        return float(self._packet_rate_combo.currentData())

    @property
    def packet_loop_length(self) -> int:
        """Current TX loop length configuration (fixed launch default)."""
        return int(_TX_PACKET_LOOP_LENGTH_DEFAULT)

    @property
    def tx_packet_selection(self) -> int:
        """Selected fixed packet template (0, 1, or 2)."""
        return int(self._packet_combo.currentData() or 0)

    @property
    def tx_packet_repeat_count(self) -> int:
        return int(_TX_PACKET_REPEAT_COUNT)

    def update_from_snapshot(self, snap: dict) -> None:
        """Update the decoded-frames-per-second box from frame-count deltas."""
        state = str(snap.get("state", "idle"))
        tx_rate = snap.get("tx_rate_pps")
        if tx_rate is not None and (snap.get("arm_frontend") or state not in {"idle", "stopped", "error"}):
            rate = float(tx_rate)
            index = self._packet_rate_combo.findData(rate)
            if index < 0:
                self._packet_rate_combo.addItem(
                    f"TX: {rate:g} packets/s", rate
                )
                index = self._packet_rate_combo.count() - 1
            self._packet_rate_combo.setCurrentIndex(index)
        sizes = snap.get("tx_psdu_sizes_bytes")
        if sizes:
            lengths = ", ".join(f"{int(size)} B" for size in sizes)
            self._packet_size_label.setText(f"PSDU: {lengths}")
            if len(sizes) == 1:
                self._packet_combo.setItemText(
                    0, f"Packet 0 ({int(sizes[0])} B)"
                )
        self._update_runtime_model_architecture(snap, state)
        runtime_viterbi = bool(snap.get("viterbi_enabled", self._viterbi_runtime_enabled))
        self._viterbi_runtime_enabled = runtime_viterbi
        if state in {"idle", "stopped", "error"}:
            self._viterbi_change_pending = False
            self._viterbi_enabled = runtime_viterbi
        elif runtime_viterbi == self._viterbi_enabled:
            self._viterbi_change_pending = False
        self._viterbi_btn.setEnabled(state in {"idle", "stopped", "error"})
        self._refresh_viterbi_button(state)
        now = snap.get("timestamp_s")
        count = (snap.get("suppression") or {}).get("total_processed")
        rates=snap.get('receiver_rates') or {}
        rf=rates.get('rf_average_pps');stamp=rates.get('rf_timestamp_s')
        try:
            valid_rf=(state not in {'idle','stopped','error'} and rf is not None and stamp is not None
                      and now is not None and 0<=float(now)-float(stamp)<=2.5
                      and 0<=float(rf)<1e6)
        except (TypeError,ValueError):valid_rf=False
        self._rf_rate_label.setText(f'RF avg: {float(rf):.1f} /s' if valid_rf else 'RF avg: -- /s')
        self._decode_avg_label.setToolTip('AI comparisons divided by elapsed display time; '
            'includes tuning pauses. '+('Comparison processing is paused for tuning.'
            if rates.get('ai_comparison_paused') else 'Comparison processing is active.'))
        if state in {"idle", "stopped", "error"} or now is None or count is None:
            self._last_frame_count = None
            self._last_frame_ts = None
            self._avg_frame_start_count = None
            self._avg_frame_start_ts = None
            self._decode_fps_label.setText("--")
            self._decode_avg_label.setText("Avg: --")
            return

        now_f = float(now)
        count_i = int(count)
        if self._avg_frame_start_count is None or self._avg_frame_start_ts is None:
            self._avg_frame_start_count = count_i
            self._avg_frame_start_ts = now_f

        avg_elapsed = max(now_f - self._avg_frame_start_ts, 0.0)
        avg_fps = (
            max(0, count_i - self._avg_frame_start_count) / max(avg_elapsed, 1e-9)
            if avg_elapsed > 0.0 else 0.0
        )
        self._decode_avg_label.setText(f"AI avg: {avg_fps:.1f}")

        if self._last_frame_count is None or self._last_frame_ts is None:
            self._last_frame_count = count_i
            self._last_frame_ts = now_f
            self._decode_fps_label.setText("0.0")
            return

        elapsed = now_f - self._last_frame_ts
        if elapsed >= 1.0:
            delta = max(0, count_i - self._last_frame_count)
            fps = delta / max(elapsed, 1e-9)
            self._decode_fps_label.setText(f"{fps:.1f}")
            self._last_frame_count = count_i
            self._last_frame_ts = now_f

    def _update_runtime_model_architecture(self, snap: dict, state: str) -> None:
        """Display the deployed matched CNN, never the older checkpoint metadata."""
        mode=str(snap.get("modulation") or self.modulation_value)
        from cnn_live.architecture import for_mode
        count=for_mode(mode)["adaptive_real_parameters"]
        self._model_title.setText("Matched CNN-SGD / CNN-BONG")
        index=self._model_combo.currentIndex()
        if index>=0:self._model_combo.setItemText(index,f"Direct-IQ CNN ({count} adaptive parameters)")
        self._model_combo.setToolTip(
            "Same complex Conv1D/modReLU features and analytical LTF for both CNN lanes. "
            "One gradient step or one Gaussian BONG update per DATA OFDM symbol. "
            "Four pilots only; identical soft Viterbi and gain-calibrated likelihood. "
            "Click the title for architecture details.")

    def _on_viterbi_clicked(self) -> None:
        # Comparisons always retain soft FEC; no bypass can be selected here.
        return

    def _refresh_viterbi_button(self, state: str = "idle") -> None:
        actual = bool(self._viterbi_runtime_enabled)
        desired = bool(self._viterbi_enabled)
        pending = bool(self._viterbi_change_pending)
        if pending and state not in {"idle", "stopped", "error"}:
            text = f"Viterbi: {'ON' if desired else 'OFF'}*"
            tooltip = (
                f"Live session is still using {'ON' if actual else 'OFF'}.\n"
                f"The new setting ({'ON' if desired else 'OFF'}) applies on the next Start."
            )
        else:
            text = f"Viterbi: {'ON' if desired else 'OFF'}"
            tooltip = (
                "Enable or disable the decode_mac / Viterbi path.\n"
                "Changing it during a live run applies on the next Start."
            )
        bg = "#198754" if desired else "#dc3545"
        hover = "#157347" if desired else "#bb2d3b"
        text='Soft Viterbi: ON'
        tooltip='Required for matched soft-decoder measurements; applies to all receiver branches.'
        self._viterbi_btn.setEnabled(False)
        self._viterbi_btn.setText(text)
        self._viterbi_btn.setToolTip(tooltip)
        self._viterbi_btn.setStyleSheet(
            "QPushButton { "
            f"background: {bg}; color: white; border: none; border-radius: 4px; "
            f"padding: 2px 6px; font-size: "
            f"{max(6, role_pt('caption') - 1)}pt; font-weight: bold; }}"
            "QPushButton:disabled { background: #adb5bd; color: white; }"
            f"QPushButton:hover {{ background: {hover}; }}"
        )

    def refresh_ui_scale(self) -> None:
        scale = ui_scale()
        label_pt = max(6, role_pt("label") - 1)
        title_pt = max(7, role_pt("title") - 1)
        body_pt = max(7, role_pt("body") - 1)
        caption_pt = max(6, role_pt("caption") - 1)
        self.setMaximumHeight(max(92, int(round(108 * scale))))
        self._layout.setSpacing(max(4, int(round(6 * scale))))
        for card_layout in self._card_layouts:
            card_layout.setContentsMargins(8, 4, 8, 4)
            card_layout.setSpacing(max(1, int(round(2 * scale))))
        for header in self._section_headers:
            header.setStyleSheet(
                f"font-size: {label_pt}pt; font-weight: bold; color: #6c757d; "
                "text-transform: uppercase; border: none;"
            )
        for title in self._card_titles:
            title.setStyleSheet(
                f"font-size: {title_pt}pt; font-weight: bold; "
                "color: #212529; border: none;"
            )
        for helper in self._helper_labels:
            helper.setStyleSheet(
                f"color: #6c757d; font-size: {body_pt}pt; border: none;"
            )
        radio_style = f"font-size: {body_pt}pt; border: none;"
        self._radio_realtime.setStyleSheet(radio_style)
        self._radio_recorded.setStyleSheet(radio_style)
        control_height = max(20, int(round(22 * scale)))
        for combo in (
            self._mod_combo,
            self._packet_combo,
            self._packet_rate_combo,
            self._model_combo,
            self._freq_combo,
        ):
            combo.setStyleSheet(_combo_style(compact=True))
            combo.setMinimumHeight(control_height)
            combo.setMaximumHeight(control_height)
        self._path_label.setMinimumHeight(control_height)
        self._path_label.setMaximumHeight(control_height)
        self._browse_btn.setStyleSheet(
            "QPushButton { background: #3498db; color: white; border: none; "
            f"border-radius: 4px; padding: 2px 8px; font-size: {body_pt}pt; "
            "font-weight: bold; }"
            "QPushButton:hover { background: #2980b9; }"
            "QPushButton:disabled { background: #adb5bd; }"
        )
        self._browse_btn.setMinimumHeight(control_height)
        self._browse_btn.setMaximumHeight(control_height)
        self._path_label.setStyleSheet(
            f"color: #6c757d; font-size: {body_pt}pt; "
            "border: 1px dashed #dee2e6; border-radius: 4px; "
            "padding: 2px 6px; background: #f8f9fa;"
        )
        self._cnn_pilot_sgd_checkbox.setStyleSheet(
            f"font-size: {caption_pt}pt; color: #6f2c91; border: none;"
        )
        self._model_combo.setMinimumWidth(max(120, int(round(140 * scale))))
        self._decode_fps_label.setStyleSheet(
            f"color: #212529; font-size: {title_pt}pt; "
            "font-weight: bold; border: none;"
        )
        self._decode_avg_label.setStyleSheet(
            f"color: #6c757d; font-size: {body_pt}pt; "
            "font-weight: bold; border: none;"
        )
        self._refresh_viterbi_button()
        self._viterbi_btn.setMaximumHeight(control_height)

    @property
    def modulation_value(self) -> str:
        """Internal modulation value string for the session config."""
        return self._mod_combo.currentData()

    def set_modulation_control_enabled(self, enabled: bool) -> None:
        """Enable/disable the modulation selector."""
        self._mod_combo.setEnabled(enabled and not self.is_recorded_mode)
        if self.is_recorded_mode:
            self._mod_combo.setToolTip("Determined by recording")
        else:
            self._mod_combo.setToolTip(
                "Changing modulation during a live session automatically "
                "restarts the SDR into a new run."
            )

    @property
    def carrier_freq_hz(self) -> float:
        """Selected Wi-Fi center frequency in Hz for the session config."""
        return float(self._freq_combo.currentData() or 2412e6)

    def set_frequency_control_enabled(self, enabled: bool) -> None:
        """Enable/disable the Wi-Fi channel selector."""
        self._freq_combo.setEnabled(enabled)


    @property
    def model_key(self) -> str:
        """Selected AI model key for the session config."""
        return self._model_combo.currentData() or "bong_baseline"

    @property
    def cnn_pilot_sgd_enabled(self) -> bool:
        """Whether the CNN comparison lane uses online pilot SGD."""
        return self._cnn_pilot_sgd_checkbox.isChecked()

    def set_model_control_enabled(self, enabled: bool) -> None:
        """Enable/disable the model selector."""
        self._model_combo.setEnabled(enabled)
        self._cnn_pilot_sgd_checkbox.setEnabled(enabled)

    def show_recorded_modulation(self, modulation: str) -> None:
        """Show a recording's modulation read-only in the disabled combo.

        If the value matches a known option, select it; otherwise show
        the raw value in the note label.
        """
        for i in range(self._mod_combo.count()):
            if self._mod_combo.itemData(i) == modulation:
                self._mod_combo.setCurrentIndex(i)
                self._mod_note.hide()
                return
        # Unknown value — show as note
        self._mod_note.setText(f"Recording uses: {modulation}")
        self._mod_note.show()

    def set_source_controls_enabled(self, enabled: bool) -> None:
        """Enable/disable source mode and file picker (disable during a run)."""
        self._radio_realtime.setEnabled(enabled)
        self._radio_recorded.setEnabled(enabled)
        is_rec = self._radio_recorded.isChecked()
        self._recorded_card.setEnabled(enabled and is_rec)
        self._packet_combo.setEnabled(enabled and not is_rec)
        self._packet_rate_combo.setEnabled(enabled and not is_rec)

    @property
    def viterbi_enabled(self) -> bool:
        """Desired Viterbi/decode_mac state for the next session start."""
        return bool(self._viterbi_enabled)

    def _find_frequency_index(self, freq_hz: float) -> int:
        for i in range(self._freq_combo.count()):
            if abs(float(self._freq_combo.itemData(i)) - float(freq_hz)) < 1.0:
                return i
        return -1

    def _emit_frequency_changed(self, _index: int) -> None:
        self.frequency_changed.emit(self.carrier_freq_hz)
