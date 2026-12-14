"""
Channel Overlay Panel — controls for synthetic post-FFT channel degradation.

Provides seeded static or per-packet-fading indoor TDL profiles, a legacy
two-tap stress channel, signed residual CFO, target effective SNR, and a
48-subcarrier channel-response heat bar.

Each disruption is active when its slider is at a non-zero value.
All controls write a JSON signal file to the run folder; the backend
reads it on the next snapshot tick and updates the AI bridge.
"""

import json
import logging
from pathlib import Path
from typing import List, Optional

from PyQt5.QtCore import QSignalBlocker, Qt
from PyQt5.QtGui import QColor, QPainter
from PyQt5.QtWidgets import (
    QComboBox, QDoubleSpinBox, QFrame, QGridLayout, QHBoxLayout, QLabel,
    QSlider, QSpinBox,
    QVBoxLayout, QWidget,
)

from ai.common.gui_channel import DEFAULT_CHANNEL_EVOLUTION_ALPHA
from ai.common.environment_channel import PROFILES as ENV_PROFILES
from gui.scale import fs, pt as role_pt, ui_scale
from gui.snr import SNR_CONVENTION_TOOLTIP

log = logging.getLogger(__name__)

# Tau slider: valid values 2, 4, 6, 8 (step 2)
_TAU_VALUES = [2, 4, 6, 8]
_NOISE_OFF_VALUE = 41
_NOISE_MIN_DB = -20
_NOISE_MAX_DB = 40
_INDOOR_PROFILES = (
    ("Home TGn B", "home_tgn_b"),
    ("Office TGn D", "office_tgn_d"),
    ("Warehouse TGn E", "industrial_warehouse_tgn_e"),
    ("Off (bypass all impairments)", "off"),
    ("Manual / Two-tap stress", "manual"),
    ("Residential LOS (15 ns)", "residential_los"),
    ("Small office NLOS (30 ns)", "small_office_nlos"),
    ("Typical office NLOS (50 ns)", "typical_office_nlos"),
    ("Hard nonlinear + interference", "hard_nonlinear_interference"),
    ("Receiver sweep (8% EVM)", "receiver_sweep"),
)
_FADING_MODES = (
    ("Static", "static"),
    ("Block Rayleigh", "block_rayleigh"),
)


class ChannelResponseBar(QWidget):
    """Lightweight heat bar showing |H_channel| in dB for 48 data subcarriers.

    Green = near 0 dB (no fade), yellow = mild, orange = moderate, red = deep null.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._response_db: List[float] = [0.0] * 48
        self.setMinimumHeight(28)
        self.setMaximumHeight(36)

    def set_response(self, response_db: List[float]) -> None:
        if len(response_db) == 48:
            self._response_db = list(response_db)
            self.update()

    @staticmethod
    def _db_to_color(db: float) -> QColor:
        """Map dB attenuation to a color: 0 dB=green, -20 dB=red."""
        # Clamp to [-25, 5] range
        clamped = max(-25.0, min(5.0, db))
        # Normalize to [0, 1] where 1=good (0 dB), 0=bad (-25 dB)
        t = (clamped + 25.0) / 30.0
        # Green → yellow → orange → red
        if t > 0.66:
            # Green to yellow
            frac = (t - 0.66) / 0.34
            r = int(255 * (1 - frac) * 0.8 + 50)
            g = int(200 + 55 * frac)
            return QColor(min(r, 255), min(g, 255), 80)
        elif t > 0.33:
            # Yellow to orange
            frac = (t - 0.33) / 0.33
            return QColor(255, int(140 + 100 * frac), 50)
        else:
            # Orange to red
            frac = t / 0.33
            return QColor(int(200 + 55 * frac), int(50 + 80 * frac), 50)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, False)

        w = self.width()
        h = self.height()
        n = len(self._response_db)
        if n == 0:
            return

        bar_w = max(1, w / n)
        for i, db_val in enumerate(self._response_db):
            x = int(i * bar_w)
            bw = int((i + 1) * bar_w) - x
            color = self._db_to_color(db_val)
            painter.fillRect(x, 0, bw, h, color)

        painter.end()


class ChannelPanel(QFrame):
    """Horizontal panel for synthetic channel overlay controls."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(
            "QFrame#ChannelPanel { background: white; border: 1px solid #dde1e6; "
            "border-radius: 8px; }"
        )
        self.setObjectName("ChannelPanel")
        self.setMaximumHeight(150)
        self._run_folder: Optional[Path] = None
        self._controls_enabled = True

        outer = QHBoxLayout(self)
        outer.setContentsMargins(12, 8, 12, 8)
        outer.setSpacing(16)
        self._outer = outer

        # --- Status column (left) ---
        status_col = QVBoxLayout()
        self._status_header = QLabel("HOST IQ CHANNEL")
        self._status_header.setStyleSheet(
            f"{fs('label')}; font-weight: bold; color: #6c757d; "
            "text-transform: uppercase; border: none;"
        )
        status_col.addWidget(self._status_header)
        from gui.widgets.neighbor_aps import NeighborDialog
        from PyQt5.QtWidgets import QPushButton
        self._neighbors=NeighborDialog(self)
        neighbor_button=QPushButton('Neighbor APs...')
        neighbor_button.clicked.connect(self._neighbors.show)
        status_col.addWidget(neighbor_button)

        self._status_label = QLabel("All Off")
        self._status_label.setStyleSheet(
            f"{fs('body')}; font-weight: bold; color: #6c757d; border: none;"
        )
        status_col.addWidget(self._status_label)
        status_col.addStretch(1)
        outer.addLayout(status_col)

        # --- Slider columns: use QGridLayout for perfect row alignment ---
        # Row 0 = titles, Row 1 = sliders, Row 2 = value labels,
        # Row 3 = stretch (pushes extras down), Row 4 = extras
        self._title_style = f"{fs('body')}; font-weight: bold; color: #212529; border: none;"
        self._value_style = f"{fs('body')}; color: #495057; border: none;"

        grid = QGridLayout()
        grid.setSpacing(8)
        self._grid = grid
        self._control_title_labels = []
        self._control_value_labels = []

        # Column 0: CFO
        cfo_title = QLabel("CFO (Subcarrier Spacing)")
        self._control_title_labels.append(cfo_title)
        cfo_title.setStyleSheet(self._title_style)
        grid.addWidget(cfo_title, 0, 0)

        self._cfo_slider = QSlider(Qt.Horizontal)
        self._cfo_slider.setMinimum(-150)
        self._cfo_slider.setMaximum(150)
        self._cfo_slider.setValue(0)
        self._cfo_slider.setSingleStep(1)
        self._cfo_slider.setTickPosition(QSlider.TicksBelow)
        self._cfo_slider.setTickInterval(50)
        self._cfo_slider.setMinimumWidth(90)
        self._cfo_slider.setStyleSheet(_SLIDER_STYLE)
        self._cfo_slider.valueChanged.connect(self._on_param_changed)
        grid.addWidget(self._cfo_slider, 1, 0)

        self._cfo_label = QLabel("0.000 \u0394f")
        self._control_value_labels.append(self._cfo_label)
        self._cfo_label.setStyleSheet(self._value_style)
        grid.addWidget(self._cfo_label, 2, 0)

        # Column 1: Multipath Factor
        mp_title = QLabel("Multipath Factor (\u03b1)")
        self._control_title_labels.append(mp_title)
        mp_title.setStyleSheet(self._title_style)
        grid.addWidget(mp_title, 0, 1)

        self._multipath_slider = QSlider(Qt.Horizontal)
        self._multipath_slider.setMinimum(0)
        self._multipath_slider.setMaximum(100)
        self._multipath_slider.setValue(0)
        self._multipath_slider.setSingleStep(5)
        self._multipath_slider.setTickPosition(QSlider.TicksBelow)
        self._multipath_slider.setTickInterval(25)
        self._multipath_slider.setMinimumWidth(90)
        self._multipath_slider.setStyleSheet(_SLIDER_STYLE)
        self._multipath_slider.valueChanged.connect(self._on_param_changed)
        grid.addWidget(self._multipath_slider, 1, 1)

        self._mp_label = QLabel("\u03b1 = 0.00")
        self._control_value_labels.append(self._mp_label)
        self._mp_label.setStyleSheet(self._value_style)
        grid.addWidget(self._mp_label, 2, 1)

        # Column 2: Reflection Delay
        tau_title = QLabel("Reflection Delay (\u03c4)")
        self._control_title_labels.append(tau_title)
        tau_title.setStyleSheet(self._title_style)
        grid.addWidget(tau_title, 0, 2)

        self._tau_slider = QSlider(Qt.Horizontal)
        self._tau_slider.setMinimum(0)
        self._tau_slider.setMaximum(len(_TAU_VALUES) - 1)
        self._tau_slider.setValue(1)  # default tau=4
        self._tau_slider.setSingleStep(1)
        self._tau_slider.setTickPosition(QSlider.TicksBelow)
        self._tau_slider.setTickInterval(1)
        self._tau_slider.setMinimumWidth(70)
        self._tau_slider.setStyleSheet(_SLIDER_STYLE)
        self._tau_slider.valueChanged.connect(self._on_param_changed)
        grid.addWidget(self._tau_slider, 1, 2)

        self._tau_label = QLabel("\u03c4 = 4")
        self._control_value_labels.append(self._tau_label)
        self._tau_label.setStyleSheet(self._value_style)
        grid.addWidget(self._tau_label, 2, 2)

        # Column 3: Synthetic Noise
        noise_title = QLabel("Added IQ AWGN SNR")
        noise_title.setToolTip(SNR_CONVENTION_TOOLTIP)
        self._control_title_labels.append(noise_title)
        noise_title.setStyleSheet(self._title_style)
        grid.addWidget(noise_title, 0, 3)

        self._noise_slider = QSlider(Qt.Horizontal)
        self._noise_slider.setToolTip("Added time-domain AWGN relative to the fixed clean input LTF power. Measured LTF SNR also includes propagation, physical noise and AP interference.")
        self._noise_slider.setMinimum(_NOISE_MIN_DB)
        self._noise_slider.setMaximum(_NOISE_OFF_VALUE)
        # QPSK BONG reference point: enters the deployed 10-12 dB working
        # zone while leaving headroom for the nonlinear residual.
        self._noise_slider.setValue(_NOISE_OFF_VALUE)
        self._noise_slider.setSingleStep(1)
        self._noise_slider.setTickPosition(QSlider.TicksBelow)
        self._noise_slider.setTickInterval(5)
        self._noise_slider.setMinimumWidth(90)
        self._noise_slider.setStyleSheet(_SLIDER_STYLE)
        self._noise_slider.valueChanged.connect(self._on_param_changed)
        grid.addWidget(self._noise_slider, 1, 3)

        self._noise_label = QLabel("Off")
        self._control_value_labels.append(self._noise_label)
        self._noise_label.setStyleSheet(self._value_style)
        grid.addWidget(self._noise_label, 2, 3)

        profile_title = QLabel("Indoor TDL Profile")
        self._control_title_labels.append(profile_title)
        profile_title.setStyleSheet(self._title_style)
        grid.addWidget(profile_title, 0, 4)
        self._profile_combo = QComboBox()
        for label, key in _INDOOR_PROFILES:
            self._profile_combo.addItem(label, key)
        self._profile_combo.setCurrentIndex(
            self._profile_combo.findData("receiver_sweep")
        )
        self._profile_combo.currentIndexChanged.connect(self._on_profile_changed)
        grid.addWidget(self._profile_combo, 1, 4)
        self._profile_label = QLabel("Propagation off")
        self._control_value_labels.append(self._profile_label)
        self._profile_label.setStyleSheet(self._value_style)
        grid.addWidget(self._profile_label, 2, 4)

        seed_title = QLabel("Channel Seed")
        self._control_title_labels.append(seed_title)
        seed_title.setStyleSheet(self._title_style)
        grid.addWidget(seed_title, 0, 5)
        self._seed_spin = QSpinBox()
        self._seed_spin.setRange(0, 999999)
        self._seed_spin.setValue(92081)
        self._seed_spin.valueChanged.connect(self._on_param_changed)
        grid.addWidget(self._seed_spin, 1, 5)
        self._seed_label = QLabel("Fixed realization")
        self._control_value_labels.append(self._seed_label)
        self._seed_label.setStyleSheet(self._value_style)
        grid.addWidget(self._seed_label, 2, 5)

        fading_title = QLabel("Fading Evolution")
        self._control_title_labels.append(fading_title)
        fading_title.setStyleSheet(self._title_style)
        grid.addWidget(fading_title, 0, 6)
        self._fading_combo = QComboBox()
        for label, key in _FADING_MODES:
            self._fading_combo.addItem(label, key)
        grid.addWidget(self._fading_combo, 1, 6)
        self._fading_label = QLabel("Per-packet TDL")
        self._control_value_labels.append(self._fading_label)
        self._fading_label.setStyleSheet(self._value_style)
        grid.addWidget(self._fading_label, 2, 6)

        evolution_title = QLabel("Channel Memory (α)")
        self._control_title_labels.append(evolution_title)
        evolution_title.setStyleSheet(self._title_style)
        grid.addWidget(evolution_title, 0, 7)
        self._evolution_alpha_spin = QDoubleSpinBox()
        self._evolution_alpha_spin.setRange(0.0, 1.0)
        self._evolution_alpha_spin.setDecimals(2)
        self._evolution_alpha_spin.setSingleStep(0.05)
        self._evolution_alpha_spin.setValue(0.7)
        self._evolution_alpha_spin.setToolTip(
            "Channel evolution: H(t) = α H(t-1) + (1-α) H innovation(t)"
        )
        self._evolution_alpha_spin.valueChanged.connect(self._on_param_changed)
        grid.addWidget(self._evolution_alpha_spin, 1, 7)
        self._evolution_alpha_label = QLabel("0.90 previous + 0.10 innovation")
        self._control_value_labels.append(self._evolution_alpha_label)
        self._evolution_alpha_label.setStyleSheet(self._value_style)
        grid.addWidget(self._evolution_alpha_label, 2, 7)
        self._fading_combo.setCurrentIndex(
            self._fading_combo.findData("block_rayleigh")
        )
        self._fading_combo.currentIndexChanged.connect(self._on_param_changed)

        outer.addLayout(grid, stretch=2)

        # --- Channel response heat bar (right) ---
        resp_col = QVBoxLayout()
        title_row = QHBoxLayout()
        title_row.setContentsMargins(0, 0, 0, 0)
        title_row.setSpacing(8)

        resp_title = QLabel("Synthetic Response (48 Subcarriers)")
        self._response_title = resp_title
        resp_title.setStyleSheet(self._title_style)
        title_row.addWidget(resp_title)

        title_row.addStretch(1)

        self._bandwidth_label = QLabel("")
        self._bandwidth_label.setStyleSheet(
            f"{fs('caption')}; color: #495057; border: none;"
        )
        self._bandwidth_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        title_row.addWidget(self._bandwidth_label)

        resp_col.addLayout(title_row)

        self._heat_bar = ChannelResponseBar()
        resp_col.addWidget(self._heat_bar)

        self._resp_range_label = QLabel("")
        # Live scan text is formatted as exactly two compact lines. Automatic
        # wrapping can create a third line and collide with the frequency row.
        self._resp_range_label.setWordWrap(False)
        self._resp_range_label.setTextFormat(Qt.PlainText)
        self._resp_range_label.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self._resp_range_label.setStyleSheet(
            f"{fs('caption')}; color: #6c757d; border: none;"
        )
        resp_col.addWidget(self._resp_range_label)

        # Carrier frequency labels (bottom and top data subcarrier)
        center_freq_mhz = 2412.0
        sc_spacing_mhz = 20.0 / 64.0  # 312.5 kHz for 20 MHz legacy OFDM
        bottom_freq = center_freq_mhz - 26 * sc_spacing_mhz
        top_freq = center_freq_mhz + 26 * sc_spacing_mhz
        freq_row = QHBoxLayout()
        freq_bottom = QLabel(f"{bottom_freq:.1f} MHz")
        freq_bottom.setStyleSheet(f"{fs('caption')}; color: #6c757d; border: none;")
        freq_bottom.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        freq_top = QLabel(f"{top_freq:.1f} MHz")
        freq_top.setStyleSheet(f"{fs('caption')}; color: #6c757d; border: none;")
        freq_top.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        freq_row.addWidget(freq_bottom)
        freq_row.addStretch(1)
        freq_row.addWidget(freq_top)
        resp_col.addLayout(freq_row)
        resp_col.addStretch(1)

        outer.addLayout(resp_col, stretch=1)
        self._center_freq_hz = 2412e6
        self._freq_bottom_label = freq_bottom
        self._freq_top_label = freq_top
        self._update_frequency_labels()
        self.refresh_ui_scale()

    # ------------------------------------------------------------------
    # Parameter access
    # ------------------------------------------------------------------

    @property
    def _tau_value(self) -> int:
        idx = self._tau_slider.value()
        return _TAU_VALUES[min(idx, len(_TAU_VALUES) - 1)]

    @property
    def _noise_snr_db(self) -> Optional[float]:
        val = self._noise_slider.value()
        if val == _NOISE_OFF_VALUE:
            return None  # Off
        return float(val)

    @property
    def _cfo_value(self) -> float:
        """Normalized residual CFO in subcarrier spacings (Δf units)."""
        return self._cfo_slider.value() * 0.001

    @property
    def _channel_profile(self) -> str:
        selected = str(self._profile_combo.currentData() or "off")
        if selected == "manual":
            return "off"
        if selected == "receiver_sweep":
            return "residential_los"
        return (
            "typical_office_nlos"
            if selected == "hard_nonlinear_interference" else selected
        )

    @property
    def _hard_profile_selected(self) -> bool:
        return self._profile_combo.currentData() == "hard_nonlinear_interference"

    @property
    def _fading_mode(self) -> str:
        if self._profile_combo.currentData() in {"off", "manual"}:
            return "static"
        if self._hard_profile_selected or self._profile_combo.currentData() == "receiver_sweep":
            return "block_rayleigh"
        return str(self._fading_combo.currentData() or "static")

    # ------------------------------------------------------------------
    # Signal file writing
    # ------------------------------------------------------------------

    def set_run_folder(self, path: Optional[Path]) -> None:
        self._run_folder = path
        self._neighbors.set_run_folder(path)
        if path is not None:
            self._write_overlay_config()

    def set_center_frequency_hz(self, freq_hz: float) -> None:
        self._center_freq_hz = float(freq_hz)
        self._update_frequency_labels()

    def _on_param_changed(self, _value=None) -> None:
        """Update labels and write signal file when any parameter changes."""
        self._refresh_parameter_display()
        self._write_overlay_config()

    def _refresh_parameter_display(self) -> None:
        """Refresh control labels without changing the backend configuration."""
        # Update labels
        mp_val = self._multipath_slider.value()
        alpha = mp_val / 100.0
        self._mp_label.setText(f"\u03b1 = {alpha:.2f}")

        tau = self._tau_value
        self._tau_label.setText(f"\u03c4 = {tau}")

        cfo = self._cfo_value
        self._cfo_label.setText(f"{cfo:.3f} \u0394f")

        noise = self._noise_snr_db
        if noise is None:
            self._noise_label.setText("Off")
        elif noise < 0:
            self._noise_label.setText(f"{noise:.0f} dB (very harsh)")
        elif noise == 0:
            self._noise_label.setText("0 dB (extreme)")
        else:
            self._noise_label.setText(f"{noise:.0f} dB")

        profile = self._channel_profile
        profile_active = profile != "off"
        fading_mode = self._fading_mode
        hard_profile = self._hard_profile_selected
        evolution_alpha = 0.10 if hard_profile else self._evolution_alpha_spin.value()
        self._profile_label.setText(
            "NLOS50 + PA + interferer" if hard_profile
            else "Indoor TDL" if profile_active else "All impairments bypassed"
            if self._profile_combo.currentData() == "off" else "Manual controls"
        )
        self._fading_label.setText(
            "Fixed H" if fading_mode == "static" else "Per-packet H"
        )
        self._evolution_alpha_label.setText(
            f"{evolution_alpha:.2f} previous + "
            f"{1.0 - evolution_alpha:.2f} innovation"
        )
        self.set_controls_enabled(self._controls_enabled)
        self._fading_combo.setEnabled(self._controls_enabled and profile_active and not hard_profile)
        self._evolution_alpha_spin.setEnabled(
            self._controls_enabled and profile_active and fading_mode == "block_rayleigh" and not hard_profile
        )

        if profile in ENV_PROFILES:
            self._evolution_alpha_spin.setEnabled(False)
            self._evolution_alpha_label.setText('Mobility / Bell spectrum')
            self._evolution_alpha_spin.setToolTip('TGn uses physical-time Bell-spectrum fading; this legacy alpha is unused.')
            self._fading_label.setText('Static' if fading_mode=='static' else 'Bell, packet sampled')

        # Status label: show which disruptions are active
        active = []
        if abs(cfo) > 0.0:
            active.append(f"CFO {cfo:+.3f} \u0394f")
        if mp_val > 0 and not profile_active:
            active.append("Multipath")
        if profile_active:
            active.append(
                "Block fading" if fading_mode == "block_rayleigh" else "Indoor TDL"
            )
        if hard_profile:
            active.extend(("4% nonlinear EVM", "24 dB-SIR interferer"))
        elif self._profile_combo.currentData() == "receiver_sweep":
            active.extend(("8% nonlinear EVM", "40 dB-SIR interferer"))
        if noise is not None:
            active.append(f"Added AWGN SNR {noise:g} dB")
        if active:
            self._status_label.setText(" + ".join(active))
            self._status_label.setStyleSheet(
                f"{fs('body')}; font-weight: bold; color: #e67e22; border: none;"
            )
        else:
            self._status_label.setText("All Off")
            self._status_label.setStyleSheet(
                f"{fs('body')}; font-weight: bold; color: #6c757d; border: none;"
            )

        self._status_label.setToolTip(self._status_label.text())


    def show_completed_scan(self, scan: dict) -> dict:
        """Temporarily show the channel represented by a completed scan.

        The returned state can be passed to :meth:`restore_display`.  Signals
        are blocked throughout, so preparing a screenshot never writes a new
        runtime channel command.
        """
        state = {
            "cfo": self._cfo_slider.value(),
            "alpha": self._multipath_slider.value(),
            "tau_index": self._tau_slider.value(),
            "noise": self._noise_slider.value(),
            "profile_index": self._profile_combo.currentIndex(),
            "seed": self._seed_spin.value(),
            "fading_index": self._fading_combo.currentIndex(),
            "evolution_alpha": self._evolution_alpha_spin.value(),
            "status_header": self._status_header.text(),
            "response_title": self._response_title.text(),
            "response": list(self._heat_bar._response_db),
            "response_label": self._resp_range_label.text(),
        }
        widgets = (
            self._cfo_slider, self._multipath_slider, self._tau_slider,
            self._noise_slider, self._profile_combo, self._seed_spin,
            self._fading_combo, self._evolution_alpha_spin,
        )
        blockers = [QSignalBlocker(widget) for widget in widgets]
        try:
            cfo = float(scan.get("cfo", 0.0) or 0.0)
            self._cfo_slider.setValue(round(cfo * 1000.0))
            self._multipath_slider.setValue(
                int(scan.get("multipath_alpha_pct", 0) or 0)
            )
            tau = int(scan.get("reflection_delay", 4) or 4)
            self._tau_slider.setValue(
                _TAU_VALUES.index(tau) if tau in _TAU_VALUES else 1
            )
            # The completed curve spans many SNRs. Keep the slider neutral and
            # put the exact measured range in its label below.
            self._noise_slider.setValue(_NOISE_OFF_VALUE)
            profile = str(scan.get("channel_profile", "off") or "off")
            if (
                profile == "typical_office_nlos"
                and float(scan.get("nonlinear_evm_pct", 0.0) or 0.0) == 4.0
                and float(scan.get("interference_sir_db", 0.0) or 0.0) == 24.0
            ):
                profile = "hard_nonlinear_interference"
            elif (profile == "residential_los"
                  and float(scan.get("nonlinear_evm_pct", 0.0) or 0.0) == 8.0
                  and scan.get("interference_sir_db") == 40.0):
                profile = "receiver_sweep"
            profile_index = self._profile_combo.findData(profile)
            self._profile_combo.setCurrentIndex(max(0, profile_index))
            seed = int(scan.get("channel_seed", 80211) or 80211)
            self._seed_spin.setValue(seed)
            fading_mode = str(scan.get("fading_mode", "static") or "static")
            fading_index = self._fading_combo.findData(fading_mode)
            self._fading_combo.setCurrentIndex(max(0, fading_index))
            evolution_alpha = scan.get(
                "channel_evolution_alpha", DEFAULT_CHANNEL_EVOLUTION_ALPHA,
            )
            if profile not in ENV_PROFILES and evolution_alpha is not None:
                evolution_alpha = float(evolution_alpha)
                self._evolution_alpha_spin.setValue(evolution_alpha)
            self._refresh_parameter_display()
            # A completed hard-profile scan may have overridden the preset's
            # 0.10 value. Show the alpha recorded in that scan's evidence.
            if profile not in ENV_PROFILES:
                self._evolution_alpha_label.setText(
                    "Not reported" if evolution_alpha is None else
                    f"{evolution_alpha:.2f} previous + "
                    f"{1.0 - evolution_alpha:.2f} innovation"
                )
                if evolution_alpha is None:
                    self._evolution_alpha_spin.setEnabled(False)

            target_values = [
                float(value) for value in (scan.get("target_snr_db") or [])
                if value is not None
            ]
            if target_values:
                self._noise_label.setText(
                    f"Scan {max(target_values):.1f} to {min(target_values):.1f} dB"
                )
            self._status_header.setText("SYNTHETIC CHANNEL - COMPLETED SCAN")
            self._response_title.setText("Completed Scan Response (48 Data Subcarriers)")
            active = []
            if profile != "off":
                active.append(
                    "Block fading" if fading_mode == "block_rayleigh"
                    else "Indoor TDL"
                )
            if profile == "hard_nonlinear_interference":
                active.extend(("4% nonlinear EVM", "24 dB-SIR interferer"))
            elif profile == "receiver_sweep":
                active.extend(("8% nonlinear EVM", "40 dB-SIR interferer"))
            if target_values:
                active.append("AWGN sweep")
            self._status_label.setText(" + ".join(active) or "All Off")

            self._show_scan_response(
                profile=(
                    "typical_office_nlos"
                    if profile == "hard_nonlinear_interference" else
                    "residential_los" if profile == "receiver_sweep" else profile
                ),
                seed=seed,
                fading_mode=fading_mode,
                evolution_alpha=evolution_alpha,
                scan_snr_values=target_values,
            )
        finally:
            del blockers
        return state

    def _show_scan_response(
        self, *, profile: str, seed: int, fading_mode: str,
        evolution_alpha: Optional[float],
        scan_snr_values: List[float],
    ) -> None:
        """Render the deterministic first channel block used by the scan."""
        if profile == "off":
            response_db = [0.0] * 48
            profile_label = "Off"
        else:
            import numpy as np

            from ai.common.data_io import data_idx_52, seq_mask
            from ai.common.gui_channel import (
                INDOOR_PROFILES, build_indoor_block_fading_state,
                build_indoor_channel_H,
            )

            if fading_mode == "block_rayleigh":
                fading_state, _ = build_indoor_block_fading_state(
                    profile, seed, 1,
                    evolution_alpha=evolution_alpha,
                )
                response = fading_state.current_response()
            else:
                response, _ = build_indoor_channel_H(profile, seed)
            response_48 = response[seq_mask][data_idx_52]
            response_db = (
                20.0 * np.log10(np.maximum(np.abs(response_48), 1e-10))
            ).tolist()
            profile_label = str(
                INDOOR_PROFILES.get(profile, {}).get("label", profile)
            )

        self._heat_bar.set_response(response_db)
        snr_text = ""
        if scan_snr_values:
            snr_text = (
                f", SNR sweep {max(scan_snr_values):.1f} to "
                f"{min(scan_snr_values):.1f} dB"
            )
        fading_text = (
            "Bell-spectrum fading, packet sampled" if profile in ENV_PROFILES else
            ("per-packet fading, α not reported" if evolution_alpha is None else
             f"per-packet fading, α={evolution_alpha:.2f}")
            if fading_mode == "block_rayleigh" else "static fading"
        )
        self._resp_range_label.setText(
            f"Scan response: {min(response_db):+.1f} to {max(response_db):+.1f} dB"
            f" | {profile_label} seed {seed}, {fading_text}{snr_text}"
        )
        if profile in ('home_tgn_b','office_tgn_d','industrial_warehouse_tgn_e'):
            self._resp_range_label.setText(
                f"Scan response: {min(response_db):+.1f} to {max(response_db):+.1f} dB"
                f" | {profile_label} seed {seed}, time-based Bell fading{snr_text}")

    def restore_display(self, state: dict) -> None:
        """Restore controls and response after a completed-scan screenshot."""
        widgets = (
            self._cfo_slider, self._multipath_slider, self._tau_slider,
            self._noise_slider, self._profile_combo, self._seed_spin,
            self._fading_combo, self._evolution_alpha_spin,
        )
        blockers = [QSignalBlocker(widget) for widget in widgets]
        try:
            self._cfo_slider.setValue(int(state["cfo"]))
            self._multipath_slider.setValue(int(state["alpha"]))
            self._tau_slider.setValue(int(state["tau_index"]))
            self._noise_slider.setValue(int(state["noise"]))
            self._profile_combo.setCurrentIndex(int(state["profile_index"]))
            self._seed_spin.setValue(int(state["seed"]))
            self._fading_combo.setCurrentIndex(int(state["fading_index"]))
            self._evolution_alpha_spin.setValue(float(state["evolution_alpha"]))
            self._refresh_parameter_display()
            self._status_header.setText(str(state["status_header"]))
            self._response_title.setText(str(state["response_title"]))
            self._heat_bar.set_response(list(state["response"]))
            self._resp_range_label.setText(str(state["response_label"]))
        finally:
            del blockers

    def _on_profile_changed(self, *_args) -> None:
        if self._profile_combo.currentData() == "off":
            widgets = (self._cfo_slider, self._multipath_slider,
                       self._noise_slider, self._fading_combo)
            blockers = [QSignalBlocker(widget) for widget in widgets]
            try:
                self._cfo_slider.setValue(0)
                self._multipath_slider.setValue(0)
                self._noise_slider.setValue(_NOISE_OFF_VALUE)
                self._fading_combo.setCurrentIndex(self._fading_combo.findData("static"))
            finally:
                del blockers
        if self._profile_combo.currentData() == "receiver_sweep":
            blocker = QSignalBlocker(self._evolution_alpha_spin)
            self._evolution_alpha_spin.setValue(0.7)
            del blocker
        self._on_param_changed()

    def channel_config(self) -> dict:
        """The exact channel selected by the GUI, shared by live and scan actions."""
        hard_profile = self._hard_profile_selected
        cfg = {
            "alpha_pct": self._multipath_slider.value(),
            "tau": self._tau_value,
            "noise_snr_db": None,
            "target_snr_db": self._noise_snr_db,
            "cfo": self._cfo_value,
            "channel_profile": self._channel_profile,
            "channel_seed": self._seed_spin.value(),
            "fading_mode": self._fading_mode,
            "channel_preset": (
                "hard_nonlinear_interference" if hard_profile else "custom"
            ),
            "channel_evolution_alpha": (
                0.10 if hard_profile else self._evolution_alpha_spin.value()
            ),
            "waveform_emulator_enabled": self._channel_profile != "off",
            "nonlinear_evm_pct": 4.0 if hard_profile else 0.0,
            "nonlinear_ampm_deg": 8.0 if hard_profile else 0.0,
            "nonlinear_memory_depth": 2 if hard_profile else 0,
            "interference_sir_db": 24.0 if hard_profile else None,
            "interference_tone_offset_subcarriers": 7.25,
        }
        if self._profile_combo.currentData() == "receiver_sweep":
            cfg.update(channel_preset="receiver_sweep", nonlinear_evm_pct=8.0,
                       nonlinear_ampm_deg=0.5, nonlinear_memory_depth=2,
                       interference_sir_db=40.0)
        if self._profile_combo.currentData() == "off":
            # Export a true bypass even if a display-only refresh left stale sliders.
            cfg.update(channel_preset="off", alpha_pct=0, cfo=0.0,
                       noise_snr_db=None, target_snr_db=None, fading_mode="static",
                       waveform_emulator_enabled=False, nonlinear_evm_pct=0.0,
                       nonlinear_ampm_deg=0.0, nonlinear_memory_depth=0,
                       interference_sir_db=None)
        cfg["waveform_emulator_enabled"] = True  # all impairments are host IQ only
        return cfg

    def _write_overlay_config(self) -> None:
        if self._run_folder is None:return
        from python_rx.control_files import atomic_json
        atomic_json(self._run_folder/'channel_overlay.json',self.channel_config())

    # ------------------------------------------------------------------
    # Snapshot update (heat bar + labels from backend state)
    # ------------------------------------------------------------------

    def update_from_snapshot(self, snap: dict) -> None:
        """Update the heat bar from the backend snapshot."""
        self._neighbors.refresh_status()
        response_db = snap.get("channel_overlay_response_db", [])
        if response_db and len(response_db) == 48:
            self._heat_bar.set_response(response_db)
            min_db = min(response_db)
            max_db = max(response_db)
            params = snap.get("channel_overlay_parameters", {}) or {}
            scan = snap.get("ber_snr_scan") or {}
            scan_running = (
                scan.get("scan_type") == "synthetic_noise"
                and scan.get("status") == "running"
            )
            if scan_running and params:
                self._show_live_scan_parameters(params)
            parameter_parts = []
            if params:
                parameter_parts.extend((
                    f"CFO {float(params.get('cfo', 0.0)):.3f} Δf",
                    f"α {int(params.get('alpha_pct', 0))}%",
                    f"τ {int(params.get('tau', 4))}",
                    f"θ {float(params.get('theta_deg', 0.0)):.0f}°",
                ))
                noise = params.get("noise_snr_db")
                target_snr = params.get("target_snr_db")
                parameter_parts.append(
                    (
                        "noise off" if noise is None
                        else f"noise {float(noise):.1f} dB"
                    )
                    if target_snr is None
                    else f"target LTF SNR {float(target_snr):.1f} dB"
                )
                parameter_parts.append(
                    f"{params.get('profile_label', 'Off')} seed {int(params.get('seed', 80211))}"
                )
                fading_mode = str(params.get("fading_mode", "static"))
                if str(params.get("profile", "")) in ENV_PROFILES:
                    parameter_parts.append("Bell-spectrum fading, packet sampled")
                elif fading_mode == "block_rayleigh":
                    evolution = params.get("channel_evolution_alpha", DEFAULT_CHANNEL_EVOLUTION_ALPHA)
                    parameter_parts.append(
                        "per-packet fading, α not reported" if evolution is None else
                        f"per-packet fading, α={float(evolution):.2f}"
                    )
                else:
                    parameter_parts.append("static fading")
                if params.get("response_source") == "waveform_emulator":
                    packet_index = params.get("waveform_packet_index")
                    parameter_parts.append(
                        "waveform-synchronized"
                        if packet_index is None
                        else f"waveform packet {int(packet_index)}"
                    )
                nonlinear_evm = float(
                    params.get("nonlinear_evm_pct", 0.0) or 0.0
                )
                if nonlinear_evm > 0.0:
                    parameter_parts.append(f"nonlinear EVM {nonlinear_evm:.1f}%")
                interference_sir = params.get("interference_sir_db")
                if interference_sir is not None:
                    tone = float(
                        params.get(
                            "interference_tone_offset_subcarriers", 7.25,
                        )
                    )
                    parameter_parts.append(
                        f"interferer {float(interference_sir):.1f} dB SIR "
                        f"at {tone:+.2f} bins"
                    )
            range_text = f"response {min_db:+.1f} to {max_db:+.1f} dB"
            if scan_running and params:
                self._response_title.setText(
                    "Applied Waveform Response (48 Data Subcarriers)"
                    if params.get("response_source") == "waveform_emulator"
                    else "Applied Backend Response (48 Data Subcarriers)"
                )
                seed = int(params.get("seed", 80211))
                target_snr = params.get("target_snr_db")
                noise_snr = params.get("noise_snr_db")
                snr_text = (
                    f"target LTF SNR {float(target_snr):.1f} dB"
                    if target_snr is not None else
                    "AWGN off" if noise_snr is None else
                    f"AWGN {float(noise_snr):.1f} dB"
                )
                source = (
                    "waveform"
                    if params.get("response_source") == "waveform_emulator"
                    else "backend"
                )
                packet_index = params.get("waveform_packet_index")
                packet_text = (
                    "" if packet_index is None
                    else f" | response packet {int(packet_index)}"
                )
                short_packet = (
                    "" if packet_index is None else f" | pkt {int(packet_index)}"
                )
                short_snr = (
                    f"target {float(target_snr):.1f} dB"
                    if target_snr is not None else
                    "AWGN off" if noise_snr is None else
                    f"AWGN {float(noise_snr):.1f} dB"
                )
                first_line = (
                    f"Seed {seed} | {short_snr.replace(' dB', '')}{short_packet} | "
                    f"H {min_db:+.1f}..{max_db:+.1f}dB"
                )
                profile = str(params.get("profile_label", "Off"))
                evolution = params.get(
                    "channel_evolution_alpha",
                    DEFAULT_CHANNEL_EVOLUTION_ALPHA,
                )
                evm = float(params.get("nonlinear_evm_pct", 0.0) or 0.0)
                measured_evm = params.get("measured_evm_pct")
                ampm = float(params.get("nonlinear_ampm_deg", 0.0) or 0.0)
                memory = int(params.get("nonlinear_memory_depth", 0) or 0)
                sir = params.get("interference_sir_db")
                tone = float(params.get(
                    "interference_tone_offset_subcarriers", 7.25,
                ))
                fading_mode = str(params.get("fading_mode", "static"))
                short_profile = (
                    "NLOS50" if str(params.get("profile", ""))
                    == "typical_office_nlos" else profile
                )
                fading_text = (
                    "Bell, packet sampled" if str(params.get("profile", "")) in ENV_PROFILES else
                    ("α not reported" if evolution is None else f"a={float(evolution):.2f}")
                    if fading_mode == "block_rayleigh" else "static"
                )
                evm_text = f"EVM {evm:.1f}%"
                if measured_evm is not None:
                    evm_text = f"EVM {evm:.1f}>{float(measured_evm):.2f}%"
                second_parts = [
                    f"{short_profile} {fading_text}",
                    f"{evm_text} | PA{ampm:.0f} M{memory}",
                ]
                if sir is not None:
                    second_parts.append(f"SIR{float(sir):.0f}dB")
                visible_text = first_line + "\n" + " | ".join(second_parts)
                full_text = (
                    f"LIVE {source} | seed {seed} | {snr_text}{packet_text} | "
                    f"{range_text} | {profile} | {fading_text} | "
                    f"EVM requested {evm:.1f}%"
                    + (
                        "" if measured_evm is None
                        else f", measured {float(measured_evm):.2f}%"
                    )
                    + f" | AM-PM {ampm:.1f} deg | memory {memory}"
                    + (
                        "" if sir is None else
                        f" | interferer {float(sir):.1f} dB SIR at {tone:+.2f} bins"
                    )
                )
                self._resp_range_label.setText(visible_text)
                self._resp_range_label.setToolTip(full_text)
            else:
                self._response_title.setText("Synthetic Response (48 Data Subcarriers)")
                suffix = (
                    " | " + ", ".join(parameter_parts)
                    if parameter_parts else ""
                )
                text = f"Measured range: {min_db:+.1f} to {max_db:+.1f} dB{suffix}"
                self._resp_range_label.setText(text)
                self._resp_range_label.setToolTip(text)
        else:
            self._response_title.setText("Synthetic Response (48 Data Subcarriers)")
            self._heat_bar.set_response([0.0] * 48)
            self._resp_range_label.setText("")

        tx_bandwidth_hz = snap.get("tx_bandwidth_hz")
        rx_bandwidth_hz = snap.get("rx_bandwidth_hz")
        bandwidth_parts = []
        if tx_bandwidth_hz is not None:
            bandwidth_parts.append(f"TX BW: {float(tx_bandwidth_hz) / 1e6:.1f} MHz")
        if rx_bandwidth_hz is not None:
            bandwidth_parts.append(f"RX BW: {float(rx_bandwidth_hz) / 1e6:.1f} MHz")
        self._bandwidth_label.setText("   ".join(bandwidth_parts))

    def _show_live_scan_parameters(self, params: dict) -> None:
        """Mirror acknowledged automatic-scan parameters without publishing."""
        widgets = (
            self._cfo_slider, self._multipath_slider, self._tau_slider,
            self._noise_slider, self._profile_combo, self._seed_spin,
            self._fading_combo, self._evolution_alpha_spin,
        )
        blockers = [QSignalBlocker(widget) for widget in widgets]
        try:
            self._cfo_slider.setValue(round(float(params.get("cfo", 0.0)) * 1000.0))
            self._multipath_slider.setValue(int(params.get("alpha_pct", 0) or 0))
            tau = int(params.get("tau", 4) or 4)
            self._tau_slider.setValue(
                _TAU_VALUES.index(tau) if tau in _TAU_VALUES else 1
            )
            target_snr = params.get("target_snr_db")
            noise_snr = params.get("noise_snr_db")
            displayed_snr = target_snr if target_snr is not None else noise_snr
            self._noise_slider.setValue(
                _NOISE_OFF_VALUE if displayed_snr is None
                else max(
                    _NOISE_MIN_DB,
                    min(_NOISE_MAX_DB, round(float(displayed_snr))),
                )
            )
            profile = str(params.get("profile", "off") or "off")
            nonlinear_evm = float(params.get("nonlinear_evm_pct", 0.0) or 0.0)
            interference_sir = params.get("interference_sir_db")
            display_profile = (
                "hard_nonlinear_interference"
                if profile == "typical_office_nlos"
                and (nonlinear_evm > 0.0 or interference_sir is not None)
                else profile
            )
            if (profile == "residential_los" and nonlinear_evm == 8.0
                    and interference_sir == 40.0):
                display_profile = "receiver_sweep"
            if display_profile == "off" and (
                    abs(float(params.get("cfo", 0.0))) > 0
                    or int(params.get("alpha_pct", 0)) > 0
                    or displayed_snr is not None or nonlinear_evm > 0
                    or interference_sir is not None):
                display_profile = "manual"
            profile_index = self._profile_combo.findData(display_profile)
            if profile_index >= 0:
                self._profile_combo.setCurrentIndex(profile_index)
            self._seed_spin.setValue(int(params.get("seed", 80211)))
            fading_mode = str(params.get("fading_mode", "static") or "static")
            fading_index = self._fading_combo.findData(fading_mode)
            if fading_index >= 0:
                self._fading_combo.setCurrentIndex(fading_index)
            # Physical-time TGn telemetry intentionally has no legacy alpha.
            evolution = params.get(
                "channel_evolution_alpha", DEFAULT_CHANNEL_EVOLUTION_ALPHA,
            )
            if profile not in ENV_PROFILES and evolution is not None:
                evolution = float(evolution)
                self._evolution_alpha_spin.setValue(evolution)
            self._refresh_parameter_display()

            # The preset labels are useful for manual operation but contain
            # fixed nominal values. Override them with this scan's telemetry.
            if target_snr is not None:
                self._noise_label.setText(f"Target {float(target_snr):.1f} dB")
            elif noise_snr is not None:
                self._noise_label.setText(f"AWGN {float(noise_snr):.1f} dB")
            self._seed_label.setText("Active scan seed")
            self._profile_label.setText(str(params.get("profile_label", profile)))
            if profile not in ENV_PROFILES:
                self._fading_label.setText(
                    "Per-packet H" if fading_mode == "block_rayleigh" else "Fixed H"
                )
                if evolution is None:
                    self._evolution_alpha_spin.setEnabled(False)
                    self._evolution_alpha_label.setText("Not reported")
                else:
                    self._evolution_alpha_label.setText(
                        f"{evolution:.2f} previous + {1.0 - evolution:.2f} innovation"
                    )
            active = []
            if fading_mode == "block_rayleigh":
                active.append("Block fading")
            if nonlinear_evm > 0.0:
                active.append(f"{nonlinear_evm:g}% nonlinear EVM")
            if interference_sir is not None:
                active.append(f"{float(interference_sir):g} dB-SIR interferer")
            if target_snr is not None:
                active.append(f"target LTF SNR {float(target_snr):.1f} dB")
            cfo = float(params.get("cfo", 0.0) or 0.0)
            if cfo:
                active.append(f"CFO {cfo:+.3f} \u0394f")
            compact_status = [f"CFO {cfo:+.3f} \u0394f"] if cfo else []
            if fading_mode == "block_rayleigh":
                compact_status.append("Block fading")
            if nonlinear_evm > 0.0:
                compact_status.append(f"EVM {nonlinear_evm:g}%")
            if interference_sir is not None:
                compact_status.append(f"SIR {float(interference_sir):g} dB")
            if target_snr is not None:
                compact_status.append(f"LTF SNR {float(target_snr):.1f} dB")
            self._status_label.setText(" | ".join(compact_status) or "All Off")
            self._status_label.setToolTip(" + ".join(active) or "All Off")
        finally:
            del blockers


    def _update_frequency_labels(self) -> None:
        center_freq_mhz = self._center_freq_hz / 1e6
        sc_spacing_mhz = 20.0 / 64.0  # 312.5 kHz for 20 MHz legacy OFDM
        bottom_freq = center_freq_mhz - 26 * sc_spacing_mhz
        top_freq = center_freq_mhz + 26 * sc_spacing_mhz
        self._freq_bottom_label.setText(f"{bottom_freq:.1f} MHz")
        self._freq_top_label.setText(f"{top_freq:.1f} MHz")
        self._on_param_changed()

    def set_controls_enabled(self, enabled: bool) -> None:
        """Enable/disable all controls (e.g. when session is not active)."""
        self._controls_enabled = bool(enabled)
        self._neighbors.set_controls_enabled(enabled)
        bypass = self._profile_combo.currentData() == "off"
        self._cfo_slider.setEnabled(enabled and not bypass)
        legacy_enabled = enabled and self._profile_combo.currentData() == "manual"
        self._multipath_slider.setEnabled(legacy_enabled)
        self._tau_slider.setEnabled(legacy_enabled)
        self._noise_slider.setEnabled(enabled and not bypass)
        self._profile_combo.setEnabled(enabled)
        self._seed_spin.setEnabled(enabled)
        profile_active = enabled and self._channel_profile != "off"
        self._fading_combo.setEnabled(
            profile_active and not self._hard_profile_selected
        )
        self._evolution_alpha_spin.setEnabled(
            profile_active
            and self._fading_mode == "block_rayleigh"
            and not self._hard_profile_selected
        )

    def refresh_ui_scale(self) -> None:
        scale = ui_scale()
        label_pt = max(6, role_pt("label") - 1)
        body_pt = max(6, role_pt("body") - 2)
        caption_pt = max(6, role_pt("caption") - 1)
        response_title_pt = max(5, body_pt - 1)
        response_caption_pt = max(5, caption_pt - 1)
        panel_height = max(104, int(round(110 * scale)))
        self.setMinimumHeight(panel_height)
        self.setMaximumHeight(panel_height)
        self._outer.setContentsMargins(9, 4, 9, 4)
        self._outer.setSpacing(max(6, int(round(9 * scale))))
        self._grid.setHorizontalSpacing(max(3, int(round(5 * scale))))
        self._grid.setVerticalSpacing(max(2, int(round(3 * scale))))
        self._status_header.setStyleSheet(
            f"font-size: {label_pt}pt; font-weight: bold; color: #6c757d; "
            "text-transform: uppercase; border: none;"
        )
        self._status_label.setStyleSheet(
            f"font-size: {body_pt}pt; font-weight: bold; "
            "color: #6c757d; border: none;"
        )
        title_style = (
            f"font-size: {body_pt}pt; font-weight: bold; "
            "color: #212529; border: none;"
        )
        value_style = (
            f"font-size: {body_pt}pt; color: #495057; border: none;"
        )
        self._title_style = title_style
        self._value_style = value_style
        for title in self._control_title_labels:
            title.setStyleSheet(title_style)
            title.setMinimumHeight(max(10, int(round(12 * scale))))
        for value in self._control_value_labels:
            value.setStyleSheet(value_style)
            value.setMinimumHeight(max(10, int(round(12 * scale))))
        self._response_title.setStyleSheet(
            f"font-size: {response_title_pt}pt; font-weight: bold; "
            "color: #212529; border: none;"
        )
        self._response_title.setMinimumHeight(max(10, int(round(12 * scale))))
        self._status_header.setMinimumHeight(max(10, int(round(12 * scale))))
        self._status_label.setMinimumHeight(max(10, int(round(12 * scale))))
        caption_style = (
            f"font-size: {response_caption_pt}pt; "
            "color: #6c757d; border: none;"
        )
        self._bandwidth_label.setStyleSheet(
            f"font-size: {response_caption_pt}pt; "
            "color: #495057; border: none;"
        )
        self._resp_range_label.setStyleSheet(caption_style)
        caption_height = max(18, int(round(22 * scale)))
        self._resp_range_label.setMinimumHeight(caption_height)
        self._resp_range_label.setMaximumHeight(caption_height)
        self._freq_bottom_label.setStyleSheet(caption_style)
        self._freq_top_label.setStyleSheet(caption_style)
        self._freq_bottom_label.setMinimumHeight(max(9, int(round(11 * scale))))
        self._freq_top_label.setMinimumHeight(max(9, int(round(11 * scale))))
        input_height = max(19, int(round(21 * scale)))
        input_style = (
            f"font-size: {body_pt}pt; padding: 1px 4px; "
            "border: 1px solid #dde1e6; border-radius: 3px;"
        )
        for input_widget in (
            self._profile_combo,
            self._seed_spin,
            self._fading_combo,
            self._evolution_alpha_spin,
        ):
            input_widget.setStyleSheet(input_style)
            input_widget.setMinimumHeight(input_height)
            input_widget.setMaximumHeight(input_height)
        for slider, width in (
            (self._cfo_slider, 90),
            (self._multipath_slider, 90),
            (self._tau_slider, 70),
            (self._noise_slider, 90),
        ):
            slider.setMinimumWidth(max(56, int(round(width * scale))))
        self._heat_bar.setMinimumHeight(max(18, int(round(21 * scale))))
        self._heat_bar.setMaximumHeight(max(22, int(round(26 * scale))))


_SLIDER_STYLE = """
    QSlider { border: none; }
    QSlider::groove:horizontal {
        height: 6px;
        background: #dde1e6;
        border-radius: 3px;
    }
    QSlider::handle:horizontal {
        width: 14px;
        height: 14px;
        margin: -5px 0;
        background: #e67e22;
        border: 2px solid #d35400;
        border-radius: 8px;
    }
    QSlider::handle:horizontal:hover {
        background: #d35400;
    }
    QSlider::handle:horizontal:disabled {
        background: #adb5bd;
        border-color: #95a0aa;
    }
    QSlider::sub-page:horizontal {
        background: #e67e22;
        border-radius: 3px;
    }
"""
