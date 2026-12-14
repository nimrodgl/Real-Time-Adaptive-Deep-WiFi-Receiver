"""Select a portion of the current GUI channel's SNR sweep."""
from PyQt5.QtWidgets import (
    QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QLabel, QSpinBox,
)


from backend.synthetic_scan_settings import scan_defaults, SCAN_MAX_SNR_DB


class SyntheticScanDialog(QDialog):
    def __init__(self, channel, parent=None, modulation=""):
        super().__init__(parent)
        self.setWindowTitle("Synthetic noise scan — current modulation")
        self.resize(600, 340)
        layout = QFormLayout(self)
        cfo = float(channel.get("cfo", 0.0))
        summary = QLabel(
            f"Channel: {channel['channel_profile']} | Seed: {channel['channel_seed']}\n"
            f"CFO: {cfo:+.3f} \u0394f | Fading: {channel.get('fading_mode', 'static')} | "
            f"Multipath: {channel.get('alpha_pct', 0):g}%\n"
            f"EVM: {channel['nonlinear_evm_pct']:g}% | "
            f"AM/PM: {channel['nonlinear_ampm_deg']:g}° | "
            f"Memory: {channel['nonlinear_memory_depth']}\n"
            f"Channel α: {channel['channel_evolution_alpha']:g} | "
            f"Interference SIR: {channel['interference_sir_db']} dB"
        )
        summary.setWordWrap(True)
        summary.setMaximumWidth(560)
        self._channel_summary = summary
        layout.addRow(summary)
        self._cfo_warning = QLabel(
            "Nonzero residual CFO is active. It can limit measured LTF SNR, "
            "make the scan target unreachable, and cause packet errors. "
            "Set CFO to 0 for a baseline scan; retain it for a CFO stress test."
        )
        self._cfo_warning.setWordWrap(True)
        self._cfo_warning.setMaximumWidth(560)
        self._cfo_warning.setStyleSheet("color: #a65c00; font-weight: bold;")
        self._cfo_warning.setVisible(abs(cfo) > 0.0)
        layout.addRow(self._cfo_warning)
        self.start = QDoubleSpinBox()
        self.end = QDoubleSpinBox()
        for spin in (self.start, self.end):
            spin.setRange(-1, SCAN_MAX_SNR_DB)
            spin.setDecimals(2)
            spin.setSingleStep(0.5)
            spin.setSuffix(" dB")
        defaults = scan_defaults(modulation)
        self.start.setValue(defaults["start_snr_db"])
        self.end.setValue(defaults["end_snr_db"])
        self.samples = QSpinBox()
        self.samples.setRange(1, 10000)
        self.samples.setValue(defaults["sample_count"])
        self.points = QSpinBox()
        self.points.setRange(0, 10000)
        self.points.setSpecialValueText("No point limit")
        self.points.setValue(defaults["max_points"])
        layout.addRow("Start SNR", self.start)
        layout.addRow("Lowest SNR", self.end)
        layout.addRow("Packets per point", self.samples)
        layout.addRow("Maximum points", self.points)
        hint = QLabel("Scans vary AWGN using the settings above and the current receiver and TX rate. SNR steps follow the sweep's BLER rule.")
        hint.setWordWrap(True)
        hint.setMaximumWidth(560)
        layout.addRow(hint)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._accept_range)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

    def _accept_range(self):
        if self.end.value() > self.start.value():
            self.end.setFocus()
            return
        self.accept()

    def settings(self):
        return dict(start_snr_db=self.start.value(), end_snr_db=self.end.value(),
                    sample_count=self.samples.value(), max_points=self.points.value())
