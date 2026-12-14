"""
BER-per-frame scatter chart — synchronized dual-trace display with BER vs SNR plot.

Uses pyqtgraph for real-time scatter plotting.
Left: LS and AI BER over time.
Center: BER vs SNR curve on a logarithmic BER axis.
Right: LS and AI post-FEC BLER vs LTF SNR.

Click a dot to request constellation capture for that packet.
Hover shows packet index + BER values on the time plot, and SNR/BER values
on the BER-vs-SNR plot.
"""

import math

from gui.plotting import pg
from PyQt5.QtCore import Qt, QEvent, pyqtSignal
from PyQt5.QtWidgets import (
    QCheckBox, QGridLayout, QHBoxLayout, QVBoxLayout, QFrame, QLabel, QToolTip,
)

from gui.scale import fs, pt as role_pt
from gui.snr import SNR_AXIS_LABEL, SNR_CONVENTION_TOOLTIP, snr_hover_lines, corrected_scan_view

# Sliding window: chart grows up to this many paired frames, then slides.
_WINDOW_MAX = 50

# Series colours — single source of truth for markers and legend text.
_CLASSICAL_COLOR = "#3498db"
_AI_COLOR = "#e74c3c"
_ORIGINAL_CNN_COLOR = "#d18b00"
_EVIDENCE_COLOR = "#138a4b"
_BONG_LS_DELTA_COLOR = "#087f5b"
_BONG_CNN_DELTA_COLOR = "#006d77"
_RECEIVER_SERIES_COLORS = (
    _CLASSICAL_COLOR,
    _ORIGINAL_CNN_COLOR,
    _AI_COLOR,
)
_SNR_AVG_WINDOW = 20
_SCAN_DISPLAY_POINTS = 80
_LOG_BER_FLOOR = 1e-6
_LOG_BLER_FLOOR = 1e-6
_BLER_WORKING_MAX = .10
_LOG_BER_CEIL = 0.5
_GRID_PEN = pg.mkPen("#c2c9d1", width=1)
_AXIS_PEN = pg.mkPen("#7f8c98", width=1)


def _color_receiver_legend(legend) -> None:
    """Apply the shared LS/CNN/BONG palette to every legend row."""
    for index, (_sample, label) in enumerate(legend.items):
        label.setAttr(
            "color",
            _RECEIVER_SERIES_COLORS[index % len(_RECEIVER_SERIES_COLORS)],
        )
        # LabelItem applies changed attributes when its HTML is regenerated.
        label.setText(label.text)


def _clean_y_ceil(value: float) -> float:
    """Round *value* up to a clean readable tick, capped at 0.5.

    0.5 is the hard ceiling: it is the worst meaningful BER (random guess
    for BPSK), and without a cap, a single divergent outlier would stretch
    the axis into uselessness now that the outlier filter is gone.
    """
    return 0.5


class _BerDecadeAxis(pg.AxisItem):
    """Log axis whose major labels are written explicitly as BER decades."""

    _SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")



class _LogBlerCurve(pg.PlotDataItem):
    """Keep zero observations visible at the display floor on a log axis."""

    def setData(self, *args, **kwargs):
        if len(args) == 2:
            args = (args[0], [max(float(y), _LOG_BLER_FLOOR) for y in args[1]])
        elif 'y' in kwargs:
            kwargs['y'] = [max(float(y), _LOG_BLER_FLOOR) for y in kwargs['y']]
        return super().setData(*args, **kwargs)


class BerChart(QFrame):
    """Live BER chart with linear time-series BER and log BER-vs-SNR."""

    # Emitted when user clicks a BER dot; carries (packet_id, display_index).
    packet_clicked = pyqtSignal(int, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._cnn_comparison_label = "CNN-SGD"
        self._ai_label = "CNN-BONG"
        self._packet_legend_sizes = (None, None)
        self.setStyleSheet(
            "QFrame { background: white; border: 1px solid #dde1e6; border-radius: 8px; }"
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(2)

        self._subtitle = QLabel("After equalization, before decoding")
        self._subtitle.setStyleSheet(f"{fs('label')}; color: #6c757d; border: none;")

        self._avg_label = QLabel("")
        self._avg_label.setStyleSheet(f"{fs('body')}; color: #495057; border: none;")
        self._avg_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

        self._all_graphs_checkbox = QCheckBox("Show all 4 graphs")
        self._all_graphs_checkbox.setChecked(False)
        self._all_graphs_checkbox.setToolTip(
            "Show the packet BER history and LTF SNR graphs in addition "
            "to the two SNR scan graphs."
        )
        self._all_graphs_checkbox.setStyleSheet(
            f"{fs('body')}; color: #245b9e; border: none; font-weight: 600;"
        )

        info_layout = QHBoxLayout()
        info_layout.setContentsMargins(2, 0, 2, 0)
        info_layout.setSpacing(8)
        info_layout.addWidget(self._subtitle)
        info_layout.addWidget(self._avg_label, stretch=1)
        info_layout.addWidget(self._all_graphs_checkbox)
        layout.addLayout(info_layout)

        self._scan_curve_note = QLabel("")
        self._scan_curve_note.setStyleSheet(
            f"{fs('label')}; color: #5b6470; border: none;"
        )
        self._scan_curve_note.setVisible(False)
        layout.addWidget(self._scan_curve_note)

        # Four equal-size plots use a 2x2 grid to preserve readable axes.
        plots_layout = QGridLayout()
        self._plots_layout = plots_layout
        plots_layout.setContentsMargins(0, 0, 0, 0)
        plots_layout.setHorizontalSpacing(4)
        plots_layout.setVerticalSpacing(4)

        # Left plot: Time series BER
        self._time_plot_widget = pg.PlotWidget()
        self._time_plot_widget.setBackground("w")
        self._time_plot_widget.setLabel("left", "Post-Viterbi BER")
        self._time_plot_widget.setLabel("bottom", "Packet Index")
        self._time_plot_widget.showGrid(x=True, y=True, alpha=0.35)
        self._time_plot_widget.setStyleSheet("border: none;")
        self._time_plot_widget.enableAutoRange(axis="x", enable=False)
        self._time_plot_widget.setTitle("Post-Viterbi BER over Time")
        self._time_plot_widget.getAxis("left").setPen(_AXIS_PEN)
        self._time_plot_widget.getAxis("bottom").setPen(_AXIS_PEN)
        self._time_plot_widget.getAxis("left").setTextPen(_AXIS_PEN)
        self._time_plot_widget.getAxis("bottom").setTextPen(_AXIS_PEN)
        self._time_plot_widget.getPlotItem().getAxis("left").gridPen = _GRID_PEN
        self._time_plot_widget.getPlotItem().getAxis("bottom").gridPen = _GRID_PEN
        plots_layout.addWidget(self._time_plot_widget, 0, 0)

        # Right plot: BER vs SNR
        self._snr_plot_widget = pg.PlotWidget(
            axisItems={"left": _BerDecadeAxis(orientation="left")}
        )
        self._snr_plot_widget.setBackground("w")
        self._snr_plot_widget.setToolTip(SNR_CONVENTION_TOOLTIP)
        self._snr_plot_widget.setLabel("left", "Pre-Viterbi BER")
        self._snr_plot_widget.setLabel("bottom", SNR_AXIS_LABEL)
        self._snr_plot_widget.showGrid(x=True, y=True, alpha=0.35)
        self._snr_plot_widget.setStyleSheet("border: none;")
        self._snr_plot_widget.setTitle("Pre-Viterbi BER vs LTF SNR")
        # A true base-10 log axis labels the BER decades as 10^-1, 10^-2, ...
        self._snr_plot_widget.setLogMode(x=False, y=True)
        # The superscript decade ticks need more room than pyqtgraph's
        # automatic axis width. Otherwise they overlap the vertical BER label
        # in the BPSK, QPSK, and 16-QAM scan captures.
        self._snr_plot_widget.getAxis("left").setWidth(90)
        self._snr_plot_widget.getAxis("left").setPen(_AXIS_PEN)
        self._snr_plot_widget.getAxis("bottom").setPen(_AXIS_PEN)
        self._snr_plot_widget.getAxis("left").setTextPen(_AXIS_PEN)
        self._snr_plot_widget.getAxis("bottom").setTextPen(_AXIS_PEN)
        self._snr_plot_widget.getPlotItem().getAxis("left").gridPen = _GRID_PEN
        self._snr_plot_widget.getPlotItem().getAxis("bottom").gridPen = _GRID_PEN
        plots_layout.addWidget(self._snr_plot_widget, 0, 1)

        self._bler_plot_widget = pg.PlotWidget(
            axisItems={"left": _BerDecadeAxis(orientation="left")}
        )
        self._bler_plot_widget.setBackground("w")
        self._bler_plot_widget.setToolTip(SNR_CONVENTION_TOOLTIP)
        self._bler_plot_widget.setLabel("left", "BLER")
        self._bler_plot_widget.setLabel("bottom", SNR_AXIS_LABEL)
        self._bler_plot_widget.showGrid(x=True, y=True, alpha=0.35)
        self._bler_plot_widget.setStyleSheet("border: none;")
        self._bler_plot_widget.setTitle("BLER vs LTF SNR")
        self._bler_plot_widget.setLogMode(x=False, y=True)
        self._bler_plot_widget.getAxis("left").setWidth(90)
        self._bler_plot_widget.setToolTip(
            SNR_CONVENTION_TOOLTIP + "\nZero observed errors are displayed at 1e-6; actual values remain zero."
        )
        self._bler_plot_widget.getAxis("left").setPen(_AXIS_PEN)
        self._bler_plot_widget.getAxis("bottom").setPen(_AXIS_PEN)
        self._bler_plot_widget.getAxis("left").setTextPen(_AXIS_PEN)
        self._bler_plot_widget.getAxis("bottom").setTextPen(_AXIS_PEN)
        self._bler_plot_widget.getPlotItem().getAxis("left").gridPen = _GRID_PEN
        self._bler_plot_widget.getPlotItem().getAxis("bottom").gridPen = _GRID_PEN
        self._bler_plot_widget.setYRange(math.log10(_LOG_BLER_FLOOR), 0.0, padding=0)
        self._bler_plot_widget.enableAutoRange(axis="x", enable=False)
        self._bler_safe_region = pg.LinearRegionItem(
            values=(math.log10(_LOG_BLER_FLOOR), math.log10(_BLER_WORKING_MAX)),
            orientation="horizontal",
            movable=False,
            brush=pg.mkBrush(19, 138, 75, 28),
            pen=pg.mkPen(None),
        )
        self._bler_safe_region.setZValue(-20)
        self._bler_plot_widget.addItem(self._bler_safe_region)
        self._bler_limit_line = pg.InfiniteLine(
            pos=math.log10(_BLER_WORKING_MAX),
            angle=0,
            movable=False,
            pen=pg.mkPen(_EVIDENCE_COLOR, width=1, style=Qt.DashLine),
        )
        self._bler_plot_widget.addItem(self._bler_limit_line)
        plots_layout.addWidget(self._bler_plot_widget, 1, 1)

        self._ltf_snr_plot_widget = pg.PlotWidget()
        self._ltf_snr_plot_widget.setBackground("w")
        self._ltf_snr_plot_widget.setLabel("left", "Pre-Viterbi BER")
        self._ltf_snr_plot_widget.setLabel("bottom", SNR_AXIS_LABEL)
        self._ltf_snr_plot_widget.showGrid(x=True, y=True, alpha=0.35)
        self._ltf_snr_plot_widget.setStyleSheet("border: none;")
        self._ltf_snr_plot_widget.setTitle("LTF-only BER vs LTF SNR")
        self._ltf_snr_plot_widget.setToolTip(SNR_CONVENTION_TOOLTIP)
        self._ltf_snr_plot_widget.getAxis("left").setPen(_AXIS_PEN)
        self._ltf_snr_plot_widget.getAxis("bottom").setPen(_AXIS_PEN)
        self._ltf_snr_plot_widget.getAxis("left").setTextPen(_AXIS_PEN)
        self._ltf_snr_plot_widget.getAxis("bottom").setTextPen(_AXIS_PEN)
        self._ltf_snr_plot_widget.getPlotItem().getAxis("left").gridPen = _GRID_PEN
        self._ltf_snr_plot_widget.getPlotItem().getAxis("bottom").gridPen = _GRID_PEN
        self._ltf_snr_plot_widget.setLogMode(x=False, y=True)
        self._ltf_snr_plot_widget.setYRange(math.log10(_LOG_BER_FLOOR), math.log10(_LOG_BER_CEIL))
        plots_layout.addWidget(self._ltf_snr_plot_widget, 1, 0)
        plots_layout.setRowStretch(0, 1)
        plots_layout.setRowStretch(1, 1)
        plots_layout.setColumnStretch(0, 1)
        plots_layout.setColumnStretch(1, 1)

        layout.addLayout(plots_layout, stretch=1)
        self._all_graphs_checkbox.toggled.connect(self._set_all_graphs_visible)
        self._set_all_graphs_visible(False)

        pg.setConfigOptions(antialias=True, background="w", foreground="#212529")

        # Default visible Y range: 0 to 0.5 for both
        self._y_max: float = 0.5
        self._time_plot_widget.setYRange(0, self._y_max)
        self._snr_plot_widget.setYRange(
            math.log10(_LOG_BER_FLOOR), math.log10(_LOG_BER_CEIL)
        )
        self._snr_plot_widget.enableAutoRange(axis="x", enable=True)
        self._snr_plot_widget.enableAutoRange(axis="y", enable=False)

        # Time series scatters
        self._classical_scatter = pg.ScatterPlotItem(
            size=9, symbol="x",
            pen=pg.mkPen(_CLASSICAL_COLOR, width=2), brush=pg.mkBrush(None),
        )
        self._time_plot_widget.addItem(self._classical_scatter)

        self._ai_scatter = pg.ScatterPlotItem(
            size=7,
            pen=pg.mkPen(_AI_COLOR, width=1), brush=pg.mkBrush(_AI_COLOR),
        )
        self._time_plot_widget.addItem(self._ai_scatter)
        self._original_cnn_scatter = pg.ScatterPlotItem(
            size=8, symbol="t",
            pen=pg.mkPen(_ORIGINAL_CNN_COLOR, width=2),
            brush=pg.mkBrush(None),
        )
        self._time_plot_widget.addItem(self._original_cnn_scatter)

        # SNR curves
        self._classical_snr_scatter = pg.PlotDataItem(
            pen=pg.mkPen(_CLASSICAL_COLOR, width=2),
            symbol="x",
            symbolSize=9,
            symbolPen=pg.mkPen(_CLASSICAL_COLOR, width=2),
            symbolBrush=None,
        )
        self._snr_plot_widget.addItem(self._classical_snr_scatter)

        self._ai_snr_scatter = pg.PlotDataItem(
            pen=pg.mkPen(_AI_COLOR, width=2),
            symbol="o",
            symbolSize=7,
            symbolPen=pg.mkPen(_AI_COLOR, width=1),
            symbolBrush=pg.mkBrush(_AI_COLOR),
        )
        self._snr_plot_widget.addItem(self._ai_snr_scatter)
        self._original_cnn_snr_scatter = pg.PlotDataItem(
            pen=pg.mkPen(_ORIGINAL_CNN_COLOR, width=2, style=Qt.DashLine),
            symbol="t", symbolSize=8,
            symbolPen=pg.mkPen(_ORIGINAL_CNN_COLOR, width=2),
            symbolBrush=None,
        )
        self._snr_plot_widget.addItem(self._original_cnn_snr_scatter)
        self._classical_snr_long_curve = pg.PlotDataItem(
            pen=pg.mkPen(_CLASSICAL_COLOR, width=2, style=Qt.DashLine),
            symbol="x", symbolSize=9,
            symbolPen=pg.mkPen(_CLASSICAL_COLOR, width=2),
        )
        self._ai_snr_long_curve = pg.PlotDataItem(
            pen=pg.mkPen(_AI_COLOR, width=2, style=Qt.DashLine),
            symbol="o", symbolSize=7,
            symbolPen=pg.mkPen(_AI_COLOR, width=1),
            symbolBrush=None,
        )
        self._original_cnn_snr_long_curve = pg.PlotDataItem(
            pen=pg.mkPen(_ORIGINAL_CNN_COLOR, width=2, style=Qt.DashLine),
            symbol="t", symbolSize=8,
            symbolPen=pg.mkPen(_ORIGINAL_CNN_COLOR, width=2),
            symbolBrush=None,
        )
        for curve in (
            self._classical_snr_long_curve,
            self._ai_snr_long_curve,
            self._original_cnn_snr_long_curve,
        ):
            self._snr_plot_widget.addItem(curve)
        self._dominance_ber_scatter = pg.ScatterPlotItem(
            size=15,
            symbol="star",
            pen=pg.mkPen("#075c31", width=2),
            brush=pg.mkBrush(_EVIDENCE_COLOR),
        )
        self._dominance_ber_scatter.setZValue(20)
        self._snr_plot_widget.addItem(self._dominance_ber_scatter)

        self._classical_bler_curve = _LogBlerCurve(
            pen=pg.mkPen(_CLASSICAL_COLOR, width=2),
            symbol="x", symbolSize=7,
            symbolPen=pg.mkPen(_CLASSICAL_COLOR, width=2),
        )
        self._bler_plot_widget.addItem(self._classical_bler_curve)
        self._ai_bler_curve = _LogBlerCurve(
            pen=pg.mkPen(_AI_COLOR, width=2),
            symbol="o", symbolSize=8,
            symbolPen=pg.mkPen(_AI_COLOR, width=1),
            symbolBrush=pg.mkBrush(_AI_COLOR),
        )
        self._ai_bler_curve.setZValue(4)
        self._bler_plot_widget.addItem(self._ai_bler_curve)
        self._original_cnn_bler_curve = _LogBlerCurve(
            pen=pg.mkPen(_ORIGINAL_CNN_COLOR, width=2, style=Qt.DashLine),
            symbol="t", symbolSize=12,
            symbolPen=pg.mkPen(_ORIGINAL_CNN_COLOR, width=2),
            symbolBrush=pg.mkBrush(None),
        )
        self._original_cnn_bler_curve.setZValue(5)
        self._bler_plot_widget.addItem(self._original_cnn_bler_curve)
        self._classical_bler_long_curve = _LogBlerCurve(
            pen=pg.mkPen(_CLASSICAL_COLOR, width=2, style=Qt.DashLine),
            symbol="x", symbolSize=7,
            symbolPen=pg.mkPen(_CLASSICAL_COLOR, width=2),
        )
        self._ai_bler_long_curve = _LogBlerCurve(
            pen=pg.mkPen(_AI_COLOR, width=2, style=Qt.DashLine),
            symbol="o", symbolSize=8,
            symbolPen=pg.mkPen(_AI_COLOR, width=1),
            symbolBrush=pg.mkBrush(_AI_COLOR),
        )
        self._ai_bler_long_curve.setZValue(4)
        self._original_cnn_bler_long_curve = _LogBlerCurve(
            pen=pg.mkPen(_ORIGINAL_CNN_COLOR, width=2, style=Qt.DashLine),
            symbol="t", symbolSize=12,
            symbolPen=pg.mkPen(_ORIGINAL_CNN_COLOR, width=2),
            symbolBrush=pg.mkBrush(None),
        )
        self._original_cnn_bler_long_curve.setZValue(5)
        for curve in (
            self._classical_bler_long_curve,
            self._ai_bler_long_curve,
            self._original_cnn_bler_long_curve,
        ):
            self._bler_plot_widget.addItem(curve)
        self._ai_bler_upper_curve = _LogBlerCurve(
            pen=pg.mkPen(_AI_COLOR, width=1, style=Qt.DotLine),
        )
        # Retain the confidence-bound data object for evidence/diagnostics,
        # but do not draw its faint dotted curve on the presentation graph.
        self._bong_ls_bler_delta_curve = pg.PlotDataItem(
            pen=pg.mkPen(_BONG_LS_DELTA_COLOR, width=2),
        )
        self._bong_cnn_bler_delta_curve = pg.PlotDataItem(
            pen=pg.mkPen(
                _BONG_CNN_DELTA_COLOR, width=2, style=Qt.DashLine,
            ),
        )
        self._dominance_bler_scatter = pg.ScatterPlotItem(
            size=15,
            symbol="star",
            pen=pg.mkPen("#075c31", width=2),
            brush=pg.mkBrush(_EVIDENCE_COLOR),
        )
        self._dominance_bler_scatter.setZValue(20)
        # Retain evidence coordinates for diagnostics without drawing star
        # overlays on the presentation BLER graph.

        self._ltf_snr_curve = pg.PlotDataItem(
            pen=pg.mkPen(_EVIDENCE_COLOR, width=2), symbol="o", symbolSize=4,
        )
        self._ltf_snr_plot_widget.addItem(self._ltf_snr_curve)

        # Legend on time plot
        legend = self._time_plot_widget.addLegend(
            offset=(-10, 10), labelTextSize=f"{role_pt('body')}pt",
        )
        legend.setBrush(pg.mkBrush(255, 255, 255, 235))
        legend.setPen(pg.mkPen("#dde1e6"))
        legend.addItem(self._classical_scatter, "LS-MMSE")
        legend.addItem(self._original_cnn_scatter, "CNN-SGD")
        legend.addItem(self._ai_scatter, "CNN-BONG")
        self._time_primary_legend_labels = [
            legend.items[index][1] for index in range(3)
        ]
        _color_receiver_legend(legend)

        # Legend on SNR plot
        snr_legend = self._snr_plot_widget.addLegend(
            offset=(-10, 10), labelTextSize=f"{role_pt('body')}pt",
        )
        snr_legend.setBrush(pg.mkBrush(255, 255, 255, 235))
        snr_legend.setPen(pg.mkPen("#dde1e6"))
        snr_legend.addItem(self._classical_snr_scatter, "LS-MMSE")
        snr_legend.addItem(self._original_cnn_snr_scatter, "CNN-SGD")
        snr_legend.addItem(self._ai_snr_scatter, "CNN-BONG")
        snr_legend.addItem(self._classical_snr_long_curve, "LS-MMSE long")
        snr_legend.addItem(self._original_cnn_snr_long_curve, "CNN long")
        snr_legend.addItem(self._ai_snr_long_curve, "CNN-BONG long")
        self._snr_primary_legend_labels = [
            snr_legend.items[index][1] for index in range(3)
        ]
        self._snr_long_legend_items = list(snr_legend.items[3:6])
        _color_receiver_legend(snr_legend)

        bler_legend = self._bler_plot_widget.addLegend(
            offset=(-10, 10), labelTextSize=f"{role_pt('body')}pt",
        )
        bler_legend.setBrush(pg.mkBrush(255, 255, 255, 235))
        bler_legend.setPen(pg.mkPen("#dde1e6"))
        bler_legend.addItem(self._classical_bler_curve, "LS-MMSE")
        bler_legend.addItem(self._original_cnn_bler_curve, "CNN-SGD")
        bler_legend.addItem(self._ai_bler_curve, "CNN-BONG")
        bler_legend.addItem(self._classical_bler_long_curve, "LS-MMSE long")
        bler_legend.addItem(self._original_cnn_bler_long_curve, "CNN long")
        bler_legend.addItem(self._ai_bler_long_curve, "CNN-BONG long")
        self._bler_primary_legend_labels = [
            bler_legend.items[index][1] for index in range(3)
        ]
        self._bler_long_legend_items = list(bler_legend.items[3:6])
        _color_receiver_legend(bler_legend)

        ltf_snr_legend = self._ltf_snr_plot_widget.addLegend(
            offset=(-10, 10), labelTextSize=f"{role_pt('body')}pt",
        )
        ltf_snr_legend.setBrush(pg.mkBrush(255, 255, 255, 235))
        ltf_snr_legend.setPen(pg.mkPen("#dde1e6"))
        ltf_snr_legend.addItem(self._ltf_snr_curve, "LTF-only equalization")

        # Packet-ID lookup for hover/click (parallel to scatter data)
        self._window_packet_ids: list = []  # packet_id per window position
        self._window_xs: list = []
        self._window_c_ys: list = []
        self._window_a_ys: list = []
        self._window_o_ys: list = []
        self._snr_xs: list = []
        self._snr_c_ys: list = []
        self._snr_a_ys: list = []
        self._snr_o_ys: list = []
        self._bler_xs: list = []
        self._bler_c_ys: list = []
        self._bler_a_ys: list = []
        self._bler_o_ys: list = []
        self._bler_bong_ls_delta_ys: list = []
        self._bler_bong_cnn_delta_ys: list = []
        self._bler_upper_xs: list = []
        self._bler_upper_ys: list = []
        self._bler_packet_size_by_snr: dict = {}
        self._ltf_snr_ys: list = []
        self._ltf_snr_xs: list = []
        self._set_packet_size_legend_mode(None, None)

        # Click handler for time series scatter traces
        self._classical_scatter.sigClicked.connect(self._on_scatter_clicked)
        self._ai_scatter.sigClicked.connect(self._on_scatter_clicked)
        self._original_cnn_scatter.sigClicked.connect(self._on_scatter_clicked)

        # Hover tooltip via mouse-move on the time plot scene
        self._time_plot_widget.scene().sigMouseMoved.connect(self._on_mouse_moved)
        self._snr_plot_widget.scene().sigMouseMoved.connect(self._on_snr_mouse_moved)
        self._bler_plot_widget.scene().sigMouseMoved.connect(
            self._on_bler_mouse_moved
        )
        self._ltf_snr_plot_widget.scene().sigMouseMoved.connect(
            self._on_ltf_snr_mouse_moved
        )
        # Delayed native widget/graphics help tips can overwrite the explicit
        # point tooltip shown by our mouse handlers. Keep one tooltip owner.
        self._point_tooltip_viewports = tuple(plot.viewport() for plot in (
            self._time_plot_widget,self._snr_plot_widget,
            self._bler_plot_widget,self._ltf_snr_plot_widget))
        for viewport in self._point_tooltip_viewports:
            viewport.installEventFilter(self)
        self.refresh_ui_scale()

    def eventFilter(self, watched, event):
        if (event.type() == QEvent.ToolTip and
                watched in getattr(self, '_point_tooltip_viewports', ())):
            event.accept()
            return True
        return super().eventFilter(watched,event)

    _SUBTITLE_NORMAL = "After equalization, before decoding"

    def _set_all_graphs_visible(self, show_all: bool) -> None:
        """Switch between the focused two-graph and diagnostic four-graph views."""
        plots = (
            self._time_plot_widget,
            self._snr_plot_widget,
            self._ltf_snr_plot_widget,
            self._bler_plot_widget,
        )
        for plot in plots:
            self._plots_layout.removeWidget(plot)

        if show_all:
            self._plots_layout.addWidget(self._time_plot_widget, 0, 0)
            self._plots_layout.addWidget(self._snr_plot_widget, 0, 1)
            self._plots_layout.addWidget(self._ltf_snr_plot_widget, 1, 0)
            self._plots_layout.addWidget(self._bler_plot_widget, 1, 1)
            self._plots_layout.setRowStretch(0, 1)
            self._plots_layout.setRowStretch(1, 1)
        else:
            # The default view prioritizes the two scan results and lets them
            # use the complete graph height: BLER left, pre-Viterbi BER right.
            self._plots_layout.addWidget(self._bler_plot_widget, 0, 0)
            self._plots_layout.addWidget(self._snr_plot_widget, 0, 1)
            self._plots_layout.setRowStretch(0, 1)
            self._plots_layout.setRowStretch(1, 0)

        self._time_plot_widget.setVisible(bool(show_all))
        self._ltf_snr_plot_widget.setVisible(bool(show_all))
        self._snr_plot_widget.setVisible(True)
        self._bler_plot_widget.setVisible(True)

    def _clear_long_packet_curves(self) -> None:
        """Clear scan-only long-packet overlays on both SNR plots."""
        for curve in (
            self._classical_snr_long_curve,
            self._ai_snr_long_curve,
            self._original_cnn_snr_long_curve,
            self._classical_bler_long_curve,
            self._ai_bler_long_curve,
            self._original_cnn_bler_long_curve,
        ):
            curve.setData([], [])

    def _set_packet_size_legend_mode(self, short_size, long_size) -> None:
        """Label scan curves for the longest PSDU while retaining full evidence."""
        self._packet_legend_sizes = (short_size, long_size)
        split = short_size is not None and long_size is not None
        self._scan_curve_note.setVisible(split)
        primary_names = (
            (
                f"LS-MMSE long ({int(long_size)} B)",
                f"{self._cnn_comparison_label} long ({int(long_size)} B)",
                f"{self._ai_label} long ({int(long_size)} B)",
            )
            if split
            else ("LS-MMSE", self._cnn_comparison_label, self._ai_label)
        )
        long_names = ("", "", "")
        for labels in (
            self._snr_primary_legend_labels,
            self._bler_primary_legend_labels,
        ):
            for label, name in zip(labels, primary_names):
                label.setText(name)
        for items in (
            self._snr_long_legend_items,
            self._bler_long_legend_items,
        ):
            for (sample, label), name in zip(items, long_names):
                sample.setVisible(False)
                label.setVisible(False)
                label.setText(name)

    @staticmethod
    def _packet_size_scan_points(snr_values, breakdowns, metric_suffix):
        """Return sorted short/long LS, BONG and CNN scan series."""
        sizes = sorted({
            int(size)
            for breakdown in breakdowns
            for size in (breakdown or {})
        })
        if len(sizes) < 2:
            return None
        selected = (sizes[0], sizes[-1])
        result = {}
        for role, frame_bytes in zip(("short", "long"), selected):
            points = []
            for snr, breakdown in zip(snr_values, breakdowns):
                values = (breakdown or {}).get(
                    str(frame_bytes), (breakdown or {}).get(frame_bytes)
                )
                if not values:
                    continue
                required = (
                    f"classical_{metric_suffix}",
                    f"ai_{metric_suffix}",
                    f"original_cnn_{metric_suffix}",
                )
                if not all(key in values for key in required):
                    continue
                points.append((
                    float(snr),
                    float(values[required[0]]),
                    float(values[required[1]]),
                    float(values[required[2]]),
                ))
            points.sort(key=lambda point: point[0])
            result[role] = points
        return selected, result

    def _update_ber_packet_size_curves(self, snr_values, breakdowns) -> bool:
        split = self._packet_size_scan_points(snr_values, breakdowns, "ber")
        if split is None:
            return False
        (short_size, long_size), series = split
        long = series["long"]
        if not long:
            return False
        long_x = [point[0] for point in long]
        self._classical_snr_scatter.setData(
            long_x, [self._ber_for_log_plot(point[1]) for point in long]
        )
        self._ai_snr_scatter.setData(
            long_x, [self._ber_for_log_plot(point[2]) for point in long]
        )
        self._original_cnn_snr_scatter.setData(
            long_x, [self._ber_for_log_plot(point[3]) for point in long]
        )
        self._clear_long_packet_curves()
        self._snr_xs = long_x
        self._snr_c_ys = [point[1] for point in long]
        self._snr_a_ys = [point[2] for point in long]
        self._snr_o_ys = [point[3] for point in long]
        self._set_packet_size_legend_mode(short_size, long_size)
        self._update_snr_axes(long_x)
        return True

    def _update_bler_packet_size_curves(self, snr_values, breakdowns) -> bool:
        split = self._packet_size_scan_points(snr_values, breakdowns, "bler")
        if split is None:
            return False
        (short_size, long_size), series = split
        long = series["long"]
        if not long:
            return False
        long_x = [point[0] for point in long]
        self._classical_bler_curve.setData(
            long_x, [point[1] for point in long]
        )
        self._ai_bler_curve.setData(long_x, [point[2] for point in long])
        self._original_cnn_bler_curve.setData(
            long_x, [point[3] for point in long]
        )
        self._clear_long_packet_curves()
        self._bler_xs = long_x
        self._bler_c_ys = [point[1] for point in long]
        self._bler_a_ys = [point[2] for point in long]
        self._bler_o_ys = [point[3] for point in long]
        self._set_packet_size_legend_mode(short_size, long_size)
        equal_bler_points = sum(
            math.isclose(point[2], point[3], rel_tol=0.0, abs_tol=1e-12)
            for point in long
        )
        self._scan_curve_note.setText(
            f"Only long PSDUs ({long_size} B) are plotted. "
            f"BONG and {self._cnn_comparison_label} have equal BLER at "
            f"{equal_bler_points}/"
            f"{len(long)} plotted points."
        )
        self._update_bler_axes(long_x)
        return True

    def reset(self) -> None:
        """Clear chart and reset Y range for a new session."""
        self._scan_curve_note.setVisible(False)
        self._classical_scatter.setData([], [])
        self._ai_scatter.setData([], [])
        self._original_cnn_scatter.setData([], [])
        self._classical_snr_scatter.setData([], [])
        self._ai_snr_scatter.setData([], [])
        self._original_cnn_snr_scatter.setData([], [])
        self._clear_long_packet_curves()
        self._dominance_ber_scatter.setData([], [])
        self._classical_bler_curve.setData([], [])
        self._ai_bler_curve.setData([], [])
        self._original_cnn_bler_curve.setData([], [])
        self._ai_bler_upper_curve.setData([], [])
        self._bong_ls_bler_delta_curve.setData([], [])
        self._bong_cnn_bler_delta_curve.setData([], [])
        self._dominance_bler_scatter.setData([], [])
        self._ltf_snr_curve.setData([], [])
        self._window_xs = []
        self._window_c_ys = []
        self._window_a_ys = []
        self._window_o_ys = []
        self._window_packet_ids = []
        self._snr_xs = []
        self._snr_c_ys = []
        self._snr_a_ys = []
        self._snr_o_ys = []
        self._bler_xs = []
        self._bler_c_ys = []
        self._bler_a_ys = []
        self._bler_o_ys = []
        self._bler_bong_ls_delta_ys = []
        self._bler_bong_cnn_delta_ys = []
        self._bler_upper_xs = []
        self._bler_upper_ys = []
        self._bler_packet_size_by_snr = {}
        self._ltf_snr_ys = []
        self._ltf_snr_xs = []
        self._set_packet_size_legend_mode(None, None)
        self._y_max = 0.5
        self._time_plot_widget.setYRange(0, self._y_max)
        self._snr_plot_widget.setYRange(
            math.log10(_LOG_BER_FLOOR), math.log10(_LOG_BER_CEIL)
        )
        self._time_plot_widget.setXRange(0, 10)
        self._bler_plot_widget.setXRange(0, 10)
        self._bler_plot_widget.setYRange(math.log10(_LOG_BLER_FLOOR), 0.0, padding=0)
        self._clear_bler_delta_readout()
        self._bler_plot_widget.setLabel("bottom", SNR_AXIS_LABEL)
        self._bler_plot_widget.setTitle("BLER vs LTF SNR")
        self._ltf_snr_plot_widget.setXRange(0, 10)
        self._ltf_snr_plot_widget.setLogMode(x=False, y=True)
        self._ltf_snr_plot_widget.setYRange(math.log10(_LOG_BER_FLOOR), math.log10(_LOG_BER_CEIL))
        self._snr_plot_widget.enableAutoRange(axis="x", enable=True)
        self._snr_plot_widget.enableAutoRange(axis="y", enable=False)

    def update_from_snapshot(self, snap: dict) -> None:
        """Update both traces from paired BER series.

        The paired_ber_series contains only packets where BOTH classical and
        AI BER were computed for the exact same packet_id.  Format:
        [(index, classical_ber, ai_ber), ...].

        Falls back to classical-only ber_series if no paired data exists yet.
        """
        comparison_label = str(
            snap.get("cnn_comparison_label") or "CNN-SGD"
        )
        ai_label = "CNN-BONG"

        if ai_label != self._ai_label:
            self._ai_label = ai_label
            self._time_primary_legend_labels[2].setText(ai_label)
            self._set_packet_size_legend_mode(*self._packet_legend_sizes)
        self._ltf_snr_plot_widget.setTitle("LTF-only BER vs LTF SNR")
        self._ltf_snr_plot_widget.setToolTip(SNR_CONVENTION_TOOLTIP)
        self._ltf_snr_plot_widget.setLabel("left", "Pre-Viterbi BER")
        self._ltf_snr_plot_widget.setLabel("bottom", SNR_AXIS_LABEL)
        if comparison_label != self._cnn_comparison_label:
            self._cnn_comparison_label = comparison_label
            self._time_primary_legend_labels[1].setText(comparison_label)
            self._set_packet_size_legend_mode(*self._packet_legend_sizes)
        snr_scan = corrected_scan_view(snap.get("ber_snr_scan", {}))
        self._scan_snr_definition = snr_scan.get('snr_definition')
        if self._scan_snr_definition == 'ltf_powers_v2':
            tip=('Both LTFs; linear signal/noise powers pooled over selected point packets. '
                 f"Points without complete valid SNR: {snr_scan.get('snr_unplotted_points',0)}. "
                 'Error counts remain in saved evidence; no display smoothing is used here.')
        else:
            tip=SNR_CONVENTION_TOOLTIP
        self._snr_plot_widget.setToolTip(tip)
        self._bler_plot_widget.setToolTip(tip)
        self._update_ltf_snr_plot(snap.get("ltf_ber_snr_series", []), snr_scan)
        if self._scan_snr_definition == 'ltf_powers_v2' and snr_scan.get('aggregate_source') != 'controlled_rf_slots':
            self._ltf_snr_plot_widget.setLabel('bottom', snr_scan['axis_label'])
        paired = snap.get("paired_ber_series", [])
        self._update_bler_plot(
            snap.get("paired_bler_series", []),
            snr_scan,
            snap.get("paired_snr_series", []),
        )
        self._controlled_snr_scan = (snr_scan if snr_scan.get("aggregate_source") == "controlled_rf_slots" else {})
        if self._controlled_snr_scan:
            required=snr_scan['sample_count_per_point']
            partial=snr_scan.get('partial_point') or {}
            used=int(partial.get('samples_used',0)) if snr_scan.get('status')=='running' else required
            phase=snr_scan.get('collection_phase','point')
            label={'foundation':'Foundation control','calibration':'Channel calibration'}.get(phase,'SNR sweep')
            target=partial.get('target_snr_db')
            target_text=f" @ {float(target):.1f} dB" if target is not None else ''
            self._subtitle.setText(f"{label}: {used}/{required}{target_text} | Completed SNR points: {len(snr_scan.get('snr_db',[]))}")
        else:
            self._subtitle.setText(self._SUBTITLE_NORMAL)
        scan_active = snr_scan.get("scan_type") in {"synthetic_noise", "rf"}

        if not paired:
            # Early session: show classical-only if available
            classical_full = snap.get("ber_series", [])
            if classical_full:
                n_show = min(len(classical_full), _WINDOW_MAX)
                window = classical_full[-n_show:]
                xs = list(range(1, len(window) + 1))
                ys = [p[1] for p in window]
                self._classical_scatter.setData(xs, ys)
                self._ai_scatter.setData([], [])
                self._original_cnn_scatter.setData([], [])
                self._update_time_axes(xs, ys, [], [])
                self._update_avg_label(ys, [], [])
            elif scan_active and self._window_xs:
                # Completing a scan restores the channel and clears the
                # backend's paired window before the screenshot is taken.
                # Retain the final measured window instead of blanking it.
                self._classical_scatter.setData(
                    self._window_xs, self._window_c_ys,
                )
                self._ai_scatter.setData(self._window_xs, self._window_a_ys)
                self._original_cnn_scatter.setData(
                    self._window_xs, self._window_o_ys,
                )
                self._update_time_axes(
                    self._window_xs, self._window_c_ys,
                    self._window_a_ys, self._window_o_ys,
                )
                self._update_avg_label(
                    self._window_c_ys, self._window_a_ys, self._window_o_ys,
                )
            else:
                self._classical_scatter.setData([], [])
                self._ai_scatter.setData([], [])
                self._original_cnn_scatter.setData([], [])
        else:
            # Sliding window: keep only the tail
            n_total = len(paired)
            window = paired[-_WINDOW_MAX:] if n_total > _WINDOW_MAX else paired

            n_display = len(window)
            x_start = max(1, n_total - n_display + 1)
            xs = list(range(x_start, x_start + n_display))

            c_ys = [p[1] for p in window]
            a_ys = [p[2] for p in window]
            o_ys = [p[4] if len(p) > 4 else p[2] for p in window]
            # packet_id is at index 3; tolerate old 3-tuples.
            pids = [p[3] if len(p) > 3 else None for p in window]

            self._window_xs = xs
            self._window_c_ys = c_ys
            self._window_a_ys = a_ys
            self._window_o_ys = o_ys
            self._window_packet_ids = pids

            self._classical_scatter.setData(xs, c_ys)
            self._ai_scatter.setData(xs, a_ys)
            self._original_cnn_scatter.setData(xs, o_ys)

            self._update_time_axes(xs, c_ys, a_ys, o_ys)
            self._update_avg_label(c_ys, a_ys, o_ys)

        # Update SNR plot: prefer explicit scan data, otherwise show the
        # rolling live BER-vs-SNR points from normal operation.
        if scan_active:
            self._snr_plot_widget.setLabel("bottom", snr_scan.get("axis_label", SNR_AXIS_LABEL))
            classical_snr = snr_scan.get("classical", [])
            ai_snr = snr_scan.get("ai", [])
            original_snr = snr_scan.get("original_cnn") or ai_snr
            snr_values = snr_scan.get("measured_snr_db") or snr_scan.get("snr_db", [])
            breakdowns = snr_scan.get("packet_size_breakdown", [])

            if classical_snr and ai_snr and original_snr and snr_values:
                if not self._update_ber_packet_size_curves(
                    snr_values, breakdowns
                ):
                    self._clear_long_packet_curves()
                    self._set_packet_size_legend_mode(None, None)
                    snr_curve = self._sorted_scan_curve(
                        snr_values, classical_snr, ai_snr, original_snr,
                        preserve_points=snr_scan.get("aggregate_source") == "controlled_rf_slots",
                    )
                    self._classical_snr_scatter.setData(
                        snr_curve["x"], [self._ber_for_log_plot(y) for y in snr_curve["classical"]],
                    )
                    self._ai_snr_scatter.setData(
                        snr_curve["x"], [self._ber_for_log_plot(y) for y in snr_curve["ai"]],
                    )
                    self._original_cnn_snr_scatter.setData(
                        snr_curve["x"],
                        [self._ber_for_log_plot(y) for y in snr_curve["original_cnn"]],
                    )
                    self._snr_xs = list(snr_curve["x"])
                    self._snr_c_ys = list(snr_curve["classical"])
                    self._snr_a_ys = list(snr_curve["ai"])
                    self._snr_o_ys = list(snr_curve["original_cnn"])
                    self._update_snr_axes(snr_curve["x"])
            else:
                self._clear_long_packet_curves()
                self._classical_snr_scatter.setData([], [])
                self._ai_snr_scatter.setData([], [])
                self._original_cnn_snr_scatter.setData([], [])
                self._snr_xs = []
                self._snr_c_ys = []
                self._snr_a_ys = []
                self._snr_o_ys = []
            self._snr_plot_widget.setTitle(
                self._scan_collection_title("Pre-Viterbi BER vs LTF SNR", snr_scan)
            )
        else:
            self._clear_long_packet_curves()
            self._set_packet_size_legend_mode(None, None)
            paired_snr = snap.get("paired_snr_series", [])
            if paired_snr:
                snr_values = [float(p[0]) for p in paired_snr]
                classical_snr_plot = [float(p[1]) for p in paired_snr]
                ai_snr_plot = [float(p[2]) for p in paired_snr]
                original_snr_plot = [
                    float(p[4]) if len(p) > 4 else float(p[2])
                    for p in paired_snr
                ]
                snr_curve = self._sorted_snr_curve(
                    snr_values, classical_snr_plot, ai_snr_plot,
                    original_snr_plot,
                )
                self._classical_snr_scatter.setData(
                    snr_curve["x"], [self._ber_for_log_plot(y) for y in snr_curve["classical"]],
                )
                self._ai_snr_scatter.setData(
                    snr_curve["x"], [self._ber_for_log_plot(y) for y in snr_curve["ai"]],
                )
                self._original_cnn_snr_scatter.setData(
                    snr_curve["x"],
                    [self._ber_for_log_plot(y) for y in snr_curve["original_cnn"]],
                )
                self._snr_xs = list(snr_curve["x"])
                self._snr_c_ys = list(snr_curve["classical"])
                self._snr_a_ys = list(snr_curve["ai"])
                self._snr_o_ys = list(snr_curve["original_cnn"])
                self._update_snr_axes(snr_curve["x"])
            else:
                self._classical_snr_scatter.setData([], [])
                self._ai_snr_scatter.setData([], [])
                self._original_cnn_snr_scatter.setData([], [])
                self._snr_xs = []
                self._snr_c_ys = []
                self._snr_a_ys = []
                self._snr_o_ys = []

        self._update_scan_evidence(snr_scan)

    def _update_ltf_snr_plot(self, series, scan) -> None:
        """Plot LTF-only DATA BER against matched repeated-LTF SNR."""
        if (scan.get("scan_type") in {"synthetic_noise", "rf"}
                and scan.get("aggregate_source") != "controlled_rf_slots"):
            xs = scan.get("measured_snr_db") or scan.get("snr_db", [])
            series = list(zip(xs, scan.get("ltf_only_ber", [])))
        valid = sorted(
            (point for point in series
             if len(point) >= 2 and point[0] is not None and point[1] is not None
             and math.isfinite(float(point[0])) and math.isfinite(float(point[1]))
             and 0 <= float(point[1]) <= 1), key=lambda point: float(point[0]),
        )
        self._ltf_snr_xs = [float(point[0]) for point in valid]
        self._ltf_snr_ys = [float(point[1]) for point in valid]
        self._ltf_snr_curve.setData(
            self._ltf_snr_xs, [self._ber_for_log_plot(y) for y in self._ltf_snr_ys],
        )
        if not valid:
            self._ltf_snr_plot_widget.setXRange(0, 40, padding=0)
            return
        low, high = min(self._ltf_snr_xs), max(self._ltf_snr_xs)
        self._ltf_snr_plot_widget.setXRange(low - 1, high + 1, padding=.05)

    def _update_bler_plot(
        self, paired_bler, snr_scan=None, paired_snr=None,
    ) -> None:
        """Plot post-FEC BLER strictly as a function of measured SNR."""
        if (snr_scan or {}).get("scan_type") in {"synthetic_noise", "rf"}:
            self._update_bler_scan_plot(snr_scan)
            return

        self._clear_long_packet_curves()
        self._set_packet_size_legend_mode(None, None)

        bler_by_packet = {
            int(point[3]): point
            for point in paired_bler
            if len(point) > 3
        }
        live_points = [
            (
                float(point[0]),
                float(bler_by_packet[int(point[3])][1]),
                float(bler_by_packet[int(point[3])][2]),
                (
                    float(bler_by_packet[int(point[3])][4])
                    if len(bler_by_packet[int(point[3])]) > 4
                    else float(bler_by_packet[int(point[3])][2])
                ),
            )
            for point in (paired_snr or [])
            if len(point) > 3 and int(point[3]) in bler_by_packet
        ]
        if not live_points:
            self._classical_bler_curve.setData([], [])
            self._ai_bler_curve.setData([], [])
            self._original_cnn_bler_curve.setData([], [])
            self._ai_bler_upper_curve.setData([], [])
            self._update_bler_delta_curves([], [], [], [])
            self._clear_bler_delta_readout()
            self._bler_xs = []
            self._bler_c_ys = []
            self._bler_a_ys = []
            self._bler_o_ys = []
            self._bler_upper_xs = []
            self._bler_upper_ys = []
            self._bler_plot_widget.setTitle("BLER vs LTF SNR")
            return

        snr_values, classical_blocks, ai_blocks, original_blocks = zip(*live_points)
        curve = self._sorted_snr_curve(
            snr_values, classical_blocks, ai_blocks, original_blocks,
        )
        xs = list(curve["x"])
        c_ys = list(curve["classical"])
        a_ys = list(curve["ai"])
        o_ys = list(curve["original_cnn"])
        self._classical_bler_curve.setData(xs, c_ys)
        self._ai_bler_curve.setData(xs, a_ys)
        self._original_cnn_bler_curve.setData(xs, o_ys)
        self._update_bler_delta_curves(xs, c_ys, a_ys, o_ys)
        latest_snr, latest_ls, latest_bong, latest_cnn = live_points[-1]
        self._update_bler_delta_readout(
            latest_snr, latest_bong - latest_ls, latest_bong - latest_cnn,
        )
        self._ai_bler_upper_curve.setData([], [])
        self._bler_xs = xs
        self._bler_c_ys = c_ys
        self._bler_a_ys = a_ys
        self._bler_o_ys = o_ys
        self._bler_upper_xs = []
        self._bler_upper_ys = []
        self._update_bler_axes(xs)
        self._bler_plot_widget.setYRange(math.log10(_LOG_BLER_FLOOR), 0.0, padding=0)
        self._bler_plot_widget.setTitle("BLER vs LTF SNR")

    def _update_bler_scan_plot(self, snr_scan) -> None:
        """Mirror the BER scan graph using post-FEC block-error averages."""
        classical = snr_scan.get("classical_bler", [])
        ai = snr_scan.get("ai_bler", [])
        original = snr_scan.get("original_cnn_bler") or ai
        snr_values = snr_scan.get("measured_snr_db") or snr_scan.get("snr_db", [])
        breakdowns = snr_scan.get("packet_size_breakdown", [])
        self._bler_packet_size_by_snr = {
            float(snr_values[index]): breakdowns[index]
            for index in range(min(len(snr_values), len(breakdowns)))
            if breakdowns[index]
        }

        self._bler_plot_widget.setLabel("bottom", snr_scan.get("axis_label", SNR_AXIS_LABEL))
        self._bler_plot_widget.setTitle(
            self._scan_collection_title("BLER vs LTF SNR", snr_scan)
        )
        if not classical or not ai or not original or not snr_values:
            self._scan_curve_note.setVisible(False)
            self._clear_long_packet_curves()
            self._classical_bler_curve.setData([], [])
            self._ai_bler_curve.setData([], [])
            self._original_cnn_bler_curve.setData([], [])
            self._ai_bler_upper_curve.setData([], [])
            self._update_bler_delta_curves([], [], [], [])
            self._clear_bler_delta_readout()
            self._bler_xs = []
            self._bler_c_ys = []
            self._bler_a_ys = []
            self._bler_o_ys = []
            self._bler_upper_xs = []
            self._bler_upper_ys = []
            self._bler_plot_widget.setXRange(0, 10, padding=0)
            return

        curve = self._sorted_scan_curve(snr_values, classical, ai, original,
            preserve_points=snr_scan.get("aggregate_source") == "controlled_rf_slots")
        xs = list(curve["x"])
        c_ys = list(curve["classical"])
        a_ys = list(curve["ai"])
        o_ys = list(curve["original_cnn"])
        split_sizes = self._update_bler_packet_size_curves(
            snr_values, breakdowns
        )
        if not split_sizes:
            self._classical_bler_long_curve.setData([], [])
            self._ai_bler_long_curve.setData([], [])
            self._original_cnn_bler_long_curve.setData([], [])
            self._set_packet_size_legend_mode(None, None)
            self._classical_bler_curve.setData(xs, c_ys)
            self._ai_bler_curve.setData(xs, a_ys)
            self._original_cnn_bler_curve.setData(xs, o_ys)
        else:
            xs = list(self._bler_xs)
            c_ys = list(self._bler_c_ys)
            a_ys = list(self._bler_a_ys)
            o_ys = list(self._bler_o_ys)
        self._update_bler_delta_curves(xs, c_ys, a_ys, o_ys)
        if xs:
            self._update_bler_delta_readout(
                xs[-1], a_ys[-1] - c_ys[-1], a_ys[-1] - o_ys[-1],
            )
        upper = snr_scan.get("ai_bler_upper_95", [])
        if (not split_sizes and len(upper) == len(snr_values)
                and all(value is not None for value in upper)):
            upper_curve = sorted(
                zip(snr_values, upper), key=lambda point: float(point[0])
            )
            self._ai_bler_upper_curve.setData(
                [float(point[0]) for point in upper_curve],
                [float(point[1]) for point in upper_curve],
            )
            self._bler_upper_xs = [float(point[0]) for point in upper_curve]
            self._bler_upper_ys = [float(point[1]) for point in upper_curve]
        else:
            self._ai_bler_upper_curve.setData([], [])
            self._bler_upper_xs = []
            self._bler_upper_ys = []
        if not split_sizes:
            self._bler_xs = xs
            self._bler_c_ys = c_ys
            self._bler_a_ys = a_ys
            self._bler_o_ys = o_ys
            self._update_bler_axes(xs)
        self._bler_plot_widget.setYRange(math.log10(_LOG_BLER_FLOOR), 0.0, padding=0)

    def _scan_snr_hover_lines(self, value):
        if getattr(self, '_scan_snr_definition', None) == 'ltf_powers_v2':
            return [f'Active-carrier Es/N0: {value:.2f} dB',
                    'Linear powers pooled over this point; no display smoothing.']
        scan = getattr(self, '_controlled_snr_scan', {})
        if not scan:
            return snr_hover_lines(value)
        lines = [f"Requested SNR: {value:.2f} dB",
                 f"RF opportunities: {scan['sample_count_per_point']}"]
        xs = scan.get('snr_db', [])
        if value in xs:
            index = xs.index(value)
            lines.append(f"Measured median LTF SNR: {scan['actual_measured_snr_db'][index]:.2f} dB")
            lines.append(f"Received packets: {scan['received_per_point'][index]}")
        return lines

    @staticmethod
    def _scan_collection_title(base_title: str, snr_scan: dict) -> str:
        """Describe the in-progress aggregate without plotting raw packets."""
        if snr_scan.get("aggregate_source") == "controlled_rf_slots":
            base_title = base_title.replace("LTF SNR", "requested SNR")
            required = snr_scan['sample_count_per_point']
            if snr_scan.get('status') == 'running':
                partial = snr_scan.get('partial_point') or {}
                used = int(partial.get('samples_used',0))
                target = partial.get('target_snr_db')
                target_text = f" @ {float(target):.1f} dB" if target is not None else ''
                phase=snr_scan.get('collection_phase','point')
                if phase in ('foundation','calibration'):
                    label='Foundation control' if phase=='foundation' else 'Channel calibration'
                    return f"{used}/{required} | {label} — SNR curve starts afterward"
                # Put progress first so it stays visible on narrow windows.
                return f"{used}/{required}{target_text} | {base_title}"
            return f"{required}/{required} | {base_title}"
        if snr_scan.get("status") != "running":
            return base_title
        partial = snr_scan.get("partial_point") or {}
        required = partial.get("samples_required")
        if required is None:
            required = snr_scan.get("sample_count_per_point")
        used = partial.get("samples_used")
        target = partial.get("target_snr_db")
        if used is None or required is None:
            if snr_scan.get("aggregate_source") == "controlled_rf_slots":
                return f"{base_title} — collecting group @ {float(target):.1f} dB"
            return f"{base_title} (tuning channel)"
        target_text = f" @ {float(target):.1f} dB" if target is not None else ""
        return f"{base_title} (collecting {int(used)}/{int(required)}{target_text})"

    def _update_scan_evidence(self, snr_scan) -> None:
        """Highlight scan points satisfying the pre-registered evidence contract."""
        if (not snr_scan or snr_scan.get("scan_type") != "synthetic_noise"
                or self._packet_legend_sizes[1] is not None):
            self._dominance_ber_scatter.setData([], [])
            self._dominance_bler_scatter.setData([], [])
            return
        snr_values = snr_scan.get("measured_snr_db", [])
        ai_ber = snr_scan.get("ai", [])
        ai_bler = snr_scan.get("ai_bler", [])
        dominance = snr_scan.get("bong_supersedes", [])
        point_count = min(len(snr_values), len(ai_ber), len(ai_bler), len(dominance))
        points = sorted(
            (
                float(snr_values[index]),
                float(ai_ber[index]),
                float(ai_bler[index]),
            )
            for index in range(point_count)
            if bool(dominance[index])
        )
        self._dominance_ber_scatter.setData(
            [point[0] for point in points],
            [self._ber_for_log_plot(point[1]) for point in points],
        )
        self._dominance_bler_scatter.setData(
            [point[0] for point in points], [point[2] for point in points]
        )

    def _update_bler_axes(self, snr_xs) -> None:
        """Keep the BLER x-axis bounded to the available measured SNRs."""
        if not snr_xs:
            return
        x_min = min(float(x) for x in snr_xs)
        x_max = max(float(x) for x in snr_xs)
        if math.isclose(x_min, x_max):
            x_min -= 1.0
            x_max += 1.0
        else:
            padding = max(1.0, 0.08 * (x_max - x_min))
            x_min -= padding
            x_max += padding
        self._bler_plot_widget.setXRange(x_min, x_max, padding=0)

    def _update_bler_delta_curves(self, xs, classical, bong, cnn) -> None:
        """Maintain signed differences for the persistent readout and hover."""
        point_count = min(len(xs), len(classical), len(bong), len(cnn))
        delta_xs = [float(value) for value in xs[:point_count]]
        bong_ls = [
            float(bong[index]) - float(classical[index])
            for index in range(point_count)
        ]
        bong_cnn = [
            float(bong[index]) - float(cnn[index])
            for index in range(point_count)
        ]
        self._bong_ls_bler_delta_curve.setData(delta_xs, bong_ls)
        self._bong_cnn_bler_delta_curve.setData(delta_xs, bong_cnn)
        self._bler_bong_ls_delta_ys = bong_ls
        self._bler_bong_cnn_delta_ys = bong_cnn

    def _clear_bler_delta_readout(self) -> None:
        """BLER deltas remain available to hover without legend entries."""

    def _update_bler_delta_readout(
        self, snr_db: float, bong_minus_ls: float, bong_minus_cnn: float
    ) -> None:
        """Keep the former legend-update hook as a presentation no-op."""

    def _update_time_axes(self, xs, c_ys, a_ys, o_ys):
        """Set X range for sliding window and auto-grow Y."""
        if xs:
            x_min = xs[0]
            x_max = xs[-1]
            # Small padding so points aren't on the edge
            self._time_plot_widget.setXRange(x_min - 1, x_max + 1, padding=0)

        all_ys = c_ys + a_ys + o_ys
        if all_ys:
            max_ber = max(all_ys)
            if max_ber > self._y_max:
                self._y_max = _clean_y_ceil(max_ber * 1.1)
        self._time_plot_widget.setYRange(0, self._y_max)

    def _update_snr_axes(self, snr_xs):
        """Auto-calibrate SNR plot ranges on a bounded log BER axis."""
        if not snr_xs:
            return
        x_min = min(float(x) for x in snr_xs)
        x_max = max(float(x) for x in snr_xs)
        if math.isclose(x_min, x_max):
            x_min -= 1.0
            x_max += 1.0
        else:
            x_pad = max(1.0, 0.08 * (x_max - x_min))
            x_min -= x_pad
            x_max += x_pad
        self._snr_plot_widget.setXRange(x_min, x_max, padding=0)
        self._snr_plot_widget.setYRange(
            math.log10(_LOG_BER_FLOOR),
            math.log10(_LOG_BER_CEIL),
            padding=0,
        )

    @staticmethod
    def _sorted_snr_curve(
        snr_values, classical_values, ai_values, original_cnn_values,
    ):
        """Return rolling 20-point averages sorted by SNR.

        The chart updates for every new point, but each point is smoothed by
        the trailing window of up to 20 samples.
        """
        raw_points = list(zip(
            snr_values, classical_values, ai_values, original_cnn_values,
        ))
        averaged_points = []
        for end in range(len(raw_points)):
            start = max(0, end - _SNR_AVG_WINDOW + 1)
            chunk = raw_points[start:end + 1]
            averaged_points.append((
                sum(float(point[0]) for point in chunk) / len(chunk),
                sum(float(point[1]) for point in chunk) / len(chunk),
                sum(float(point[2]) for point in chunk) / len(chunk),
                sum(float(point[3]) for point in chunk) / len(chunk),
            ))
        points = sorted(
            averaged_points,
            key=lambda point: point[0],
        )
        return {
            "x": [float(point[0]) for point in points],
            "classical": [float(point[1]) for point in points],
            "ai": [float(point[2]) for point in points],
            "original_cnn": [float(point[3]) for point in points],
        }

    @staticmethod
    def _sorted_scan_curve(
        snr_values, classical_values, ai_values, original_cnn_values,
        preserve_points=False,
    ):
        """Return scan points aligned into up to 10 averaged display points."""
        raw_points = sorted(
            (p for p in zip(snr_values, classical_values, ai_values, original_cnn_values)
             if all(v is not None and math.isfinite(float(v)) for v in p)),
            key=lambda point: point[0],
        )
        if preserve_points or len(raw_points) <= _SCAN_DISPLAY_POINTS:
            points = raw_points
        else:
            points = []
            for bucket_idx in range(_SCAN_DISPLAY_POINTS):
                start = int(bucket_idx * len(raw_points) / _SCAN_DISPLAY_POINTS)
                end = int((bucket_idx + 1) * len(raw_points) / _SCAN_DISPLAY_POINTS)
                chunk = raw_points[start:end]
                if not chunk:
                    continue
                points.append((
                    sum(float(point[0]) for point in chunk) / len(chunk),
                    sum(float(point[1]) for point in chunk) / len(chunk),
                    sum(float(point[2]) for point in chunk) / len(chunk),
                    sum(float(point[3]) for point in chunk) / len(chunk),
                ))
        return {
            "x": [float(point[0]) for point in points],
            "classical": [float(point[1]) for point in points],
            "ai": [float(point[2]) for point in points],
            "original_cnn": [float(point[3]) for point in points],
        }

    def _update_avg_label(self, c_ys, a_ys, o_ys):
        """Update average BER label from visible window data."""
        parts = []
        if c_ys:
            parts.append(f"LS-MMSE avg (last {len(c_ys)}): {sum(c_ys) / len(c_ys):.6f}")
        if a_ys:
            parts.append(
                f"{self._ai_label} avg (last {len(a_ys)}): "
                f"{sum(a_ys) / len(a_ys):.6f}"
            )
        if o_ys:
            parts.append(
                f"{self._cnn_comparison_label} avg (last {len(o_ys)}): "
                f"{sum(o_ys) / len(o_ys):.6f}"
            )
        self._avg_label.setText("  |  ".join(parts) if parts else "")

    @staticmethod
    def _ber_to_db(value: float) -> float:
        """Return bounded 10*log10(BER) for the dB-valued SNR plot."""
        bounded = min(max(float(value), _LOG_BER_FLOOR), _LOG_BER_CEIL)
        return 10.0 * math.log10(bounded)

    @staticmethod
    def _ber_for_log_plot(value: float) -> float:
        """Bound BER to a positive interval accepted by the log plot."""
        return min(max(float(value), _LOG_BER_FLOOR), _LOG_BER_CEIL)

    # ------------------------------------------------------------------
    # Hover tooltip + click-to-constellation
    # ------------------------------------------------------------------

    def _on_scatter_clicked(self, _scatter, points, _ev=None):
        """Handle click on a scatter dot — emit (packet_id, display_index)."""
        if not points or not self._window_packet_ids:
            return
        pt = points[0]
        x_val = pt.pos().x()
        # Find nearest window index by X coordinate
        idx = self._find_nearest_index(x_val)
        if idx is not None and idx < len(self._window_packet_ids):
            pid = self._window_packet_ids[idx]
            display_idx = int(self._window_xs[idx]) if idx < len(self._window_xs) else 0
            if pid is not None:
                self.packet_clicked.emit(pid, display_idx)

    def _on_mouse_moved(self, pos):
        """Show tooltip with packet info on hover near a BER dot."""
        if not self._window_xs:
            return
        vb = self._time_plot_widget.plotItem.vb
        mouse_pt = vb.mapSceneToView(pos)
        mx, my = mouse_pt.x(), mouse_pt.y()

        # Find nearest point across both traces
        best_dist = float("inf")
        best_idx = None
        best_trace = None

        x_range = self._window_xs[-1] - self._window_xs[0] if len(self._window_xs) > 1 else 1.0
        y_range = self._y_max if self._y_max > 0 else 1.0

        for i, x in enumerate(self._window_xs):
            # Normalized distance (so X and Y scales are comparable)
            dx = (x - mx) / max(x_range, 1e-9)
            for trace, ys in [
                ("classical", self._window_c_ys),
                (self._cnn_comparison_label, self._window_o_ys),
                (self._ai_label, self._window_a_ys),
            ]:
                if i < len(ys):
                    dy = (ys[i] - my) / max(y_range, 1e-9)
                    d = dx * dx + dy * dy
                    if d < best_dist:
                        best_dist = d
                        best_idx = i
                        best_trace = trace

        # Only show tooltip if close enough (normalized dist < 0.01)
        if best_idx is not None and best_dist < 0.01:
            c_ber = self._window_c_ys[best_idx] if best_idx < len(self._window_c_ys) else None
            a_ber = self._window_a_ys[best_idx] if best_idx < len(self._window_a_ys) else None
            o_ber = self._window_o_ys[best_idx] if best_idx < len(self._window_o_ys) else None
            pid = self._window_packet_ids[best_idx] if best_idx < len(self._window_packet_ids) else None
            x_val = self._window_xs[best_idx]

            lines = [f"Pkt #{int(x_val)}"]
            if pid is not None:
                lines[0] += f"  (id={pid})"
            if c_ber is not None:
                lines.append(f"LS-MMSE: {c_ber:.6f}")
            if a_ber is not None:
                lines.append(f"{self._ai_label}: {a_ber:.6f}")
            if o_ber is not None:
                lines.append(f"{self._cnn_comparison_label}: {o_ber:.6f}")
            lines.append("Click to show constellation")

            global_pos = self._time_plot_widget.mapToGlobal(
                self._time_plot_widget.mapFromScene(pos)
            )
            QToolTip.showText(global_pos, "\n".join(lines))
        else:
            QToolTip.hideText()

    def _on_snr_mouse_moved(self, pos):
        """Show tooltip with SNR/BER values on hover near an SNR point."""
        if not self._snr_xs:
            return
        vb = self._snr_plot_widget.plotItem.vb
        mouse_pt = vb.mapSceneToView(pos)
        mx, my = mouse_pt.x(), mouse_pt.y()

        best_dist = float("inf")
        best_idx = None
        best_trace = None

        x_min = min(self._snr_xs)
        x_max = max(self._snr_xs)
        x_range = x_max - x_min if len(self._snr_xs) > 1 else 1.0
        y_min_log = math.log10(_LOG_BER_FLOOR)
        y_max_log = math.log10(_LOG_BER_CEIL)
        y_range = y_max_log - y_min_log

        for i, x in enumerate(self._snr_xs):
            dx = (x - mx) / max(x_range, 1e-9)
            for trace, ys in [
                ("classical", self._snr_c_ys),
                (self._cnn_comparison_label, self._snr_o_ys),
                (self._ai_label, self._snr_a_ys),
            ]:
                if i < len(ys):
                    y_val = math.log10(self._ber_for_log_plot(ys[i]))
                    dy = (y_val - my) / max(y_range, 1e-9)
                    d = dx * dx + dy * dy
                    if d < best_dist:
                        best_dist = d
                        best_idx = i
                        best_trace = trace

        if best_idx is not None and best_dist < 0.01:
            snr_val = self._snr_xs[best_idx]
            c_ber = self._snr_c_ys[best_idx] if best_idx < len(self._snr_c_ys) else None
            a_ber = self._snr_a_ys[best_idx] if best_idx < len(self._snr_a_ys) else None
            o_ber = self._snr_o_ys[best_idx] if best_idx < len(self._snr_o_ys) else None

            lines = self._scan_snr_hover_lines(snr_val)
            if c_ber is not None:
                lines.append(
                    f"LS-MMSE BER: {c_ber:.6f} ({self._ber_to_db(c_ber):.2f} dB)"
                )
            if a_ber is not None:
                lines.append(
                    f"{self._ai_label} BER: {a_ber:.6f} ({self._ber_to_db(a_ber):.2f} dB)"
                )
            if o_ber is not None:
                lines.append(
                    f"{self._cnn_comparison_label} BER: {o_ber:.6f} "
                    f"({self._ber_to_db(o_ber):.2f} dB)"
                )
            if best_trace is not None:
                lines.append(f"Nearest point: {best_trace.title()}")

            global_pos = self._snr_plot_widget.mapToGlobal(
                self._snr_plot_widget.mapFromScene(pos)
            )
            QToolTip.showText(global_pos, "\n".join(lines))
        else:
            QToolTip.hideText()

    def _on_bler_mouse_moved(self, pos):
        """Show SNR and all receiver BLER values near a BLER point."""
        if not self._bler_xs:
            QToolTip.hideText()
            return
        vb = self._bler_plot_widget.plotItem.vb
        mouse_pt = vb.mapSceneToView(pos)
        mx, my = mouse_pt.x(), mouse_pt.y()
        x_range = max(max(self._bler_xs) - min(self._bler_xs), 1.0)
        y_min, y_max = self._bler_plot_widget.viewRange()[1]
        y_range = max(y_max - y_min, 1e-9)
        best_dist = float("inf")
        best_idx = None
        best_trace = None
        traces = (
            ("classical", self._bler_c_ys),
            (self._cnn_comparison_label, self._bler_o_ys),
            (self._ai_label, self._bler_a_ys),
        )
        for index, x_value in enumerate(self._bler_xs):
            dx = (x_value - mx) / x_range
            for trace, values in traces:
                if index >= len(values):
                    continue
                dy = (math.log10(max(values[index], _LOG_BLER_FLOOR)) - my) / y_range
                distance = dx * dx + dy * dy
                if distance < best_dist:
                    best_dist = distance
                    best_idx = index
                    best_trace = trace
        if best_idx is None or best_dist >= 0.01:
            QToolTip.hideText()
            return

        snr_value = self._bler_xs[best_idx]
        lines = self._scan_snr_hover_lines(snr_value)
        if best_idx < len(self._bler_c_ys):
            lines.append(f"LS-MMSE BLER: {self._bler_c_ys[best_idx]:.4f}")
        if best_idx < len(self._bler_a_ys):
            lines.append(
                f"{self._ai_label} BLER: {self._bler_a_ys[best_idx]:.4f}"
            )
        if best_idx < len(self._bler_o_ys):
            lines.append(
                f"{self._cnn_comparison_label} BLER: "
                f"{self._bler_o_ys[best_idx]:.4f}"
            )
        if best_idx < len(self._bler_bong_ls_delta_ys):
            lines.append(
                f"BONG - LS: {self._bler_bong_ls_delta_ys[best_idx]:+.4f}"
            )
        if best_idx < len(self._bler_bong_cnn_delta_ys):
            lines.append(
                "BONG - CNN: "
                f"{self._bler_bong_cnn_delta_ys[best_idx]:+.4f}"
            )
        if self._bler_upper_xs:
            upper_index = min(
                range(len(self._bler_upper_xs)),
                key=lambda index: abs(self._bler_upper_xs[index] - snr_value),
            )
            lines.append(
                "BONG BLER 95% upper: "
                f"{self._bler_upper_ys[upper_index]:.4f}"
            )
        if self._bler_packet_size_by_snr:
            breakdown_snr = min(
                self._bler_packet_size_by_snr,
                key=lambda value: abs(value - snr_value),
            )
            breakdown = self._bler_packet_size_by_snr[breakdown_snr]
            for frame_bytes, values in sorted(
                breakdown.items(), key=lambda item: int(item[0])
            ):
                if (self._packet_legend_sizes[1] is not None
                        and int(frame_bytes) != self._packet_legend_sizes[1]):
                    continue
                lines.append(
                    f"{frame_bytes} B: LS {float(values['classical_bler']):.3f}, "
                    f"BONG {float(values['ai_bler']):.3f}, "
                    f"CNN {float(values['original_cnn_bler']):.3f} "
                    f"(n={int(values['samples_used'])})"
                )
        if best_trace is not None:
            lines.append(f"Nearest point: {best_trace.title()}")
        global_pos = self._bler_plot_widget.mapToGlobal(
            self._bler_plot_widget.mapFromScene(pos)
        )
        QToolTip.showText(global_pos, "\n".join(lines))

    def _on_ltf_snr_mouse_moved(self, pos):
        if not self._ltf_snr_xs:
            QToolTip.hideText()
            return
        view = self._ltf_snr_plot_widget.plotItem.vb
        if not view.sceneBoundingRect().contains(pos):
            QToolTip.hideText()
            return
        mouse = view.mapSceneToView(pos)
        index = min(range(len(self._ltf_snr_xs)),
                    key=lambda i: abs(self._ltf_snr_xs[i] - mouse.x()))
        lines = snr_hover_lines(self._ltf_snr_xs[index])
        lines.append(f"LTF-only pre-Viterbi BER: {self._ltf_snr_ys[index]:.6g}")
        global_pos = self._ltf_snr_plot_widget.mapToGlobal(
            self._ltf_snr_plot_widget.mapFromScene(pos)
        )
        QToolTip.showText(global_pos, "\n".join(lines))

    def _find_nearest_index(self, x_val: float):
        """Return the window index nearest to x_val."""
        if not self._window_xs:
            return None
        best_i = 0
        best_d = abs(self._window_xs[0] - x_val)
        for i in range(1, len(self._window_xs)):
            d = abs(self._window_xs[i] - x_val)
            if d < best_d:
                best_d = d
                best_i = i
        return best_i

    def refresh_ui_scale(self) -> None:
        self._subtitle.setStyleSheet(f"{fs('label')}; color: #6c757d; border: none;")
        self._avg_label.setStyleSheet(f"{fs('body')}; color: #495057; border: none;")
        self._all_graphs_checkbox.setStyleSheet(
            f"{fs('body')}; color: #245b9e; border: none; font-weight: 600;"
        )
