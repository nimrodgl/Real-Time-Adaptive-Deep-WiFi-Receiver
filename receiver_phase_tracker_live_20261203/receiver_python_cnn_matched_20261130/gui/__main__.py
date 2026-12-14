"""Dashboard entry point: python -m gui."""

import logging
import json
import os
import tempfile
import uuid
from pathlib import Path
import sys

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication, QMessageBox

from contracts.hardware import PLUTO_HOST


def main():
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
    )
    # Keep application diagnostics detailed without emitting optional-library
    # startup chatter (for example h5py converters and PyOpenGL accelerators).
    logging.getLogger("h5py").setLevel(logging.WARNING)
    logging.getLogger("OpenGL").setLevel(logging.WARNING)
    # Ensure log output appears immediately on Windows terminals
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(line_buffering=True)

    # Per-monitor DPI: make the GUI look the same physical size on laptop panels,
    # docked external monitors, and projectors regardless of Windows display scaling.
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    try:
        QApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )
    except AttributeError:
        pass

    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    # Role-based font scaling — must run before importing MainWindow, because
    # several widgets evaluate their stylesheet strings at import time.
    from gui.scale import init_ui_scale
    init_ui_scale()

    from gui.main_window import MainWindow
    from gui.widgets.status_cards import probe_sdr_connected

    # Pre-flight: verify SDR is reachable before showing the main window
    if not probe_sdr_connected():
        box = QMessageBox(
            QMessageBox.Warning,
            "SDR Not Found",
            f"PlutoSDR+ is not reachable (ping {PLUTO_HOST} failed).\n\n"
            "Possible causes:\n"
            "  • SDR is not powered on\n"
            "  • USB cable is not connected\n"
            "  • USB Ethernet adapter is not active\n\n"
            "You can continue in Recorded Mode if you have a previously\n"
            "saved session under runs/ — the public release ships no\n"
            "recordings, so this is only useful if you have already\n"
            "recorded one yourself.",
        )
        box.addButton("Exit", QMessageBox.RejectRole)
        continue_btn = box.addButton("Continue (Recorded Mode)", QMessageBox.AcceptRole)
        box.setDefaultButton(continue_btn)
        box.exec()
        if box.clickedButton() != continue_btn:
            sys.exit(1)

    from python_radio.safety import process_identity
    os.environ['WIFI_APPLICATION_OWNER'] = json.dumps([process_identity(), process_identity(os.getppid())])
    os.environ['WIFI_APPLICATION_EXIT_FILE'] = str(
        Path(tempfile.gettempdir())/('wifi_gui_'+uuid.uuid4().hex+'.stop'))
    app.aboutToQuit.connect(lambda: Path(os.environ['WIFI_APPLICATION_EXIT_FILE']).write_text(
        'exit\n', encoding='utf8'))
    window = MainWindow()

    # Size the window to less than the full screen. Leaving a healthy margin
    # protects against monitors/projectors that overscan (clip the outer few
    # percent of the image). 6% per side covers most consumer-grade overscan
    # while still looking "full-screen" on a properly-configured display.
    screen = app.primaryScreen()
    if screen is not None:
        avail = screen.availableGeometry()
        margin_x = max(24, int(avail.width() * 0.06))
        margin_y = max(24, int(avail.height() * 0.06))
        w = avail.width() - 2 * margin_x
        h = avail.height() - 2 * margin_y
        window.resize(w, h)
        window.move(avail.x() + margin_x, avail.y() + margin_y)
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
