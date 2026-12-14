"""Construct and render the paper dashboard without starting a receiver."""
import os
from pathlib import Path
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
RX=ROOT/'receiver_phase_tracker_live_20261203/receiver_python_cnn_matched_20261130'


def main():
    os.environ['QT_QPA_PLATFORM']='offscreen'
    sys.path.insert(0,str(RX))
    from PyQt5.QtWidgets import QApplication
    from gui.main_window import MainWindow
    app=QApplication.instance() or QApplication([])
    with patch('gui.widgets.status_cards.probe_sdr_connected',return_value=False), \
         patch('gui.backend_launcher.BackendLauncher.start_backend',side_effect=AssertionError('RF startup during GUI test')):
        window=MainWindow()
        window.resize(1280,900)
        window.show()
        app.processEvents()
        output=ROOT/'generated'
        output.mkdir(exist_ok=True)
        if not window.grab().save(str(output/'dashboard-smoke.png')):
            raise RuntimeError('Could not render dashboard')
        window.close()
        app.processEvents()
    print('DASHBOARD_CONSTRUCTION_AND_RENDER_PASS; RF_NOT_STARTED')


if __name__=='__main__':main()
