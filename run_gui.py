"""Open the dashboard with the packaged receiver runtime in all processes."""
import importlib.util
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
RX = ROOT/'receiver_phase_tracker_live_20261203/receiver_python_cnn_matched_20261130'
CAMPAIGN = ROOT/'experiments/residual_bong_sdr_20261204'
CONFIGURED = False


def configure():
    global CONFIGURED
    if CONFIGURED:
        return
    paths = [ROOT, CAMPAIGN, RX,
             ROOT/'receiver_phase_tracker_live_20261203/experiments/numpy_cpu_20261130',
             ROOT/'receiver_phase_tracker_live_20261203/experiments/shared_packet_pool_20261130']
    sys.path[:0] = [str(path) for path in paths]
    os.environ['PYTHONPATH'] = os.pathsep.join(str(path) for path in paths)
    os.environ['WIFI_RECEIVER_GUI_RUNTIME'] = '1'
    os.environ.pop('WIFI_PACKAGED_OPTIMIZED', None)
    spec = importlib.util.spec_from_file_location('_receiver_gui_campaign', CAMPAIGN/'run.py')
    campaign = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(campaign)
    campaign.setup()
    from tools.release_config import configure as configure_receiver
    configure_receiver()
    os.environ['WIFI_SYNTHETIC_SCAN_NONLINEAR_EVM_PCT'] = '8'
    CONFIGURED = True


def main():
    configure()
    if sys.argv[1:] == ['--check']:
        spec = importlib.util.spec_from_file_location('_receiver_gui_check', ROOT/'checks/check_gui.py')
        check = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(check)
        check.main()
        print('GUI_LAUNCHER_CHECK_PASS; RF_NOT_STARTED')
        return
    from gui.__main__ import main as open_gui
    open_gui()


if __name__ == '__main__':
    main()
