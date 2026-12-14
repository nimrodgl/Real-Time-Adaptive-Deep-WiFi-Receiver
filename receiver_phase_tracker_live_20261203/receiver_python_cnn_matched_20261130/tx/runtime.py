# SPDX-License-Identifier: MIT
"""Coordinate Python TX/RX with process ownership and device-side shutdown."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from contracts.hardware import PLUTO_HOST
from python_radio.safety import RadioLease, application_owners, process_identity, kill_process_tree
from tx.python_transmitter import PythonTransmitter


def stop_receiver(receiver, stop):
    try:
        stop.write_text('stop\n', encoding='utf8')
        receiver.wait(timeout=4)
    except (OSError, subprocess.TimeoutExpired):
        kill_process_tree(receiver)


def run(cfg, args, shutdown):
    if cfg.get('rx_transport') != 'edge_udp':
        raise ValueError('Python RX requires the preserved ARM edge receiver')
    folder = Path(args.diag_file).parent
    stop = folder/'python_rx.stop'
    owners = application_owners() + [process_identity(os.getppid())]
    if cfg.get('owner_identity'):
        owners.append(cfg['owner_identity'])
    with ExitStack() as resources:
        lease = RadioLease(cfg.get('edge_udp_control_host', PLUTO_HOST),
            token=cfg.get('radio_lease_token'), owners=owners,
            status_path=folder/'tx_radio_guard.json').start()
        resources.callback(lease.close)
        cfg = dict(cfg, stop_file=str(stop.resolve()), coordinator_pid=os.getpid())
        transmitter = PythonTransmitter(cfg)
        # Registered before start, including partial startup failures.
        resources.callback(transmitter.stop)
        cfg.update(transmitter.tx_metadata)
        path = folder/'python_rx_config.json'
        path.write_text(json.dumps(cfg, indent=2), encoding='utf8')
        rxlog = resources.enter_context((folder/'python_rx.log').open('w', encoding='utf8'))
        lease.ensure_alive()
        if shutdown.is_set() or stop.exists():
            return
        transmitter.start()
        lease.ensure_alive()
        receiver = subprocess.Popen([os.environ.get('WIFI_RX_PYTHON', sys.executable),
            '-u', '-m', 'python_rx.runtime', '--config', str(path.resolve()),
            '--diag-file', str(Path(args.diag_file).resolve())],
            stdout=rxlog, stderr=subprocess.STDOUT)
        resources.callback(stop_receiver, receiver, stop)
        # Mute RF before waiting for the receiver to drain/exit.
        resources.callback(transmitter.stop)
        deadline = time.monotonic()+15
        while time.monotonic() < deadline:
            lease.ensure_alive()
            if shutdown.is_set() or stop.exists():
                return
            if receiver.poll() is not None:
                raise RuntimeError('Python RX exited during startup; see python_rx.log')
            try:
                status = json.loads(Path(args.diag_file).read_text()).get('edge_udp', {})
                if status.get('fatal'):
                    raise RuntimeError(status['fatal'])
                if status.get('arm_capture_rate_msps', 0)>0 and status.get('arm_refills', 0)>0:
                    break
            except (OSError, ValueError):
                pass
            shutdown.wait(.1)
        else:
            raise RuntimeError('No healthy ARM telemetry within 15 seconds')
        (Path(cfg['tx_payload_path']).parent/'tx_ready').write_text('ready\n', encoding='utf8')
        print('[PYTHON-RX] Ready; protected Python TX/RX', flush=True)
        last_seq = -1
        while receiver.poll() is None and not shutdown.wait(.25) and not stop.exists():
            lease.ensure_alive()
            if args.control_file:
                try:
                    ctrl = json.loads(Path(args.control_file).read_text())
                    seq = int(ctrl.get('seq', 0))
                    if seq > last_seq:
                        if 'rx_gain_db' in ctrl:
                            transmitter.set_rx_gain(float(ctrl['rx_gain_db']))
                        if 'tx_atten_db' in ctrl:
                            transmitter.set_attenuation(int(cfg.get('rf_channel', 0)), float(ctrl['tx_atten_db']))
                        last_seq = seq
                        Path(args.control_file).with_suffix('.status.json').write_text(
                            json.dumps(dict(applied_seq=seq, ts=time.time())))
                except (OSError, ValueError):
                    pass
        if not shutdown.is_set() and not stop.exists() and receiver.poll() not in (None, 0):
            raise RuntimeError(f'Python RX exited with status {receiver.returncode}')
