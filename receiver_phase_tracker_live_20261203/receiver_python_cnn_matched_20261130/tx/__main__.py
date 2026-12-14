# SPDX-License-Identifier: MIT
"""Pure Python/native-libiio TX entry point."""
import argparse,json,os
from pathlib import Path
from contracts.hardware import PLUTO_URI

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="AI Receiver Demo — TX Flowgraph")
    # Backend-launcher mode: individual radio params
    p.add_argument("--freq", type=float, help="Carrier frequency (Hz)")
    p.add_argument("--rate", type=float, help="Sample rate (Hz)")
    p.add_argument("--gain", type=float, help="TX attenuation (dB)")
    p.add_argument("--pps", type=float, help="TX rate (packets/sec)")
    p.add_argument("--payload", type=str, default=None,
                   help="Path to tx_payload.json artifact")
    # Manual bring-up mode: config file
    p.add_argument("--config", type=str, default=None,
                   help="Path to radio parameters JSON")
    # Combined TX+RX mode: single process for cyclic DMA (ISS-023)
    p.add_argument("--combined", action="store_true", default=False,
                   help="Run coordinated Python TX and ARM candidate RX")
    # RX params for combined mode
    p.add_argument("--rx-gain", type=float, default=10.0,
                   help="RX gain (dB) for combined mode")
    p.add_argument("--rx-gain-mode", type=str, default="manual",
                   help="RX gain mode for combined mode")
    p.add_argument("--session-id", type=str, default="",
                   help="Session ID for combined mode")
    p.add_argument("--encoding", type=int, default=-1,
                   help="Session encoding filter for combined mode")
    p.add_argument("--frame-lock-mode", action="store_true", default=False,
                   help="Enable frame lock mode in combined mode")
    p.add_argument("--threshold", type=float, default=None,
                   help="sync_short threshold for combined mode")
    p.add_argument("--min-plateau", type=int, default=None,
                   help="sync_short min_plateau for combined mode")
    p.add_argument("--diag-file", type=str, default=None,
                   help="Diagnostic JSON output for combined mode")
    p.add_argument("--zmq-pub-port", type=int, default=0,
                   help="ZMQ PUB port for bundle/decode export (combined mode)")
    p.add_argument("--control-file", type=str, default=None,
                   help="Polled JSON control file for live gain retune (combined mode). "
                        "Written by setup_radio.py's persistent calibration sweep.")
    p.add_argument('--stop-file', help=argparse.SUPPRESS)
    return p

def _main(shutdown):
    args=_build_parser().parse_args()
    if args.config:
        cfg=json.loads(Path(args.config).read_text(encoding='utf8'))
    elif args.freq is not None:
        cfg=dict(iio_uri=PLUTO_URI,tx_lo_hz=args.freq,sample_rate_hz=args.rate,
                 tx_attenuation_db=abs(args.gain),tx_rate_pps=args.pps)
    else:
        raise SystemExit('Provide --config or --freq/--rate/--gain/--pps')
    if args.payload:cfg['tx_payload_path']=args.payload
    if args.stop_file:cfg['stop_file']=args.stop_file
    cfg.setdefault('rx_lo_hz',cfg['tx_lo_hz'])
    cfg.setdefault('rx_gain_mode',args.rx_gain_mode)
    cfg.setdefault('rx_manual_gain_db',args.rx_gain)
    if args.session_id:cfg['session_id']=args.session_id
    if args.encoding>=0:cfg['session_encoding']=args.encoding
    if args.zmq_pub_port:cfg['zmq_pub_endpoint']=f'tcp://127.0.0.1:{args.zmq_pub_port}'
    if args.combined:
        from tx.runtime import run
        run(cfg,args,shutdown)
        return
    from contextlib import ExitStack
    from contracts.hardware import PLUTO_HOST
    from python_radio.safety import RadioLease, application_owners, process_identity
    from tx.python_transmitter import PythonTransmitter
    with ExitStack() as resources:
        owners = application_owners()+[process_identity(os.getppid())]
        if cfg.get('owner_identity'):
            owners.append(cfg['owner_identity'])
        lease = RadioLease(cfg.get('edge_udp_control_host', PLUTO_HOST),
            token=cfg.get('radio_lease_token'), owners=owners).start()
        resources.callback(lease.close)
        radio=PythonTransmitter(cfg)
        resources.callback(radio.stop)
        lease.ensure_alive()
        if shutdown.is_set() or (cfg.get('stop_file') and Path(cfg['stop_file']).exists()):
            return
        radio.start()
        (Path(cfg['tx_payload_path']).parent/'tx_ready').write_text('ready\n',encoding='utf8')
        while not shutdown.wait(.25):
            if cfg.get('stop_file') and Path(cfg['stop_file']).exists():
                break
            lease.ensure_alive()


def main():
    from python_radio.safety import ShutdownSignals
    with ShutdownSignals() as shutdown:
        _main(shutdown)

if __name__=='__main__':main()
