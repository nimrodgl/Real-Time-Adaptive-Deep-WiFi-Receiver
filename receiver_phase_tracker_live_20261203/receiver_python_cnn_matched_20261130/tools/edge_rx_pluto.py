#!/usr/bin/env python3
"""Deploy and control edge_rx_daemon on the Pluto ARM over SSH."""

from __future__ import annotations

import argparse
import hashlib
import os
import shlex
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contracts.hardware import (
    EDGE_RX_CONTROL_PORT,
    EDGE_RX_DATA_PORT,
    EDGE_RX_PC_HOST,
    PLUTO_HOST,
)


REMOTE_BINARY = "/tmp/host_iq_soft_20261117/edge_rx_daemon"
REMOTE_LOG = "/tmp/edge_rx.log"
REMOTE_PID = "/tmp/edge_rx.pid"


def connect(host: str):
    try:
        import paramiko
    except ImportError as exc:
        raise SystemExit("paramiko is required: pip install paramiko") from exc
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(
        host,
        username=os.environ.get("PLUTO_USER", "root"),
        password=os.environ.get("PLUTO_PASSWORD", "analog"),
        timeout=8,
    )
    return client


def run(client, command: str, check: bool = True) -> str:
    _stdin, stdout, stderr = client.exec_command(command, timeout=15)
    status = stdout.channel.recv_exit_status()
    output = stdout.read().decode("utf-8", "replace")
    error = stderr.read().decode("utf-8", "replace")
    if check and status:
        raise RuntimeError(f"remote command failed ({status}): {error or output}")
    return output + error


def upload(client, local_path: Path, remote_path: str) -> None:
    """Upload through an SSH command channel; Pluto's dropbear has no SFTP."""
    temporary = f"{remote_path}.tmp"
    channel = client.get_transport().open_session()
    channel.exec_command(f"cat > {shlex.quote(temporary)}")
    with local_path.open("rb") as source:
        while chunk := source.read(64 * 1024):
            channel.sendall(chunk)
    channel.shutdown_write()
    status = channel.recv_exit_status()
    error = channel.makefile_stderr("rb").read().decode("utf-8", "replace")
    channel.close()
    if status:
        raise RuntimeError(f"remote upload failed ({status}): {error}")
    run(client, f"chmod 755 {shlex.quote(temporary)} && "
                f"mv {shlex.quote(temporary)} {shlex.quote(remote_path)}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def stop(client) -> None:
    command = (
        f"if test -f {REMOTE_PID}; then kill $(cat {REMOTE_PID}) 2>/dev/null || true; fi; "
        "killall edge_rx_daemon 2>/dev/null || true; "
        f"rm -f {REMOTE_PID}"
    )
    run(client, command)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("deploy", "start", "stop", "status", "log"))
    parser.add_argument("--host", default=PLUTO_HOST)
    parser.add_argument("--binary", type=Path,
                        default=ROOT / "release/arm/pluto/edge_rx_daemon")
    parser.add_argument("--dest", default=EDGE_RX_PC_HOST)
    parser.add_argument("--port", type=int, default=EDGE_RX_DATA_PORT)
    parser.add_argument("--control-port", type=int, default=EDGE_RX_CONTROL_PORT)
    parser.add_argument("--freq", type=int, default=2_437_000_000)
    parser.add_argument("--rate", type=int, default=20_000_000)
    parser.add_argument("--gain", type=int, default=30)
    parser.add_argument("--channel", type=int, choices=(0, 1), default=0)
    parser.add_argument("--buffer", type=int, default=65_536)
    parser.add_argument("--candidate", type=int, default=16_384)
    parser.add_argument("--stf-threshold", type=float, default=0.65)
    parser.add_argument("--stf-power-ratio", type=float, default=8.0)
    parser.add_argument("--stf-plateau", type=int, default=12)
    parser.add_argument("--ltf-threshold", type=float, default=0.70)
    parser.add_argument("--cooldown", type=int, default=40_000,
                        help="samples ignored after an accepted candidate")
    parser.add_argument("--reject-cooldown", type=int, default=4_000,
                        help="samples ignored after a rejected candidate")
    args = parser.parse_args()

    client = connect(args.host)
    try:
        if args.action == "deploy":
            if not args.binary.is_file():
                raise SystemExit(f"ARM binary not found: {args.binary}")
            run(client, "mkdir -p /tmp/host_iq_soft_20261117")
            upload(client, args.binary, REMOTE_BINARY)
            local_hash = sha256_file(args.binary)
            remote_hash = run(
                client, f"sha256sum {shlex.quote(REMOTE_BINARY)}"
            ).split()[0].lower()
            if remote_hash != local_hash:
                raise RuntimeError(
                    "deployment checksum mismatch: "
                    f"local={local_hash} remote={remote_hash}"
                )
            print(
                f"deployed {args.binary} to {args.host}:{REMOTE_BINARY}\n"
                f"sha256 verified: {local_hash}"
            )
        elif args.action == "start":
            stop(client)
            values = [
                REMOTE_BINARY, "--dest", args.dest, "--port", args.port,
                "--control-port", args.control_port, "--freq", args.freq,
                "--rate", args.rate, "--gain", args.gain,
                "--channel", args.channel, "--buffer", args.buffer,
                "--candidate", args.candidate,
                "--stf-threshold", args.stf_threshold,
                "--stf-power-ratio", args.stf_power_ratio,
                "--stf-plateau", args.stf_plateau,
                "--ltf-threshold", args.ltf_threshold,
                "--cooldown", args.cooldown,
                "--reject-cooldown", args.reject_cooldown,
            ]
            command = " ".join(shlex.quote(str(value)) for value in values)
            run(client, f"nohup {command} >{REMOTE_LOG} 2>&1 & echo $! >{REMOTE_PID}")
            print(run(client, f"sleep 1; cat {REMOTE_LOG}", check=False), end="")
        elif args.action == "stop":
            stop(client)
            print("edge receiver stopped")
        elif args.action == "status":
            print(run(client, f"ps | grep '[e]dge_rx_daemon'; tail -n 5 {REMOTE_LOG}",
                      check=False), end="")
        else:
            print(run(client, f"tail -n 50 {REMOTE_LOG}", check=False), end="")
    finally:
        client.close()


if __name__ == "__main__":
    main()
