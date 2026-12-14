"""Launch and stop the coordinated Python radio session."""

import json
import logging
import os
import subprocess
import signal
import sys
from pathlib import Path
from typing import Optional

from contracts.hardware import PLUTO_URI

log = logging.getLogger(__name__)

_EDGE_UDP_TXRX_AFFINITY_MASK = sum(1 << cpu for cpu in range(4, 8))
_IIO_TXRX_AFFINITY_MASK = sum(1 << cpu for cpu in range(2, 8))


def _configure_txrx_process(
    proc: subprocess.Popen, rx_transport: str = "iio",
) -> None:
    """Give the radio process dedicated CPUs and above-normal priority."""
    if sys.platform != "win32":
        return

    import ctypes

    kernel32 = ctypes.windll.kernel32
    process_set_information = 0x0200
    process_query_limited_information = 0x1000
    kernel32.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
    kernel32.OpenProcess.restype = ctypes.c_void_p
    process_handle = kernel32.OpenProcess(
        process_set_information | process_query_limited_information,
        False,
        proc.pid,
    )
    if not process_handle:
        log.warning(
            "Could not open TXRX process %d for affinity setup (Windows error %d)",
            proc.pid,
            kernel32.GetLastError(),
        )
        return

    system_mask = (1 << (os.cpu_count() or 1)) - 1
    desired_mask = (
        _EDGE_UDP_TXRX_AFFINITY_MASK
        if rx_transport == "edge_udp"
        else _IIO_TXRX_AFFINITY_MASK
    )
    requested_mask = desired_mask & system_mask
    if os.environ.get("WIFI_RX_AFFINITY") == "isolated":
        from backend.cpu_placement import cpu_plan
        plan = cpu_plan()
        requested_mask |= ((1 << plan["rx_sync"]) | (1 << plan["rx_post"])) & system_mask
    if not requested_mask:
        log.warning(
            "TXRX affinity unavailable for %s transport; retaining inherited affinity",
            rx_transport,
        )
        kernel32.CloseHandle(process_handle)
        return

    kernel32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    kernel32.SetProcessAffinityMask.restype = ctypes.c_int
    try:
        if not kernel32.SetProcessAffinityMask(process_handle, requested_mask):
            log.warning(
                "Could not set TXRX affinity mask 0x%X (Windows error %d)",
                requested_mask,
                kernel32.GetLastError(),
            )
            return
    finally:
        kernel32.CloseHandle(process_handle)

    cpus = [cpu for cpu in range(64) if requested_mask & (1 << cpu)]
    log.info(
        "TXRX scheduling applied: affinity_cpus=%s mask=0x%X priority=ABOVE_NORMAL",
        ",".join(str(cpu) for cpu in cpus),
        requested_mask,
    )


def _txrx_creation_flags() -> int:
    if sys.platform != "win32":
        return 0
    return int(getattr(subprocess, "ABOVE_NORMAL_PRIORITY_CLASS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))




def stop_tx(proc: subprocess.Popen, timeout_s: float = 10.0) -> None:
    stop_txrx(proc, timeout_s)


# ------------------------------------------------------------------
# Combined TX+RX launch (cyclic DMA, shared IIO context — ISS-023)
# ------------------------------------------------------------------

def launch_txrx(
    carrier_freq_hz: float,
    sample_rate_hz: float,
    tx_gain_db: float,
    tx_rate_pps: float,
    rx_gain_db: float,
    session_id: str = "",
    zmq_pub_port: int = 0,
    encoding: int = -1,
    frame_lock_mode: bool = False,
    tx_payload_path: Optional[str] = None,
    control_file: Optional[str] = None,
    log_dir: Optional[Path] = None,
    rx_gain_mode: str = "manual",
    sync_short_threshold: float = 0.74,
    sync_short_min_plateau: int = 1,
    rf_channel: int = 0,
    bypass_hardware_pre_eq: bool = False,
    viterbi_enabled: bool = True,
    rx_transport: Optional[str] = None,
    channel_overlay_path: Optional[str] = None,
    radio_lease_token: Optional[str] = None,
) -> subprocess.Popen:
    """
    Launch the combined TX+RX radio session as a single subprocess.

    Writes a radio config JSON to log_dir and launches
    ``python -m tx --combined --config <path>``.

    The coordinator starts native cyclic TX and a Python candidate receiver,
    which avoids the multi-client cyclic reset issue (ISS-023).

    Returns the Popen handle. Caller is responsible for calling stop_txrx().
    """
    from contracts.hardware import (
        EDGE_RX_BIND_HOST,
        EDGE_RX_CONTROL_PORT,
        EDGE_RX_DATA_PORT,
        EDGE_RX_GUARD_SAMPLES,
        PLUTO_HOST,
        PLUTO_RX_TRANSPORT,
    )

    selected_transport = (rx_transport or PLUTO_RX_TRANSPORT).strip().lower()
    if selected_transport not in ("iio", "edge_udp"):
        raise ValueError(f"Unsupported RX transport: {selected_transport}")

    # Build radio config for the combined radio session
    cfg = {
        "iio_uri": PLUTO_URI,
        "tx_lo_hz": int(carrier_freq_hz),
        "rx_lo_hz": int(carrier_freq_hz),
        "sample_rate_hz": int(sample_rate_hz),
        "tx_attenuation_db": abs(tx_gain_db),
        "tx_rate_pps": tx_rate_pps,
        # Crossover experiment: preserve packet identities but swap their
        # positions in the over-the-air loop.
        "reverse_tx_loop_order": True,
        "rx_gain_mode": rx_gain_mode,
        "rx_manual_gain_db": rx_gain_db,
        "sync_short_threshold": sync_short_threshold,
        "sync_short_min_plateau": int(sync_short_min_plateau),
        # Zero delegates to runtime sizing from encoding and size_codebook.
        "gate_symbols": 0,
        # 524288 samples ~= 26.2 ms at 20 MSps.  The extra DMA and scheduler
        # headroom protects the continuous 80 MB/s RX stream from host stalls.
        "iio_buffer_size": 524288,
        "rf_channel": int(rf_channel),
        "bypass_hardware_pre_eq": bool(bypass_hardware_pre_eq),
        "viterbi_enabled": bool(viterbi_enabled),
        "rx_transport": selected_transport,
        "edge_udp_bind_host": EDGE_RX_BIND_HOST,
        "edge_udp_data_port": EDGE_RX_DATA_PORT,
        "edge_udp_control_host": PLUTO_HOST,
        "edge_udp_control_port": EDGE_RX_CONTROL_PORT,
        "edge_udp_guard_samples": EDGE_RX_GUARD_SAMPLES,
        "channel_overlay_path": channel_overlay_path or "",
        "noise_injection_location": "HOST_IQ_before_sync_FFT",
        "arm_awgn_sigma_counts": float(os.environ.get("WIFI_ARM_AWGN_SIGMA", "0")),
        "arm_awgn_seed": int(os.environ.get("WIFI_ARM_AWGN_SEED", "92081")),
        "arm_output_mode": "host_iq",
        "arm_channel_profile": os.environ.get("WIFI_ARM_CHANNEL_PROFILE", "off"),
        "arm_awgn_engine": "sample_indexed_quantile_gaussian",
    }
    if tx_payload_path is not None:
        cfg["tx_payload_path"] = tx_payload_path

    from python_radio.safety import process_identity
    cfg["owner_identity"] = process_identity()
    cfg["radio_lease_token"] = radio_lease_token

    # Write config to run folder
    config_path = log_dir / "txrx_config.json" if log_dir else Path("txrx_config.json")
    config_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    cmd = [
        sys.executable, "-m", "tx",
        "--combined",
        "--config", str(config_path),
    ]
    if tx_payload_path is not None:
        cmd.extend(["--payload", tx_payload_path])
    if session_id:
        cmd.extend(["--session-id", session_id])
    if zmq_pub_port:
        cmd.extend(["--zmq-pub-port", str(zmq_pub_port)])
    if encoding >= 0:
        cmd.extend(["--encoding", str(encoding)])
    if frame_lock_mode:
        cmd.append("--frame-lock-mode")
    if log_dir:
        cmd.extend(["--diag-file", str(log_dir / "txrx_diag.json")])

    if control_file is not None:
        cmd.extend(["--control-file", str(control_file)])

    stop_path = (log_dir / 'python_rx.stop') if log_dir else Path('python_rx.stop')
    stop_path.unlink(missing_ok=True)
    log.info("Launching combined TXRX: %s", " ".join(cmd))

    if log_dir is not None:
        log_file = open(log_dir / "txrx.log", "w", encoding="utf-8")
        proc = subprocess.Popen(
            cmd,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            creationflags=_txrx_creation_flags(),
        )
    else:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            creationflags=_txrx_creation_flags(),
        )

    _configure_txrx_process(proc, selected_transport)
    proc._python_stop_path = stop_path
    log.info("TXRX started (PID %d)", proc.pid)
    return proc


def stop_txrx(proc: subprocess.Popen, timeout_s: float = 10.0) -> None:
    """Request cooperative cleanup, then kill the captured process tree if stuck."""
    if proc.poll() is not None:
        return
    stop_path = getattr(proc, '_python_stop_path', None)
    requested = False
    if stop_path is not None:
        try:
            stop_path.write_text('stop\n', encoding='utf8')
            requested = True
        except OSError:
            log.exception('Cannot write radio stop request')
    try:
        if requested:
            pass
        elif sys.platform == 'win32':
            proc.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            proc.terminate()
    except (OSError, ValueError):
        log.warning('Could not signal radio process; using stop file')
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        from python_radio.safety import kill_process_tree
        log.warning('Radio cleanup timed out; terminating its process tree')
        kill_process_tree(proc)
