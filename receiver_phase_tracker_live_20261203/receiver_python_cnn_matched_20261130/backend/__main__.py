"""
Backend entry point.

Usage:
  python -m backend --config <session_config.json>              Start session
  python -m backend --config <session_config.json> --dry-run    Lifecycle without SDR
"""

# --- Timing hygiene: force single-threaded BLAS ---
# Must be set before any numpy import.  Eliminates BLAS thread-pool
# overhead for the small matrices in the AI online model (P <= 13k)
# and makes timing measurements deterministic.
import os as _os
_os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
_os.environ.setdefault("MKL_NUM_THREADS", "1")
_os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import logging
import signal
import sys
import time
from pathlib import Path

from contracts.enums import SessionMode, ModulationMode
from contracts.models import SessionConfig
if _os.environ.get('WIFI_PACKAGED_OPTIMIZED') == '1':
    from baseline_runtime import install
    install()

if _os.environ.get('WIFI_RECEIVER_GUI_RUNTIME') == '1':
    from run_gui import configure
    configure()

from backend.controller import BackendController
from backend.cpu_placement import cpu_plan


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="AI Receiver Demo — Backend")
    p.add_argument(
        "--config", required=True,
        help="Path to SessionConfig JSON file",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Run full lifecycle without launching TX/RX (no SDR required).",
    )
    p.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    p.add_argument(
        "--no-frame-lock-mode",
        dest="frame_lock_mode",
        action="store_false",
        default=None,
        help="Disable demo frame-lock mode in FrameSequencer (default: on).",
    )
    return p


def _load_session_config(path: Path) -> SessionConfig:
    """Load and validate a SessionConfig from JSON."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return SessionConfig(
        session_id=raw["session_id"],
        mode=SessionMode(raw["mode"]),
        modulation=ModulationMode(raw["modulation"]),
        carrier_freq_hz=float(raw["carrier_freq_hz"]),
        sample_rate_hz=float(raw["sample_rate_hz"]),
        tx_gain_db=float(raw["tx_gain_db"]),
        rx_gain_db=float(raw["rx_gain_db"]),
        tx_rate_pps=float(raw["tx_rate_pps"]),
        packet_loop_length=int(raw["packet_loop_length"]),
        recorded_run_path=raw.get("recorded_run_path"),
        frame_lock_mode=raw.get("frame_lock_mode", True),
        rx_gain_mode=raw.get("rx_gain_mode", "manual"),
        ai_training_enabled=raw.get("ai_training_enabled", True),
        viterbi_enabled=raw.get("viterbi_enabled", True),
        tx_packet_1_text=str(raw.get("tx_packet_1_text", "") or ""),
        tx_packet_selection=int(raw.get("tx_packet_selection", 0)),
        tx_packet_repeat_count=int(raw.get("tx_packet_repeat_count", 6)),
        tx_psdu_bytes=(
            int(raw["tx_psdu_bytes"])
            if raw.get("tx_psdu_bytes") is not None else None
        ),
        tx_same_length_payloads=bool(raw.get("tx_same_length_payloads", False)),
        sync_short_threshold=float(raw.get("sync_short_threshold", 0.74)),
        sync_short_min_plateau=int(raw.get("sync_short_min_plateau", 1)),
        ai_model_key=raw.get("ai_model_key", "bong_baseline"),
        equalizer_architecture=raw.get(
            "equalizer_architecture", "legacy"),
        cnn_pilot_sgd_enabled=bool(raw.get("cnn_pilot_sgd_enabled", True)),
        rf_channel=int(raw.get("rf_channel", 0)),
        bypass_hardware_pre_eq=bool(raw.get("bypass_hardware_pre_eq", False)),
        ai_reset_on_overlay_change=bool(raw.get("ai_reset_on_overlay_change", False)),
        rx_transport=str(raw.get("rx_transport", "edge_udp")),
    )


def _set_cpu_affinity() -> None:
    """Reserve backend CPUs, using actual topology for parallel comparisons."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetCurrentProcess()
        kernel32.SetProcessAffinityMask.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t,
        ]
        kernel32.SetProcessAffinityMask.restype = ctypes.c_int
        available_cpus = _os.cpu_count() or 1
        inference_cpu = 0
        training_cpu = 2 if available_cpus > 2 else min(1, available_cpus - 1)
        affinity_mask = (
            sum(1 << cpu for cpu in {training_cpu, cpu_plan()['parent']})
            if _os.environ.get("WIFI_PARALLEL_PILOT_PROCESSES") == "1"
            else (1 << inference_cpu) | (1 << training_cpu)
        )
        if kernel32.SetProcessAffinityMask(handle, affinity_mask):
            logging.getLogger(__name__).info(
                "CPU affinity mask applied: %#x; parallel worker plan: %s",
                affinity_mask,
                cpu_plan() if _os.environ.get("WIFI_PARALLEL_PILOT_PROCESSES") == "1" else None,
            )
        else:
            logging.getLogger(__name__).warning(
                "SetProcessAffinityMask failed (error %d)",
                kernel32.GetLastError(),
            )
    except Exception as exc:
        logging.getLogger(__name__).warning("CPU affinity setup failed: %s", exc)

_active_controller = None


def _main() -> None:
    if _os.environ.get('WIFI_RECEIVER_GUI_RUNTIME') == '1':
        from run_gui import configure
    else:
        from tools.release_config import configure
    configure()
    args = _build_parser().parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
    )

    _set_cpu_affinity()

    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Config file not found: {config_path}", file=sys.stderr)
        sys.exit(1)

    cfg = _load_session_config(config_path)
    global _active_controller
    controller = BackendController()
    _active_controller = controller
    # frame_lock_mode priority: CLI override > config field > default (True)
    if args.frame_lock_mode is not None:
        controller._frame_lock_mode = args.frame_lock_mode
    else:
        controller._frame_lock_mode = cfg.frame_lock_mode

    # Start session
    # Note: for live mode, RUN_FOLDER: is printed by the controller
    # BEFORE the TX-ready wait, so the GUI can show the progress bar.
    # For recorded/dry-run mode, it's also printed early from _start_recorded
    # or _start_live before launch.
    try:
        controller.start_session(cfg, dry_run=args.dry_run)
    except Exception:
        logging.getLogger(__name__).exception("Session startup failed")
        try:
            controller.stop_session()
        except Exception:
            logging.getLogger(__name__).exception("Startup cleanup also failed")
        raise

    print(f"Session ID : {controller.session_id}")
    print(f"Run folder : {controller.run_folder}")
    print(f"State      : {controller.state.value.upper()}")

    if args.dry_run:
        print("Dry-run: stopping session immediately.")
        controller.write_metrics_snapshot()
        controller.stop_session()
        controller.write_metrics_snapshot()
        print(f"State      : {controller.state.value.upper()}")
        print("Dry-run complete. Artifacts written to run folder.")
        sys.exit(0)

    if cfg.mode == SessionMode.RECORDED:
        # Paced replay: feed bundles in small batches with snapshot writes
        # between them, so the GUI poller sees the graph build gradually.
        print("Recorded replay: paced playback starting...")
        while controller.replay_next_batch(batch_size=5):
            controller.write_metrics_snapshot()
            time.sleep(0.5)
        # Wait for AI worker to drain remaining packets
        controller.drain_ai_queue()
        # Final snapshot
        controller.write_metrics_snapshot()
        print(f"Bundles ingested: {controller.bundles_ingested}")
        controller.stop_session()
        controller.write_metrics_snapshot()
        print(f"State      : {controller.state.value.upper()}")
        print("Recorded replay complete. Artifacts written to run folder.")
        sys.exit(0)

    # Live mode — wait for Ctrl+C
    print("Backend running. Press Ctrl+C to stop.")

    stop_requested = False

    def _handle_signal(signum, frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)
    # Windows: CTRL_BREAK_EVENT triggers SIGBREAK, used by test harness
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, _handle_signal)

    try:
        while not stop_requested:
            from python_radio.safety import shutdown_requested
            if shutdown_requested():
                break
            health = controller.get_health()
            for name, status in health.items():
                if status.state.value != "running":
                    print(f"[HEALTH] {name}: {status.state.value}"
                          f"{' — ' + status.error_message if status.error_message else ''}")

            # Write metrics snapshot and print summary
            controller.write_metrics_snapshot()
            snap = controller.metrics_snapshot(include_packet_evidence=False)
            if controller.auto_stop_requested:
                print("[AUTO-STOP] Synthetic run completed; stopping SDR safely.")
                stop_requested = True
            n_ber = len(snap["ber_series"])
            avg = snap["average_ber"]
            supp = snap.get("suppression", {})
            n_proc = supp.get("total_processed", 0)
            n_supp = supp.get("total_suppressed", 0)
            avg_str = f"{avg:.6f}" if avg is not None else "n/a"
            print(f"[METRICS] seq={snap['snapshot_seq']}  "
                  f"frames={n_proc}  ber_computed={n_ber}  "
                  f"avg_ber={avg_str}  suppressed={n_supp}")

            # FrameSequencer diagnostics
            fi = snap.get("diag_foreign_ignored", 0)
            se = snap.get("diag_same_enc_flushed", 0)
            ss = snap.get("diag_symbols_skipped", 0)
            if fi or se or ss:
                print(f"[FSEQ] foreign_ignored={fi}  same_enc_flushed={se}  symbols_skipped={ss}")

            # Lock-mode diagnostics
            lk_e = snap.get("diag_lock_entered", 0)
            lk_i = snap.get("diag_lock_starts_ignored", 0)
            lk_c = snap.get("diag_lock_completed", 0)
            lk_f = snap.get("diag_lock_failed", 0)
            if lk_e or lk_i or lk_c or lk_f:
                print(f"[LOCK] entered={lk_e}  ignored={lk_i}  completed={lk_c}  failed={lk_f}")

            # Suppression breakdown
            reasons = supp.get("suppression_reasons", {})
            if reasons:
                parts = [f"{k}={v}" for k, v in sorted(reasons.items()) if v > 0]
                if parts:
                    print(f"[SUPPRESS] {', '.join(parts)}")

            # Header identity diagnostic summary
            hdr = snap.get("header_stats")
            if hdr and hdr.get("total", 0) > 0:
                sv = hdr["signal_valid_count"]
                si = hdr["signal_invalid_count"]
                cm = hdr.get("codebook_matched_count", 0)
                bl = hdr.get("ber_low_count", 0)
                bh = hdr.get("ber_high_count", 0)
                print(f"[IDENTITY] valid={sv}  invalid={si}  "
                      f"cb_matched={cm}  ber_low={bl}  ber_high={bh}")

                cb_entries = hdr.get("codebook_entries", [])
                cb_set = {(e["encoding"], e["frame_bytes"]) for e in cb_entries}

                for p in hdr.get("top_pairs", [])[:8]:
                    in_cb = "Y" if (p["encoding"], p["frame_bytes"]) in cb_set else "N"
                    print(f"  enc={p['encoding']}  bytes={p['frame_bytes']}  "
                          f"count={p['count']}  codebook={in_cb}")

            time.sleep(0.5)
    except KeyboardInterrupt:
        pass

    print("\nStopping session...")
    controller.stop_session()

    # Write terminal snapshot so viewer can detect clean stop
    controller.write_metrics_snapshot()

    print(f"State: {controller.state.value.upper()}")
    print("Session complete.")


def main() -> None:
    def interrupt_startup(*_):
        raise KeyboardInterrupt
    for name in ('SIGTERM', 'SIGBREAK'):
        signum = getattr(signal, name, None)
        if signum is not None:
            signal.signal(signum, interrupt_startup)
    try:
        _main()
    finally:
        if _active_controller is not None:
            _active_controller.stop_session()


if __name__ == "__main__":
    main()
