"""Run the existing SDR evidence scan with an explicit pilot residual basis."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
import signal
import socket
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _set_initial_noise_hint(controller, value):
    """Configure acquisition after channel environment settings are applied."""
    original=controller._tune_noise_for_target_effective_snr
    def hinted(target_snr,initial_noise_snr_db=None,**kwargs):
        return original(target_snr,
                        initial_noise_snr_db=value if initial_noise_snr_db is None else initial_noise_snr_db,
                        **kwargs)
    controller._tune_noise_for_target_effective_snr=hinted


def wait_for_pluto_ssh(host, *, timeout_s=30.0, retry_delay_s=1.0):
    """Allow a rebooting Pluto to finish booting; never start RF here."""
    deadline = time.monotonic() + timeout_s
    last_error = None
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, 22), timeout=min(2.0, max(0.01, deadline-time.monotonic()))):
                return
        except OSError as exc:
            if last_error is None:
                print(f"WAITING_FOR_PLUTO host={host}:22 timeout_s={timeout_s:g}", flush=True)
            last_error = exc
            remaining = deadline-time.monotonic()
            if remaining > 0:
                time.sleep(min(retry_delay_s, remaining))
    raise RuntimeError(
        f"Pluto SSH is unavailable at {host}:22 after {timeout_s:g}s; "
        "edge_udp cannot start. Check the SDR link/power and retry the saved sweep."
    ) from last_error


def _open_live_dashboard(run: Path | None, modulation: str):
    """Open a display-only GUI that follows an externally managed scan."""
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QApplication, QLabel

    if QApplication.instance() is None:
        QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
        QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication.instance() or QApplication([])
    app.setStyle("Fusion")

    splash = QLabel("Preparing SDR dashboard...", None, Qt.Window)
    splash.setWindowTitle("Automatic SDR Scan")
    splash.setStyleSheet(
        "background: #f0f2f5; color: #1555bc; padding: 28px; "
        "font: bold 16pt 'Segoe UI';"
    )
    splash.resize(380, 105)
    screen = app.primaryScreen()
    if screen is not None:
        bounds = screen.availableGeometry()
        splash.move(bounds.center().x() - 190, bounds.center().y() - 52)
    splash.show()
    splash.raise_()
    app.processEvents()

    from gui.scale import init_ui_scale
    init_ui_scale()
    from gui.main_window import MainWindow

    window = MainWindow()
    window._display_only_dashboard = True
    window.setWindowTitle(
        f"Live CNN-BONG | {modulation.upper()} | reference BONG recorded separately"
    )
    window._run_folder = run
    window._tx_control_file = run / "tx_control.json" if run is not None else None
    window._active_modulation_label = window._modulation_filename_label(
        modulation
    )
    # This window follows a scan process it did not launch, so it must remain
    # display-only instead of offering MainWindow's interactive auto-restart.
    window._live_modulation_switching_enabled = False
    window._warmup_complete = True
    window._warmup_start_time = None
    window._last_synthetic_scan_status = None
    window._control_strip.show_recorded_modulation(modulation)
    window._control_strip.set_modulation_control_enabled(False)
    window._control_strip.set_model_control_enabled(False)
    window._control_strip.set_frequency_control_enabled(False)
    window._control_strip.set_source_controls_enabled(False)
    window._top_cards.start_stop.set_state("running")
    window._top_cards.start_stop.btn_start.setEnabled(False)
    window._top_cards.start_stop.btn_stop.setEnabled(False)
    window._top_cards.start_stop.btn_calibrate.setEnabled(False)
    window._timing_panel.set_tx_power_enabled(False)
    window._timing_panel.set_rx_gain_enabled(False)
    window._timing_panel.set_ltf_threshold_enabled(False)
    window._top_cards.action_buttons.set_synthetic_noise_scan_active(True)
    if run is not None:
        window._channel_panel.set_run_folder(run)
    window._channel_panel.set_controls_enabled(False)
    if run is not None:
        window._poller.set_run_folder(run)
        window._poller.start()

    screen = app.primaryScreen()
    if screen is not None:
        available = screen.availableGeometry()
        margin_x = max(24, int(available.width() * 0.04))
        margin_y = max(24, int(available.height() * 0.04))
        window.resize(
            available.width() - 2 * margin_x,
            available.height() - 2 * margin_y,
        )
        window.move(available.x() + margin_x, available.y() + margin_y)
    else:
        window.resize(1440, 900)
    window.show()
    window.raise_()
    window.activateWindow()
    app.processEvents()
    splash.close()
    return app, window


def _attach_live_dashboard(window, run: Path) -> None:
    """Connect an already visible dashboard to the started SDR run."""
    window._run_folder = run
    window._tx_control_file = run / "tx_control.json"
    window._channel_panel.set_run_folder(run)
    window._poller.set_run_folder(run)
    window._poller.start()


def _pump_gui_events(app, duration_s: float = 0.0) -> None:
    """Keep the manually hosted Qt dashboard responsive."""
    if app is None:
        return
    deadline = time.monotonic() + max(0.0, float(duration_s))
    while True:
        app.processEvents()
        if time.monotonic() >= deadline:
            break
        time.sleep(0.02)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rf-connection", choices=("unrecorded", "cable_loopback", "ota"),
                        default="unrecorded")
    parser.add_argument("--rf-description", help="operator-recorded physical link details")
    parser.add_argument(
        "--basis",
        choices=("linear_phase_real_nonlinear",),
        required=True,
    )
    parser.add_argument(
        "--bong-optimizer",
        choices=("bong",),
        default="bong",
        help="Diagonal or full-covariance BONG for the pilot residual only.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs/receiver.json",
        help="session configuration (default: configs/receiver.json)",
    )
    parser.add_argument(
        "--modulation",
        choices=("bpsk_1_2", "qpsk_1_2", "qam16_1_2", "qam64_2_3"),
        help=(
            "Override the modulation in --config while retaining the same "
            "radio, payload, channel, and scan settings."
        ),
    )
    parser.add_argument("--timeout", type=float, default=1500.0)
    parser.add_argument('--initial-noise-snr',type=float,
                        help='initial AWGN control hint; final measured-SNR checks remain enabled')
    parser.add_argument(
        "--show-gui", action="store_true",
        help="show a live display-only dashboard while the automatic scan runs",
    )
    parser.add_argument(
        "--parallel-pilot-processes", action="store_true",
        help="run BONG and one-step SGD in separate ordered CPU processes",
    )
    parser.add_argument(
        "--equalizer-architecture", choices=("legacy",),
        default=None,
        help="AI receiver path used during the live scan",
    )
    parser.add_argument(
        "--stress-profile",
        choices=("standard", "hard_nonlinear_interference", "gui_nlos50", "propagation_only"),
        default="standard",
    )
    parser.add_argument("--nonlinear-evm", type=float)
    parser.add_argument("--nonlinear-ampm", type=float)
    parser.add_argument("--nonlinear-memory", type=int)
    parser.add_argument("--interference-sir", type=float)
    parser.add_argument("--interference-tone", type=float, default=7.25)
    parser.add_argument("--channel-seed", type=int, default=80211)
    parser.add_argument("--channel-profile", choices=("residential_los", "small_office_nlos", "typical_office_nlos", "home_tgn_b", "office_tgn_d", "industrial_warehouse_tgn_e"), default="typical_office_nlos")
    parser.add_argument("--fading-mode", choices=("static", "block_rayleigh"), default="block_rayleigh")
    parser.add_argument(
        "--channel-evolution-alpha", type=float,
        help="previous-channel weight per packet block (0=new draw, 1=fixed); "
             "overrides the stress-profile default",
    )
    parser.add_argument("--samples-per-point", type=int, default=100)
    parser.add_argument(
        "--tx-rate-pps", type=float,
        help="real TX packet rate; default comes from the session config",
    )
    parser.add_argument(
        "--stop-after-points", type=int, default=0,
        help="complete after this many valid SNR points (0 runs the full scan)",
    )
    parser.add_argument(
        "--end-bler", type=float,
        help="classical BLER safety endpoint; all-method threshold bracketing may stop sooner",
    )
    parser.add_argument(
        "--start-target-snr", type=float,
        help="high-SNR shoulder to measure before descending through the BLER waterfall",
    )
    parser.add_argument(
        "--payload-count", type=int, default=1, choices=(1, 2, 3, 4),
        help="number of distinct payload identities and PSDU lengths per point",
    )
    parser.add_argument(
        "--psdu-bytes", type=int, choices=(138, 188, 239, 512, 1024, 1500),
        help="use one fixed PSDU length for every packet in this SDR run",
    )
    parser.add_argument(
        "--link-id", default="plutoplus_link_a",
        help="stable identifier for the physical SDR/radio path",
    )
    parser.add_argument(
        "--ltf-qpsk-alpha", type=float, default=0.01,
        help="QPSK packet-level LTF BONG step size (offline-tuned default: 0.01)",
    )
    parser.add_argument("--ltf-qam16-residual-strength", type=float, default=0.10)
    parser.add_argument("--ltf-qam16-validation-tolerance", type=float, default=0.02)
    parser.add_argument("--ltf-qam16-clean-snr", type=float, default=35.0)
    parser.add_argument(
        "--qam16-bong-phase-strength", type=float,
        help="BONG 16-QAM phase floor (default: existing environment or 0.50)",
    )
    parser.add_argument(
        "--qam16-bong-phase-adaptive-max", type=float,
        help="pilot-confidence gated phase ceiling (default: phase floor)",
    )
    parser.add_argument(
        "--qam16-bong-pilot-mode",
        choices=("learned_phase", "direct_cpe_residual_slope"),
        default="direct_cpe_residual_slope",
        help=(
            "16-QAM BONG pilot application mode "
            "(default: direct CPE plus bounded residual slope)"
        ),
    )
    parser.add_argument(
        "--require-matched-telemetry", action="store_true",
        help="exclude packets without exact waveform timestamp provenance",
    )
    parser.add_argument(
        "--require-payload-crossings", action="store_true",
        help="continue the scan until every payload/method reaches 20 percent BLER",
    )
    parser.add_argument(
        "--require-threshold-brackets", action="store_true",
        help="require each method to cross 10, 15, and 20 percent BLER in measured SNR",
    )
    parser.add_argument(
        "--min-trigger-rate-fraction", type=float, default=0.0,
        help="minimum observed frame-gate trigger rate divided by configured TX rate",
    )
    args = parser.parse_args()
    if args.initial_noise_snr is not None and not 0 <= args.initial_noise_snr <= 60:
        parser.error('--initial-noise-snr must be in [0,60] dB')
    if not 0.0 <= args.min_trigger_rate_fraction <= 1.0:
        parser.error("--min-trigger-rate-fraction must be from 0 to 1")
    if args.samples_per_point <= 0:
        parser.error("--samples-per-point must be positive")
    if args.tx_rate_pps is not None and args.tx_rate_pps <= 0:
        parser.error("--tx-rate-pps must be positive")
    if args.stop_after_points < 0:
        parser.error("--stop-after-points must be nonnegative")
    if args.psdu_bytes is not None and args.payload_count != 1:
        parser.error("--psdu-bytes requires --payload-count 1")
    from backend.synthetic_scan_settings import SCAN_MAX_SNR_DB
    if args.start_target_snr is not None and not 0.0 <= args.start_target_snr <= SCAN_MAX_SNR_DB:
        parser.error(f"--start-target-snr must be in [0, {SCAN_MAX_SNR_DB:g}] dB")
    if not args.link_id.strip():
        parser.error("--link-id must not be empty")
    if args.ltf_qpsk_alpha <= 0.0:
        parser.error("--ltf-qpsk-alpha must be positive")
    if not 0.0 <= args.ltf_qam16_residual_strength <= 1.0:
        parser.error("--ltf-qam16-residual-strength must be in [0, 1]")
    if not 0.0 <= args.ltf_qam16_validation_tolerance <= 1.0:
        parser.error("--ltf-qam16-validation-tolerance must be in [0, 1]")
    phase_floor = (
        args.qam16_bong_phase_strength
        if args.qam16_bong_phase_strength is not None
        else float(os.environ.get("WIFI_PILOT_BONG_QAM16_PHASE_STRENGTH", "0.50"))
    )
    phase_max = (
        args.qam16_bong_phase_adaptive_max
        if args.qam16_bong_phase_adaptive_max is not None
        else phase_floor
    )
    if not 0.0 <= phase_floor <= phase_max <= 1.0:
        parser.error("BONG 16-QAM phase floor/max must satisfy 0 <= floor <= max <= 1")
    if args.stress_profile == "hard_nonlinear_interference":
        if args.nonlinear_evm is None:
            args.nonlinear_evm = 4.0
        if args.nonlinear_ampm is None:
            args.nonlinear_ampm = 8.0
        if args.nonlinear_memory is None:
            args.nonlinear_memory = 2
        if args.interference_sir is None:
            args.interference_sir = 24.0
    elif args.stress_profile in ("gui_nlos50", "propagation_only"):
        args.nonlinear_evm = 0.0
        args.nonlinear_ampm = 0.0
        args.nonlinear_memory = 0
        args.interference_sir = None
    coherence_packets = 1
    channel_evolution_alpha = (
        args.channel_evolution_alpha
        if args.channel_evolution_alpha is not None else
        (0.90 if args.stress_profile == "gui_nlos50" else 0.10)
    )
    if not 0.0 <= channel_evolution_alpha <= 1.0:
        parser.error("--channel-evolution-alpha must be between 0 and 1")
    if args.parallel_pilot_processes:
        os.environ["WIFI_PARALLEL_PILOT_PROCESSES"] = "1"
    # Give post-sync processing separate cores on hosts with enough capacity.
    # Explicit legacy overrides remain available for controlled A/B checks.
    os.environ.setdefault("WIFI_RX_AFFINITY", "isolated")
    os.environ.setdefault("WIFI_RX_SCHEDULER", "low_latency")
    os.chdir(ROOT)
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["WIFI_PILOT_BONG_OPTIMIZER"] = args.bong_optimizer
    os.environ["WIFI_PILOT_RESIDUAL_BASIS"] = args.basis
    os.environ["WIFI_PILOT_BONG_PACKET_RETENTION"] = "0.10"
    os.environ["WIFI_PILOT_BONG_QAM16_PHASE_STRENGTH"] = str(phase_floor)
    os.environ["WIFI_PILOT_BONG_QAM16_PHASE_ADAPTIVE_MAX_STRENGTH"] = str(
        phase_max
    )
    os.environ["WIFI_PILOT_BONG_QAM16_PILOT_MODE"] = args.qam16_bong_pilot_mode
    os.environ["WIFI_LTF_QPSK_ALPHA"] = str(args.ltf_qpsk_alpha)
    os.environ["WIFI_LTF_16QAM_RESIDUAL_STRENGTH"] = str(
        args.ltf_qam16_residual_strength
    )
    os.environ["WIFI_LTF_16QAM_VALIDATION_TOLERANCE"] = str(
        args.ltf_qam16_validation_tolerance
    )
    os.environ["WIFI_LTF_16QAM_CLEAN_SNR_DB"] = str(args.ltf_qam16_clean_snr)
    os.environ["PLUTO_RX_TRANSPORT"] = "edge_udp"
    os.environ["PLUTO_REQUIRE_EDGE_UDP"] = "1"
    environment_overrides = {
        "WIFI_SYNTHETIC_SCAN_NONLINEAR_EVM_PCT": args.nonlinear_evm,
        "WIFI_SYNTHETIC_SCAN_NONLINEAR_AMPM_DEG": args.nonlinear_ampm,
        "WIFI_SYNTHETIC_SCAN_NONLINEAR_MEMORY_DEPTH": args.nonlinear_memory,
        "WIFI_SYNTHETIC_SCAN_INTERFERENCE_SIR_DB": args.interference_sir,
        "WIFI_SYNTHETIC_SCAN_INTERFERENCE_TONE_OFFSET": args.interference_tone,
        "WIFI_SYNTHETIC_SCAN_CHANNEL_SEED": args.channel_seed,
        "WIFI_SYNTHETIC_SCAN_FADING_MODE": args.fading_mode,
        "WIFI_SYNTHETIC_SCAN_CHANNEL_PROFILE": args.channel_profile,
        "WIFI_SYNTHETIC_SCAN_SAMPLE_COUNT": args.samples_per_point,
        "WIFI_SYNTHETIC_SCAN_MAX_POINTS": args.stop_after_points,
        "WIFI_SYNTHETIC_SCAN_END_BLER": args.end_bler,
        "WIFI_SYNTHETIC_SCAN_START_SNR_DB": args.start_target_snr,
        "WIFI_SYNTHETIC_SCAN_REQUIRE_MATCHED_TELEMETRY": (
            "1" if args.require_matched_telemetry else "0"
        ),
        "WIFI_SYNTHETIC_SCAN_REQUIRE_PAYLOAD_CROSSINGS": (
            "1" if args.require_payload_crossings else "0"
        ),
        "WIFI_SYNTHETIC_SCAN_REQUIRE_THRESHOLD_BRACKETS": (
            "1" if args.require_threshold_brackets else "0"
        ),
        "WIFI_SYNTHETIC_SCAN_MIN_TRIGGER_RATE_FRACTION": (
            args.min_trigger_rate_fraction
        ),
    }
    for name, value in environment_overrides.items():
        if value is not None:
            os.environ[name] = str(value)

    from backend.__main__ import _load_session_config, _set_cpu_affinity
    from backend.controller import BackendController
    from contracts.hardware import PLUTO_HOST

    output = ROOT / "reports/scans"
    output.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    log_path = output / f"{stamp}_{args.basis}_{args.bong_optimizer}.log"
    logging.basicConfig(level=logging.INFO, filename=log_path, encoding="utf-8",
                        format="%(asctime)s [%(levelname)s %(name)s: %(message)s")
    _set_cpu_affinity()
    config = _load_session_config(args.config)
    if args.equalizer_architecture is not None:
        config.equalizer_architecture = args.equalizer_architecture
    if args.modulation is not None:
        config.modulation = type(config.modulation)(args.modulation)
    if args.tx_rate_pps is not None:
        config.tx_rate_pps = args.tx_rate_pps
    if args.payload_count > 1:
        config.packet_loop_length = args.payload_count
        config.tx_packet_selection = None
        config.tx_packet_repeat_count = 1
        config.tx_same_length_payloads = False
    if args.psdu_bytes is not None:
        config.packet_loop_length = 1
        config.tx_packet_selection = None
        config.tx_psdu_bytes = args.psdu_bytes
        config.tx_same_length_payloads = True
    config.cnn_pilot_sgd_enabled = True
    controller = BackendController()
    if args.initial_noise_snr is not None:
        _set_initial_noise_hint(controller,args.initial_noise_snr)
    stop_requested = False

    def request_stop(signum, frame):
        nonlocal stop_requested
        stop_requested = True

    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), request_stop)

    run = None
    gui_process = None
    from tools.evidence import runtime_metadata
    from cnn_live.architecture import for_mode
    from ai.online.waveform_pilot import WAVEFORM_PROTOCOL, SIX_TAP_WAVEFORM_PROTOCOL
    six_tap_waveform = os.environ.get("WIFI_DATA_RECEIVER_PROFILE", "legacy") == "six_tap_waveform"
    header_estimator = os.environ.get("WIFI_PILOT_LSIG_CHANNEL_ESTIMATOR", "current")
    waveform_active = six_tap_waveform or (os.environ.get("WIFI_QAM16_DATA_HEAD") in {"waveform_v1", "waveform_v2_guarded", "waveform_v3_fast_guarded"}
                       and config.modulation.value == "qam16_1_2")
    manifest = {
        "receiver_variant": "matched_CNN_SGD_CNN_BONG",
        "method_mapping": {"LS": "LS", "one_step_SGD": "CNN_SGD", "BONG": "CNN_BONG"},
        "cnn_architecture": for_mode(args.modulation),
        "cnn_input": "actual synchronized CP-removed IQ windows; no IFFT reconstruction",
        "runtime_metadata": runtime_metadata(),
        "rf_connection": args.rf_connection,
        "rf_description": args.rf_description,
        "basis": args.basis, "bong_optimizer": args.bong_optimizer,
        "sgd_learning_rate": float(os.environ.get('WIFI_CNN_GD_LR','0.01')),
        "packet_retention": .995 if waveform_active else .10,
        "header_pilot_packet_retention": .10,
        "coherence_packets": coherence_packets,
        "channel_evolution_alpha": channel_evolution_alpha,
        "parallel_pilot_processes": args.parallel_pilot_processes,
        "rx_affinity_mode": os.environ["WIFI_RX_AFFINITY"],
        "rx_scheduler_mode": os.environ["WIFI_RX_SCHEDULER"],
        "channel_seed": args.channel_seed,
        "start_target_snr_db": args.start_target_snr,
        "samples_per_point": args.samples_per_point,
        "configured_tx_rate_pps": config.tx_rate_pps,
        "stop_after_points": args.stop_after_points,
        "payload_count": args.payload_count,
        "psdu_bytes": args.psdu_bytes,
        "qam16_bong_phase_strength": phase_floor,
        "qam16_bong_phase_adaptive_max_strength": phase_max,
        "qam16_bong_pilot_mode": args.qam16_bong_pilot_mode,
        "bpsk_pilot_phase_mode": os.environ.get(
            "WIFI_PILOT_BPSK_PHASE_MODE", "direct"
        ),
        "link_id": args.link_id,
        "ltf_qpsk_alpha": args.ltf_qpsk_alpha,
        "ltf_bong_mode": os.environ.get("WIFI_LTF_BONG_MODE", "cnn"),
        "pilot_ltf_frontend": os.environ.get("WIFI_PILOT_LTF_FRONTEND", "lean"),
        "lsig_packet_policy": os.environ.get("WIFI_LSIG_PACKET_POLICY", "branch_erasure"),
        "lsig_decoder": os.environ.get("WIFI_PILOT_LSIG_DECODER", "legacy"),
        "ls_header_measurement": "post_overlay_weighted_soft_v2",
        "lsig_min_margin": float(os.environ.get("WIFI_PILOT_LSIG_MIN_MARGIN", "0.02")),
        "qam16_data_head": "six_tap_waveform_v4" if six_tap_waveform else os.environ.get("WIFI_QAM16_DATA_HEAD", "retained"),
        "qpsk_phase_mode": "waveform_pilot_cpe" if six_tap_waveform else os.environ.get("WIFI_PILOT_QPSK_PHASE_MODE", "legacy"),
        "bpsk_data_frontend": "six_tap_waveform" if six_tap_waveform else os.environ.get("WIFI_BPSK_DATA_FRONTEND", "current"),
        "bpsk_header_frontend": header_estimator,
        "data_receiver_profile": os.environ.get("WIFI_DATA_RECEIVER_PROFILE", "legacy"),
        "lsig_channel_estimator": header_estimator,
        "waveform_protocol": (SIX_TAP_WAVEFORM_PROTOCOL if six_tap_waveform else WAVEFORM_PROTOCOL) if waveform_active else None,
        "noise_rng_policy": "dedicated_seeded_per_frame_v1",
        "data_decoder": os.environ.get("WIFI_DATA_DECODER", "hard"),
        "refinement_policies": {k:os.environ.get(k) for k in ['WIFI_DATA_CONFIDENCE','WIFI_BONG_TRACKING','WIFI_64QAM_INVERSE_CAP','WIFI_64QAM_RESIDUAL_CLIP','WIFI_NEURAL_CALIBRATION','WIFI_CONFIDENCE_UNCERTAINTY']},
        "qam64_data_ltf_taps": int(os.environ.get("WIFI_64QAM_LTF_TAPS", "6")),
        "lsig_diagnostics_file": "lsig_hypotheses.jsonl",
        "ltf_lean_policy": (
            "All adaptive DATA: six-tap LTF; PSK lambda=0.04; 16-QAM repeated-LTF noise regularization; adaptive L-SIG: " + header_estimator
            if six_tap_waveform else
            "Shared LS two-LTF Y/H; |H|>0.01 guard; no Lean regularization or clipping"
            if os.environ.get("WIFI_PILOT_LTF_FRONTEND", "lean") == "ls" else
            ("BPSK header: raw; BPSK DATA: " + os.environ.get("WIFI_BPSK_DATA_FRONTEND", "current")
             + "; QPSK: neighbor_15; 16-QAM: raw")
            if os.environ.get("WIFI_LTF_BONG_MODE", "cnn") == "lean" else None
        ),
        "ltf_qam16_residual_strength": args.ltf_qam16_residual_strength,
        "ltf_qam16_validation_tolerance": (
            args.ltf_qam16_validation_tolerance
        ),
        "ltf_qam16_clean_snr_db": args.ltf_qam16_clean_snr,
        "require_matched_telemetry": args.require_matched_telemetry,
        "require_threshold_brackets": args.require_threshold_brackets,
        "stress_profile": args.stress_profile,
        "nonlinear_evm_pct": args.nonlinear_evm,
        "channel_profile": args.channel_profile,
        "fading_mode": args.fading_mode,
        "nonlinear_ampm_deg": args.nonlinear_ampm,
        "nonlinear_memory_depth": args.nonlinear_memory,
        "interference_sir_db": args.interference_sir,
        "interference_tone_offset_subcarriers": args.interference_tone,
        "config_path": str(args.config.resolve()),
        "effective_modulation": config.modulation.value,
        "config": json.loads(args.config.read_text(encoding="utf-8")),
        "console_log": str(log_path), "status": "starting",
        "source_sha256": {
            name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in (
                "ai/online/pilot_regression_bong.py", "ai/online/ltf_inverse_bong.py",
                "ai/online/lean_ltf_observer.py", "ai/online/waveform_pilot.py",
                "python_rx/channel.py",
                "python_rx/transport.py", "python_rx/runtime.py", "python_rx/phy.py",
                "backend/ai_bridge.py", "backend/controller.py",
                "backend/parallel_pilot.py",
                "backend/cpu_placement.py",
                "python_radio/safety.py", "tx/runtime.py", "tx/python_transmitter.py", "tx/launcher.py",
                "ai/models/bong_baseline/checkpoints/live.npz",
            )
        },
    }
    manifest_path = output / (
        f"{stamp}_{args.basis}_{args.bong_optimizer}.json"
    )
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    try:
        if args.show_gui:
            print("LIVE_GUI=initializing before SDR startup", flush=True)
            try:
                from tools.scan_dashboard_process import ScanDashboardProcess
                gui_process = ScanDashboardProcess(
                    manifest_path.with_suffix(""), config.modulation.value,
                    seed=args.channel_seed,
                )
                manifest["gui_process"] = {
                    "pid": gui_process.process.pid,
                    "timing_file": str(gui_process.status_path),
                    "execution": "separate_process",
                }
            except Exception as exc:
                logging.exception("Could not open the live scan dashboard")
                raise RuntimeError("Live GUI initialization failed") from exc
            print("LIVE_GUI=visible; starting SDR", flush=True)
        wait_for_pluto_ssh(PLUTO_HOST)
        controller.start_session(config)
        run = controller.run_folder
        (run / "pilot_phase_scan_config.json").write_text(
            json.dumps({
                "optimizer": args.bong_optimizer,
                "basis": args.basis,
                "qam16_bong_phase_strength": phase_floor,
                "qam16_bong_phase_adaptive_max_strength": phase_max,
                "qam16_bong_pilot_mode": args.qam16_bong_pilot_mode,
                "qam16_bong_alpha": float(os.environ.get(
                    "WIFI_PILOT_BONG_QAM16_ALPHA", "0.10")),
                "ltf_qpsk_alpha": args.ltf_qpsk_alpha,
                "qpsk_phase_mode": "waveform_pilot_cpe" if six_tap_waveform else os.environ.get("WIFI_PILOT_QPSK_PHASE_MODE", "legacy"),
                "bpsk_data_frontend": "six_tap_waveform" if six_tap_waveform else os.environ.get("WIFI_BPSK_DATA_FRONTEND", "current"),
                "bpsk_header_frontend": header_estimator,
                "data_receiver_profile": os.environ.get("WIFI_DATA_RECEIVER_PROFILE", "legacy"),
                "lsig_channel_estimator": header_estimator,
                "qpsk_data_training_enabled": six_tap_waveform or os.environ.get("WIFI_PILOT_QPSK_PHASE_MODE", "legacy") != "direct_cpe",
                "packet_retention": .995 if waveform_active else .10,
                "header_pilot_packet_retention": .10,
            }, indent=2) + "\n", encoding="utf-8",
        )
        if args.psdu_bytes is not None:
            from metrics.codebook import MAC_OVERHEAD

            plan = controller._tx_plan
            actual_lengths = [
                len(packet.payload_bytes) + MAC_OVERHEAD
                for packet in plan.packet_loop
            ]
            if actual_lengths != [args.psdu_bytes]:
                raise RuntimeError(
                    f"Fixed-PSDU scan requested {args.psdu_bytes} bytes, "
                    f"but TX plan contains {actual_lengths}"
                )
            manifest["effective_psdu_bytes"] = actual_lengths[0]
        manifest["run_folder"] = str(run)
        from tools.evidence import receiver_metadata
        manifest["receiver_metadata"] = receiver_metadata(controller)
        manifest["status"] = "running"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(
            f"RUN_FOLDER={run} BASIS={args.basis} "
            f"BONG_OPTIMIZER={args.bong_optimizer}",
            flush=True,
        )
        if gui_process is not None:
            gui_status = gui_process.attach(run)
            manifest["gui_process"].update(gui_status)
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            print(f"LIVE_GUI=following automatic scan separate_process=true pid={gui_process.process.pid}", flush=True)
        actual = json.loads((run / "txrx_config.json").read_text(encoding="utf-8"))
        if actual["rx_transport"] != "edge_udp":
            raise RuntimeError("Transport differs from required edge_udp run")
        print("RX_TRANSPORT=edge_udp", flush=True)
        controller._set_channel_overlay_config(
            alpha_pct=0, tau=4, noise_snr_db=None, cfo=0.0,
            reset_reason="matched residual comparison",
            channel_profile=args.channel_profile, channel_seed=args.channel_seed,
            fading_mode=args.fading_mode,
            coherence_packets=coherence_packets,
            channel_evolution_alpha=channel_evolution_alpha,
            waveform_emulator_enabled=True,
        )
        controller._synthetic_scan_requested_evolution_alpha = channel_evolution_alpha
        if abs(controller._synthetic_scan_evolution_alpha() - channel_evolution_alpha) > 1e-9:
            raise RuntimeError("Receiver rejected the requested channel evolution alpha")
        controller._start_synthetic_noise_scan()
        deadline = time.monotonic() + args.timeout
        previous = None
        next_snapshot_at = 0.0
        from python_radio.safety import shutdown_requested
        while not stop_requested and not shutdown_requested() and time.monotonic() < deadline:
            controller.get_health()
            if gui_process is not None and gui_process.process.poll() is not None:
                raise RuntimeError(f"Scan dashboard exited unexpectedly; inspect {gui_process.log_path}")
            now = time.monotonic()
            if now >= next_snapshot_at:
                snap = controller.write_metrics_snapshot(include_packet_evidence=False)
                scan = snap.get("ber_snr_scan", {})
                state = (scan.get("status"), len(scan.get("target_snr_db", [])))
                if state != previous:
                    print(json.dumps({"status": state[0], "points": state[1],
                                      "last_target_snr": scan.get("target_snr_db", [])[-1:],
                                      "bong_ber": scan.get("ai", [])[-1:],
                                      "sgd_ber": scan.get("original_cnn", [])[-1:]}), flush=True)
                    previous = state
                if state[0] in {"completed", "incomplete", "stopped"}:
                    manifest["status"] = state[0]
                    manifest["stop_reason"] = scan.get("stop_reason")
                    break
                next_snapshot_at = now + 1.0
            if not controller._ber_scan_thread.is_alive():
                # The worker publishes its final status immediately before it
                # exits.  Re-read it here instead of waiting for the next
                # one-second snapshot tick and misreporting a normal
                # incomplete/stopped result as a worker crash.
                snap = controller.write_metrics_snapshot(include_packet_evidence=False)
                scan = snap.get("ber_snr_scan", {})
                final_status = scan.get("status")
                if final_status in {"completed", "incomplete", "stopped"}:
                    manifest["status"] = final_status
                    manifest["stop_reason"] = scan.get("stop_reason")
                    break
                raise RuntimeError("Scan worker exited without a final status")
            time.sleep(0.05)
        else:
            manifest["status"] = "interrupted" if stop_requested or shutdown_requested() else "timeout"
    except Exception as exc:
        manifest["status"] = "error"
        manifest["error"] = repr(exc)
        if controller.run_folder is not None:
            manifest["run_folder"] = str(controller.run_folder)
        logging.exception("SDR comparison failed")
        raise
    finally:
        from contracts.enums import SessionState
        if controller.state != SessionState.IDLE or getattr(controller, "_radio_lease", None) is not None:
            controller.stop_session()
        if run is not None:
            controller.write_metrics_snapshot(include_packet_evidence=True)
            # An endpoint-limited scan still has a complete physical run and
            # valid collected points. Finalize its RF-slot evidence as well so
            # the sweep can report the real threshold limit.
            if manifest["status"] in {"completed", "incomplete"}:
                try:
                    from backend.tx_slot_finalizer import finalize_run

                    slot_result = finalize_run(run)
                    slot_path = run / "packet_slot_fec_evidence.json"
                    slot_tmp = slot_path.with_suffix(".tmp")
                    slot_tmp.write_text(
                        json.dumps(slot_result, indent=2) + "\n",
                        encoding="utf-8",
                    )
                    slot_tmp.replace(slot_path)
                    valid_points = sum(
                        bool(point.get("valid"))
                        for point in slot_result["points"]
                    )
                    manifest["packet_slot_fec_evidence"] = str(slot_path)
                    manifest["packet_slot_fec_valid_points"] = valid_points
                    print(
                        f"PACKET_SLOT_FEC={slot_path} "
                        f"VALID={valid_points}/{len(slot_result['points'])}",
                        flush=True,
                    )
                except Exception as exc:
                    # Preserve the scan result and make a separate measurement
                    # failure visible instead of silently omitting the ledger.
                    manifest["packet_slot_fec_error"] = repr(exc)
                    logging.exception("Packet-slot FEC finalization failed")
                    print(f"PACKET_SLOT_FEC_ERROR={exc!r}", flush=True)
        if gui_process is not None:
            try:
                manifest["gui_process"].update(gui_process.close())
                saved_gui = manifest["gui_process"].get("gui_screenshot")
                if saved_gui:
                    print(f"GUI_SAVED={saved_gui}", flush=True)
                else:
                    manifest["gui_capture_error"] = manifest["gui_process"].get(
                        "gui_screenshot_error", "dashboard did not save its final image",
                    )
            except Exception:
                logging.exception("Failed to finalize the dashboard process")
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"RESULT={manifest_path} STATUS={manifest['status']}", flush=True)
    return 0 if manifest["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
