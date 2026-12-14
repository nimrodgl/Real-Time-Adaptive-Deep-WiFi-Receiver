#!/usr/bin/env python3
"""
Radio setup tool — automated RF link calibration for cable or OTA operation.

Runs a sequence of short tests to find working TX/RX gain settings and sync
threshold, then exports a SessionConfig JSON ready for the backend or
recording_session.py.

Modes:
  cable  — high TX attenuation (60 dB), low RX gain (20 dB), tight threshold
  ota    — sweeps TX attenuation down / RX gain up until signal is in the
           target power window, then tunes sync threshold

Usage:
    python tools/setup_radio.py --mode cable
    python tools/setup_radio.py --mode ota [--freq 2412000000] [--distance close]
    python tools/setup_radio.py --mode ota --output tools/_ota_config.json
"""

import os as _os
_os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
_os.environ.setdefault("MKL_NUM_THREADS", "1")
_os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import math
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from contracts.hardware import (
    PLUTO_RX_GAIN_MAX_DB,
    PLUTO_RX_GAIN_MIN_DB,
    PLUTO_TX_ATTENUATION_MAX_DB,
    PLUTO_TX_ATTENUATION_MIN_DB,
)

TARGET_POWER_LOW = -50.0   # dBFS — lower bound of good-signal window
TARGET_POWER_HIGH = -20.0  # dBFS — upper bound (avoid saturation)
CAPTURE_LEN = 32768
CYCLIC_DMA_MAX_SAMPLES = 8_000_000
DEFAULT_PACKET_LOOP_LENGTH = 8
GAIN_RELIABLE_COMPLETION_RATIO = 0.90

CABLE_DEFAULTS = {
    "tx_attenuation_db": 60.0,
    "rx_gain_db": 20.0,
    "sync_short_threshold": 0.56,
}

OTA_DISTANCE_PRESETS = {
    "close": {"tx_atten_start": 30.0, "rx_gain_start": 25.0},
    "medium": {"tx_atten_start": 15.0, "rx_gain_start": 30.0},
    "far": {"tx_atten_start": 5.0, "rx_gain_start": 40.0},
}


def _minimum_safe_pps(sample_rate_hz: float,
                      packet_loop_length: int = DEFAULT_PACKET_LOOP_LENGTH) -> float:
    return float(sample_rate_hz) * float(packet_loop_length) / float(CYCLIC_DMA_MAX_SAMPLES)


def _clamp_safe_pps(sample_rate_hz: float, pps: float,
                    packet_loop_length: int = DEFAULT_PACKET_LOOP_LENGTH) -> float:
    return max(float(pps), _minimum_safe_pps(sample_rate_hz, packet_loop_length))


def _gain_candidate_sort_key(result: dict, expected_packets: float) -> tuple:
    """Prefer RF quality only after a gain point reliably detects packets."""
    det = result.get("det", {})
    processed = int(det.get("bundles_complete", 0))
    reliable_min = max(1, math.ceil(expected_packets * GAIN_RELIABLE_COMPLETION_RATIO))
    reliable = processed >= reliable_min
    score = float(result.get("score", 0.0))
    snr_db = det.get("snr_estimate_db")
    try:
        snr_db = float(snr_db)
    except (TypeError, ValueError):
        snr_db = float("-inf")
    if not math.isfinite(snr_db):
        snr_db = float("-inf")

    if reliable:
        return (1, snr_db, score)
    return (0, score, snr_db)


def _build_parser():
    p = argparse.ArgumentParser(description="Radio setup — RF link calibration")
    p.add_argument("--mode", required=True, choices=["cable", "ota", "auto"],
                   help="Setup mode: cable, ota (with --distance), or auto (full sweep)")
    p.add_argument("--freq", type=float, default=2_412_000_000,
                   help="Carrier frequency in Hz (default: 2412 MHz / ch 1)")
    p.add_argument("--sample-rate", type=float, default=5_000_000,
                   help="Sample rate in Hz (default: 5 MSPS)")
    p.add_argument("--distance", choices=["close", "medium", "far"], default="close",
                   help="OTA distance hint for initial gain (default: close)")
    p.add_argument("--output", type=str, default=None,
                   help="Output path for SessionConfig JSON")
    p.add_argument("--modulation", default="bpsk_1_2",
                   choices=["bpsk_1_2", "qpsk_1_2", "qpsk_3_4", "qam16_1_2"],
                   help="Modulation for test sessions (default: bpsk_1_2)")
    p.add_argument("--pps", type=float, default=10.0,
                   help="TX packet rate for detection tests (default: 10)")
    return p


def measure_power(uri,lo_hz,sample_rate_hz,gain_mode,gain_db):
    """Standalone direct-libiio measurement; live RX uses ARM UDP."""
    from python_rx.iio_capture import measure_power as capture
    try:
        return capture(uri,lo_hz,sample_rate_hz,gain_mode,gain_db,CAPTURE_LEN)
    except Exception as exc:
        print(f"[SETUP] Direct IIO power measurement failed: {exc}")
        return None


def run_detection_test(tx_atten_db: float, rx_gain_db: float,
                       freq_hz: float, sample_rate_hz: float,
                       threshold: float, pps: float,
                       duration_s: float = 8.0) -> dict:
    """Run a short backend session and count detected frames.

    Uses the full BackendController so that TX payload is properly generated
    and the combined flowgraph has packets to transmit.
    """
    import shutil
    from contracts.enums import SessionMode, ModulationMode
    from contracts.models import SessionConfig
    from backend.controller import BackendController

    safe_pps = _clamp_safe_pps(sample_rate_hz, pps)
    if safe_pps > float(pps):
        print(
            f"[SETUP] Detection test raised tx_rate_pps from {pps:.2f} to "
            f"{safe_pps:.2f} to satisfy cyclic DMA startup limits.",
            flush=True,
        )

    ctrl = BackendController()
    cfg = SessionConfig(
        session_id="",
        mode=SessionMode.LIVE,
        modulation=ModulationMode.BPSK_1_2,
        carrier_freq_hz=freq_hz,
        sample_rate_hz=sample_rate_hz,
        tx_gain_db=-tx_atten_db,
        rx_gain_db=rx_gain_db,
        tx_rate_pps=safe_pps,
        packet_loop_length=DEFAULT_PACKET_LOOP_LENGTH,
        frame_lock_mode=True,
        rx_gain_mode="manual",
        sync_short_threshold=threshold,
    )

    result = {"tx_expected": int(safe_pps * duration_s)}
    run_folder = None
    try:
        import io, contextlib
        with contextlib.redirect_stdout(io.StringIO()):
            ctrl.start_session(cfg)
        time.sleep(duration_s)
        ctrl.write_metrics_snapshot()
        snap = ctrl.metrics_snapshot()

        supp = snap.get("suppression", {})
        result["total_processed"] = supp.get("total_processed", 0)
        result["total_suppressed"] = supp.get("total_suppressed", 0)
        result["paired"] = len(snap.get("paired_ber_series", []))
        result["average_ber"] = snap.get("average_ber")
        result["ai_packets"] = snap.get("ai_packets_processed", 0)

        result["foreign_ignored"] = snap.get("diag_foreign_ignored", 0)
        result["lock_entered"] = snap.get("diag_lock_entered", 0)
        result["lock_completed"] = snap.get("diag_lock_completed", 0)
        result["lock_failed"] = snap.get("diag_lock_failed", 0)

        # Read flowgraph-level diag if available
        run_folder = ctrl.run_folder
        if run_folder:
            diag_path = Path(run_folder) / "txrx_diag.json"
            if diag_path.exists():
                try:
                    diag = json.loads(diag_path.read_text(encoding="utf-8"))
                    result["wifi_starts"] = diag.get("wifi_starts", 0)
                    result["gate_passed"] = diag.get("gate_passed", 0)
                    result["bundles_complete"] = diag.get("bundles_complete", 0)
                    result["bundles_incomplete"] = diag.get("bundles_incomplete", 0)
                    result["decode_count"] = diag.get("decode_export_count", 0)
                except Exception:
                    pass
    except Exception as e:
        result["error"] = str(e)
    finally:
        try:
            ctrl.stop_session()
        except Exception:
            pass
        time.sleep(2)
        if run_folder is None:
            run_folder = ctrl.run_folder
        if run_folder and Path(run_folder).exists():
            shutil.rmtree(run_folder, ignore_errors=True)

    return result


def _print_detection_result(det: dict, pps: float, duration_s: float):
    """Print a detection chain summary from a detection test result."""
    tx_expected = int(pps * duration_s)

    if det.get("error"):
        print(f"[SETUP] ERROR: {det['error']}")
        return

    print(f"[SETUP] Detection chain ({duration_s:.0f}s at {pps} pps):")
    print(f"  TX expected:      ~{tx_expected} packets")

    wifi_starts = det.get("wifi_starts")
    gate_passed = det.get("gate_passed")
    bundles_c = det.get("bundles_complete", 0)
    bundles_i = det.get("bundles_incomplete", 0)
    total_proc = det.get("total_processed", 0)
    foreign = det.get("foreign_ignored", 0)
    lock_ent = det.get("lock_entered", 0)
    lock_comp = det.get("lock_completed", 0)
    lock_fail = det.get("lock_failed", 0)
    paired = det.get("paired", 0)
    decode = det.get("decode_count")

    if wifi_starts is not None:
        print(f"  sync_short hits:  {wifi_starts}")
    if gate_passed is not None:
        print(f"  gate passed:      {gate_passed}")
    if bundles_c or bundles_i:
        print(f"  bundles:          {bundles_c} complete, {bundles_i} incomplete")
    if foreign:
        print(f"  foreign ignored:  {foreign}")
    if lock_ent:
        print(f"  lock mode:        {lock_ent} entered, {lock_comp} completed, {lock_fail} failed")
    print(f"  metrics engine:   {total_proc} processed")
    print(f"  paired (BER):     {paired}")
    if decode is not None:
        print(f"  decoded (CRC):    {decode}")

    if total_proc == 0:
        rate_str = "NONE"
    elif total_proc >= tx_expected * 0.5:
        rate_str = "GOOD"
    elif total_proc >= tx_expected * 0.2:
        rate_str = "LOW"
    else:
        rate_str = "VERY LOW"
    print(f"  verdict:          {rate_str} ({total_proc}/{tx_expected} expected)")


def run_calibration(tx_atten_db: float, rx_gain_db: float,
                     freq_hz: float, sample_rate_hz: float,
                     threshold: float, pps: float) -> bool:
    """Run a short session and generate a fresh hardware_channel.npz calibration.

    Collects packet-LTF observations from ai_raw_packets.jsonl, estimates H[k] per
    subcarrier, and writes the calibration file. Returns True on success.
    """
    import shutil
    import numpy as np
    from contracts.enums import SessionMode, ModulationMode
    from contracts.models import SessionConfig
    from backend.controller import BackendController
    from ai.common.data_io import LONG_FRAME_SYMBOLS, subcarrier_to_64

    # First, reset calibration to identity so we get uncorrected LTF
    cal_dir = PROJECT_ROOT / "calibration"
    cal_dir.mkdir(exist_ok=True)
    cal_path = cal_dir / "hardware_channel.npz"
    identity_H = np.ones(64, dtype=np.complex128)
    np.savez(cal_path, H=identity_H, H_inv=identity_H)

    safe_pps = _clamp_safe_pps(sample_rate_hz, pps)
    if safe_pps > float(pps):
        print(
            f"[SETUP] Calibration raised tx_rate_pps from {pps:.2f} to "
            f"{safe_pps:.2f} to satisfy cyclic DMA startup limits.",
            flush=True,
        )

    ctrl = BackendController()
    cfg = SessionConfig(
        session_id="",
        mode=SessionMode.LIVE,
        modulation=ModulationMode.BPSK_1_2,
        carrier_freq_hz=freq_hz,
        sample_rate_hz=sample_rate_hz,
        tx_gain_db=-tx_atten_db,
        rx_gain_db=rx_gain_db,
        tx_rate_pps=safe_pps,
        packet_loop_length=DEFAULT_PACKET_LOOP_LENGTH,
        frame_lock_mode=True,
        rx_gain_mode="manual",
        sync_short_threshold=threshold,
    )

    run_folder = None
    min_packets = 5
    max_wait_s = 30.0

    def _count_valid_ai_raw_packets(ai_raw_path: Path) -> int:
        if not ai_raw_path.exists():
            return 0
        try:
            count = 0
            for line in ai_raw_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                pkt = json.loads(line)
                raw_flat = pkt.get("raw_symbols", [])
                sym_count = pkt.get("symbol_count", 0)
                if sym_count >= 4 and len(raw_flat) == sym_count * 128:
                    count += 1
            return count
        except Exception:
            return 0

    try:
        import io, contextlib
        with contextlib.redirect_stdout(io.StringIO()):
            ctrl.start_session(cfg)
        deadline = time.time() + max_wait_s
        while time.time() < deadline:
            time.sleep(1.0)
            run_folder = ctrl.run_folder
            if not run_folder:
                continue
            ai_raw_path = Path(run_folder) / "ai_raw_packets.jsonl"
            if _count_valid_ai_raw_packets(ai_raw_path) >= min_packets:
                break
        ctrl.stop_session()
        time.sleep(2)
        run_folder = ctrl.run_folder
    except Exception as e:
        print(f"[SETUP] Calibration session failed: {e}")
        if run_folder is None:
            run_folder = ctrl.run_folder
        if run_folder and Path(run_folder).exists():
            shutil.rmtree(run_folder, ignore_errors=True)
        return False

    # Read ai_raw_packets.jsonl to extract packet-LTF observations.
    ai_raw_path = Path(run_folder) / "ai_raw_packets.jsonl"
    if not ai_raw_path.exists():
        print("[SETUP] Calibration: no ai_raw_packets.jsonl produced")
        shutil.rmtree(run_folder, ignore_errors=True)
        return False

    ltf_ref = np.zeros(64, dtype=np.complex128)
    for sc_idx, symbol in LONG_FRAME_SYMBOLS.items():
        ltf_ref[subcarrier_to_64[sc_idx]] = complex(symbol)
    active = np.abs(ltf_ref) > 0.01

    H_sum = np.zeros(64, dtype=np.complex128)
    pkt_count = 0

    for line in ai_raw_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        pkt = json.loads(line)
        raw_flat = pkt.get("raw_symbols", [])
        sym_count = pkt.get("symbol_count", 0)
        if sym_count < 4 or len(raw_flat) != sym_count * 128:
            continue

        raw_arr = np.array(raw_flat, dtype=np.float64)
        ltf0 = raw_arr[0:128]
        ltf0 = ltf0[0::2] + 1j * ltf0[1::2]
        ltf1 = raw_arr[128:256]
        ltf1 = ltf1[0::2] + 1j * ltf1[1::2]
        ltf_avg = (ltf0 + ltf1) / 2.0
        H_sum += ltf_avg
        pkt_count += 1

    shutil.rmtree(run_folder, ignore_errors=True)

    if pkt_count < min_packets:
        print(
            f"[SETUP] Calibration: only {pkt_count} packets; "
            f"not enough after waiting up to {max_wait_s:.0f}s"
        )
        return False

    rx_ltf_avg = H_sum / pkt_count

    # Identity is the neutral calibration on every FFT bin. Only occupied
    # carriers are replaced by measured coefficients.
    H = np.ones(64, dtype=np.complex128)
    H[active] = rx_ltf_avg[active] / ltf_ref[active]

    H_inv = np.ones(64, dtype=np.complex128)
    nonzero = active & (np.abs(H) > 0.01)
    H_inv[nonzero] = 1.0 / H[nonzero]

    # Remove bulk phase
    unit_phasors = H_inv[nonzero] / np.abs(H_inv[nonzero])
    bulk_phase = np.angle(np.sum(unit_phasors))
    H_inv[nonzero] *= np.exp(-1j * bulk_phase)

    np.savez(cal_path, H=H, H_inv=H_inv)

    H_active = H[active]
    mags = np.abs(H_active)
    phases = np.angle(H_active, deg=True)
    print(f"[SETUP] Calibration saved: {cal_path}")
    print(f"  Packets used: {pkt_count}")
    print(f"  |H| range:   [{mags.min():.4f}, {mags.max():.4f}]  mean={mags.mean():.4f}")
    print(f"  Phase std:    {phases.std():.1f} deg")
    return True


def setup_cable(args) -> dict:
    """Cable loopback setup — use known-good defaults, verify link."""
    from contracts.hardware import PLUTO_URI

    print("[SETUP] Mode: CABLE LOOPBACK")
    print(f"[SETUP] Frequency: {args.freq / 1e6:.3f} MHz")
    print(f"[SETUP] Using cable defaults: TX atten={CABLE_DEFAULTS['tx_attenuation_db']} dB, "
          f"RX gain={CABLE_DEFAULTS['rx_gain_db']} dB")
    print()

    # Verify link with power measurement
    print("[SETUP] Phase 1: Link verification...")
    power = measure_power(
        PLUTO_URI, int(args.freq), int(args.sample_rate),
        "manual", CABLE_DEFAULTS["rx_gain_db"],
    )

    if power is None:
        print("[SETUP] FAIL: No signal received. Check cable connection.")
        sys.exit(1)

    print(f"[SETUP] Received power: {power:.2f} dBFS")

    if power < TARGET_POWER_LOW:
        print(f"[SETUP] WARNING: Signal weak ({power:.1f} dBFS < {TARGET_POWER_LOW} dBFS)")
        print("[SETUP]   Check: cable connected? TX running?")
    elif power > TARGET_POWER_HIGH:
        print(f"[SETUP] WARNING: Signal strong ({power:.1f} dBFS > {TARGET_POWER_HIGH} dBFS)")
        print("[SETUP]   Consider increasing TX attenuation or adding external attenuator")
    else:
        print(f"[SETUP] Signal in target window [{TARGET_POWER_LOW}, {TARGET_POWER_HIGH}] dBFS — GOOD")

    config = {
        "tx_gain_db": -CABLE_DEFAULTS["tx_attenuation_db"],
        "rx_gain_db": CABLE_DEFAULTS["rx_gain_db"],
        "sync_short_threshold": CABLE_DEFAULTS["sync_short_threshold"],
        "rx_gain_mode": "manual",
        "measured_power_dbfs": round(power, 2),
    }

    # Calibration
    print()
    print("[SETUP] Phase 2: Hardware channel calibration (10s)...")
    cal_ok = run_calibration(
        CABLE_DEFAULTS["tx_attenuation_db"], CABLE_DEFAULTS["rx_gain_db"],
        args.freq, args.sample_rate,
        CABLE_DEFAULTS["sync_short_threshold"], args.pps,
    )
    if not cal_ok:
        print("[SETUP] WARNING: Calibration failed — proceeding with existing calibration")

    # Detection test
    print()
    print("[SETUP] Phase 3: Frame detection test (8s)...")
    det = run_detection_test(
        CABLE_DEFAULTS["tx_attenuation_db"], CABLE_DEFAULTS["rx_gain_db"],
        args.freq, args.sample_rate,
        CABLE_DEFAULTS["sync_short_threshold"], args.pps,
    )
    _print_detection_result(det, args.pps, 8.0)

    config["detection_test"] = det
    return config


def setup_ota(args) -> dict:
    """Over-the-air setup — sweep gains to find working configuration."""
    from contracts.hardware import PLUTO_URI

    preset = OTA_DISTANCE_PRESETS[args.distance]
    print("[SETUP] Mode: OVER-THE-AIR")
    print(f"[SETUP] Frequency: {args.freq / 1e6:.3f} MHz")
    print(f"[SETUP] Distance hint: {args.distance}")
    print(f"[SETUP] Starting from: TX atten={preset['tx_atten_start']} dB, "
          f"RX gain={preset['rx_gain_start']} dB")
    print()

    # Phase 1: Power sweep — find gain settings that put signal in target window
    print("[SETUP] Phase 1: Gain sweep...")
    tx_atten = preset["tx_atten_start"]
    rx_gain = preset["rx_gain_start"]
    best_config = None

    # Sweep: reduce TX attenuation in 5 dB steps, then increase RX gain
    sweep_attempts = []
    for tx_a in [tx_atten, tx_atten - 5, tx_atten - 10, tx_atten - 15, tx_atten + 5]:
        tx_a = max(PLUTO_TX_ATTENUATION_MIN_DB, min(PLUTO_TX_ATTENUATION_MAX_DB, tx_a))
        for rx_g in [rx_gain, rx_gain + 5, rx_gain + 10, rx_gain - 5]:
            rx_g = max(PLUTO_RX_GAIN_MIN_DB, min(PLUTO_RX_GAIN_MAX_DB, rx_g))
            power = measure_power(PLUTO_URI, int(args.freq), int(args.sample_rate),
                                  "manual", rx_g)
            status = "---"
            if power is not None:
                if TARGET_POWER_LOW <= power <= TARGET_POWER_HIGH:
                    status = "GOOD"
                elif power < TARGET_POWER_LOW:
                    status = "weak"
                else:
                    status = "hot"

            sweep_attempts.append({
                "tx_atten_db": tx_a, "rx_gain_db": rx_g,
                "power_dbfs": power, "status": status,
            })
            print(f"  TX_atten={tx_a:5.1f} dB  RX_gain={rx_g:5.1f} dB  ->  "
                  f"power={power if power is None else f'{power:.1f} dBFS':>12s}  [{status}]")

            if status == "GOOD" and best_config is None:
                best_config = {"tx_atten_db": tx_a, "rx_gain_db": rx_g, "power_dbfs": power}
                print(f"  *** Found good settings ***")

            if best_config is not None:
                break
        if best_config is not None:
            break

    if best_config is None:
        # Pick the least-bad option
        valid = [a for a in sweep_attempts if a["power_dbfs"] is not None]
        if valid:
            valid.sort(key=lambda a: abs(a["power_dbfs"] - (TARGET_POWER_LOW + TARGET_POWER_HIGH) / 2))
            best_config = {
                "tx_atten_db": valid[0]["tx_atten_db"],
                "rx_gain_db": valid[0]["rx_gain_db"],
                "power_dbfs": valid[0]["power_dbfs"],
            }
            print(f"\n[SETUP] No perfect match found. Best available: "
                  f"TX_atten={best_config['tx_atten_db']} dB, "
                  f"RX_gain={best_config['rx_gain_db']} dB, "
                  f"power={best_config['power_dbfs']:.1f} dBFS")
        else:
            print("\n[SETUP] FAIL: No signal detected at any gain setting.")
            print("[SETUP]   Check: antennas attached? TX running? Frequency match?")
            sys.exit(1)

    tx_atten_final = best_config["tx_atten_db"]
    rx_gain_final = best_config["rx_gain_db"]

    # Phase 2: Calibration
    print()
    print("[SETUP] Phase 2: Hardware channel calibration (10s)...")
    cal_ok = run_calibration(
        tx_atten_final, rx_gain_final,
        args.freq, args.sample_rate,
        0.56, args.pps,
    )
    if not cal_ok:
        print("[SETUP] WARNING: Calibration failed — proceeding with existing calibration")

    # Phase 3: Sync threshold sweep
    print()
    print("[SETUP] Phase 3: Sync threshold tuning...")
    thresholds = [0.56, 0.65, 0.74]
    threshold_results = []
    best_threshold = 0.65  # safe OTA default

    for thr in thresholds:
        print(f"  testing threshold={thr:.2f} ...", end="", flush=True)
        det = run_detection_test(
            tx_atten_final, rx_gain_final,
            args.freq, args.sample_rate,
            thr, args.pps, duration_s=8.0,
        )
        threshold_results.append({"threshold": thr, **det})
        tp = det.get("total_processed", 0)
        ws = det.get("wifi_starts", "?")
        p = det.get("paired", 0)
        print(f"  sync={ws}  processed={tp}  paired={p}")

    # Pick threshold with best processing count
    good_results = [r for r in threshold_results if r.get("total_processed", 0) > 0]
    if good_results:
        good_results.sort(key=lambda r: r.get("total_processed", 0), reverse=True)
        best_threshold = good_results[0]["threshold"]
        top_count = good_results[0].get("total_processed", 0)
        similar = [r for r in good_results if r.get("total_processed", 0) >= top_count * 0.8]
        if similar:
            best_threshold = max(r["threshold"] for r in similar)

    print(f"[SETUP] Selected threshold: {best_threshold}")

    config = {
        "tx_gain_db": -tx_atten_final,
        "rx_gain_db": rx_gain_final,
        "sync_short_threshold": best_threshold,
        "rx_gain_mode": "manual",
        "measured_power_dbfs": round(best_config["power_dbfs"], 2),
        "sweep_log": sweep_attempts,
        "threshold_log": threshold_results,
    }
    return config


def export_session_config(setup_result: dict, args) -> dict:
    """Build a full SessionConfig dict from setup results."""
    safe_pps = _clamp_safe_pps(args.sample_rate, args.pps)
    return {
        "session_id": "",
        "mode": "live",
        "modulation": args.modulation,
        "carrier_freq_hz": args.freq,
        "sample_rate_hz": args.sample_rate,
        "tx_gain_db": setup_result["tx_gain_db"],
        "rx_gain_db": setup_result["rx_gain_db"],
        "tx_rate_pps": safe_pps,
        "packet_loop_length": DEFAULT_PACKET_LOOP_LENGTH,
        "frame_lock_mode": True,
        "rx_gain_mode": setup_result["rx_gain_mode"],
        "sync_short_threshold": setup_result["sync_short_threshold"],
        "ai_training_enabled": True,
        "ai_model_key": "bong_baseline",
    }


class CalibrationCancelled(Exception):
    """Raised when the user cancels a calibration sweep mid-run."""
    pass


class PersistentTxRxSession:
    """One long-running TXRX subprocess with live gain retune.

    Avoids the ~17s startup cost per measurement by reusing one AD9361
    calibration and IIO context across many (tx_atten, rx_gain) samples.
    Gain retune is <1s on AD9361; this class writes a control file that
    the TXRX subprocess polls and applies.

    Threshold is fixed at session launch — sync_short is a C++ block
    without a live setter. Threshold sweeps still require restart.
    """

    def __init__(self, freq_hz: float, sample_rate_hz: float, pps: float,
                 threshold: float = 0.56, tx_atten_init: float = 30.0,
                 rx_gain_init: float = 30.0):
        import tempfile
        from contracts.hardware import (
            EDGE_RX_BIND_HOST,
            EDGE_RX_CONTROL_PORT,
            EDGE_RX_DATA_PORT,
            EDGE_RX_GUARD_SAMPLES,
            PLUTO_HOST,
            PLUTO_RX_TRANSPORT,
            PLUTO_URI,
        )
        from backend.controller import BackendController
        from backend.tx_plan import build_tx_plan, write_tx_payload_artifact
        from contracts.models import SessionConfig
        from contracts.enums import SessionMode, ModulationMode

        self._freq_hz = freq_hz
        self._sample_rate_hz = sample_rate_hz
        self._pps = _clamp_safe_pps(sample_rate_hz, pps)
        if self._pps > float(pps):
            print(
                f"[SETUP] Persistent setup raised tx_rate_pps from {pps:.2f} to "
                f"{self._pps:.2f} to satisfy cyclic DMA startup limits.",
                flush=True,
            )

        # Per-session working directory (acts as a run folder)
        self._work_dir = Path(tempfile.mkdtemp(prefix="setup_persist_"))
        self._diag_path = self._work_dir / "diag.json"
        self._control_path = self._work_dir / "control.json"
        self._status_path = self._work_dir / "control.status.json"

        # Build a minimal tx_payload for TXRX to loop
        cfg = SessionConfig(
            session_id="setup_persist",
            mode=SessionMode.LIVE,
            modulation=ModulationMode.BPSK_1_2,
            carrier_freq_hz=freq_hz,
            sample_rate_hz=sample_rate_hz,
            tx_gain_db=-tx_atten_init,
            rx_gain_db=rx_gain_init,
            tx_rate_pps=self._pps,
            packet_loop_length=DEFAULT_PACKET_LOOP_LENGTH,
            frame_lock_mode=True,
            rx_gain_mode="manual",
            sync_short_threshold=threshold,
        )
        selected_transport = (
            _os.environ.get("PLUTO_RX_TRANSPORT")
            or PLUTO_RX_TRANSPORT
            or cfg.rx_transport
        ).strip().lower()
        if selected_transport not in ("iio", "edge_udp"):
            raise ValueError(f"Unsupported RX transport: {selected_transport}")
        cfg.rx_transport = selected_transport
        tx_plan = build_tx_plan(cfg)
        self._payload_path, _ = write_tx_payload_artifact(tx_plan, self._work_dir)

        from python_radio.safety import RadioLease, application_owners, process_identity
        from tx.launcher import _txrx_creation_flags
        self._proc = None
        self._radio_lease = RadioLease(PLUTO_HOST, owners=application_owners()).start()
        try:
            # Write TXRX config
            txrx_cfg = {
                "radio_lease_token": self._radio_lease.token,
                "owner_identity": process_identity(),
                "iio_uri": PLUTO_URI,
                "tx_lo_hz": int(freq_hz),
                "rx_lo_hz": int(freq_hz),
                "sample_rate_hz": int(sample_rate_hz),
                "tx_attenuation_db": float(tx_atten_init),
                "tx_rate_pps": float(self._pps),
                "rx_gain_mode": "manual",
                "rx_manual_gain_db": float(rx_gain_init),
                "sync_short_threshold": float(threshold),
                "sync_short_min_plateau": 1,
                "gate_symbols": 32,
                # Match the production launcher; the smaller setup-only buffer
                # was more prone to startup instability on some Pluto runs.
                "iio_buffer_size": 524288,
                "tx_payload_path": str(self._payload_path),
                "rx_transport": selected_transport,
                "edge_udp_bind_host": EDGE_RX_BIND_HOST,
                "edge_udp_data_port": EDGE_RX_DATA_PORT,
                "edge_udp_control_host": PLUTO_HOST,
                "edge_udp_control_port": EDGE_RX_CONTROL_PORT,
                "edge_udp_guard_samples": EDGE_RX_GUARD_SAMPLES,
            }
            cfg_path = self._work_dir / "txrx_config.json"
            cfg_path.write_text(json.dumps(txrx_cfg, indent=2), encoding="utf-8")

            # Launch the subprocess
            import subprocess
            self._threshold = threshold
            self._tx_atten = tx_atten_init
            self._rx_gain = rx_gain_init
            self._seq = 0

            log_file = open(self._work_dir / "txrx.log", "w", encoding="utf-8")
            self._log_file = log_file

            cmd = [
                sys.executable, "-m", "tx",
                "--combined",
                "--config", str(cfg_path),
                "--payload", str(self._payload_path),
                "--diag-file", str(self._diag_path),
                "--control-file", str(self._control_path),
            ]
            ready_path = self._payload_path.parent / "tx_ready"

            self._proc = None
            startup_error = None
            for attempt in range(2):
                if attempt:
                    self._radio_lease.close()
                    self._radio_lease = RadioLease(PLUTO_HOST, owners=application_owners()).start()
                    txrx_cfg['radio_lease_token'] = self._radio_lease.token
                    cfg_path.write_text(json.dumps(txrx_cfg, indent=2), encoding='utf8')
                self._radio_lease.ensure_alive()
                (self._work_dir/'python_rx.stop').unlink(missing_ok=True)
                if not BackendController._restart_iiod():
                    startup_error = (
                        f"iiod recovery failed before calibration startup "
                        f"(attempt={attempt + 1}/2)"
                    )
                    if attempt == 0:
                        continue
                    break
                if (
                    selected_transport == "edge_udp"
                    and not BackendController._restart_edge_rx(cfg)
                ):
                    startup_error = (
                        f"ARM edge receiver recovery failed before calibration "
                        f"startup (attempt={attempt + 1}/2)"
                    )
                    if attempt == 0:
                        continue
                    break

                ready_path.unlink(missing_ok=True)
                self._proc = subprocess.Popen(
                    cmd, stdout=log_file, stderr=subprocess.STDOUT,
                    creationflags=_txrx_creation_flags(),
                )

                deadline = time.time() + 45.0
                while time.time() < deadline:
                    if ready_path.exists():
                        startup_error = None
                        break
                    if self._proc.poll() is not None:
                        startup_error = (
                            f"TXRX subprocess exited during startup "
                            f"(rc={self._proc.returncode}, attempt={attempt + 1}/2). "
                            f"Check {self._work_dir}/txrx.log"
                        )
                        break
                    time.sleep(0.5)
                else:
                    startup_error = (
                        f"TXRX subprocess did not become ready within 45s "
                        f"(attempt={attempt + 1}/2)"
                    )

                if startup_error is None:
                    break

                if self._proc.poll() is None:
                    self._proc.terminate()
                    try:
                        self._proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        self._proc.kill()
                        self._proc.wait()

                if attempt == 0:
                    continue

                break

            if startup_error is not None:
                log_file.flush()
                try:
                    tail = (self._work_dir / "txrx.log").read_text(
                        encoding="utf-8", errors="replace").splitlines()[-12:]
                except OSError:
                    tail = []
                detail = "\n".join(tail)
                log_file.close()
                raise RuntimeError(
                    f"{startup_error}\nTXRX log tail:\n{detail}" if detail
                    else startup_error
                )

            # Extra settle
            time.sleep(1.5)
        except BaseException:
            self.stop()
            raise

    def retune(self, tx_atten_db: float, rx_gain_db: float,
                settle_s: float = 1.5) -> bool:
        """Send a retune command and wait for the subprocess to apply it.

        Returns True if applied within settle_s, False on timeout.
        """
        self._seq += 1
        ctrl = {
            "seq": self._seq,
            "tx_atten_db": float(tx_atten_db),
            "rx_gain_db": float(rx_gain_db),
        }
        self._control_path.write_text(json.dumps(ctrl), encoding="utf-8")

        deadline = time.time() + settle_s + 2.0
        while time.time() < deadline:
            if self._status_path.exists():
                try:
                    st = json.loads(self._status_path.read_text(encoding="utf-8"))
                    if int(st.get("applied_seq", -1)) >= self._seq:
                        self._tx_atten = tx_atten_db
                        self._rx_gain = rx_gain_db
                        # Allow AD9361 to settle after gain change
                        time.sleep(settle_s)
                        return True
                except Exception:
                    pass
            time.sleep(0.2)
        return False

    def read_diag(self) -> dict:
        """Read the current counter snapshot from the subprocess diag file."""
        if not self._diag_path.exists():
            return {}
        try:
            return json.loads(self._diag_path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def measure(self, duration_s: float = 5.0) -> dict:
        """Record diag counters before/after a capture window and return deltas."""
        before = self.read_diag()
        time.sleep(duration_s)
        after = self.read_diag()

        def _delta(key, default=0):
            return int(after.get(key, default)) - int(before.get(key, default))

        snr_count = _delta("snr_sample_count")
        snr_sum = (
            float(after.get("snr_sum_db", 0.0))
            - float(before.get("snr_sum_db", 0.0))
        )

        return {
            "wifi_starts": _delta("wifi_starts"),
            "gate_passed": _delta("gate_passed"),
            "bundles_complete": _delta("bundles_complete"),
            "bundles_incomplete": _delta("bundles_incomplete"),
            "foreign_ignored": _delta("foreign_ignored"),
            "lock_entered": _delta("lock_entered"),
            "lock_completed": _delta("lock_completed"),
            "lock_failed": _delta("lock_failed"),
            "decode_export_count": _delta("decode_export_count"),
            "snr_sample_count": snr_count,
            "snr_estimate_db": snr_sum / snr_count if snr_count > 0 else None,
            "duration_s": duration_s,
            "tx_atten_db": self._tx_atten,
            "rx_gain_db": self._rx_gain,
        }

    def stop(self):
        """Release TX, ARM capture and the remote guard, including partial startup."""
        from tx.launcher import stop_txrx
        try:
            proc = getattr(self, '_proc', None)
            if proc is not None:
                proc._python_stop_path = self._work_dir/'python_rx.stop'
                stop_txrx(proc)
        finally:
            lease = getattr(self, '_radio_lease', None)
            self._radio_lease = None
            try:
                if lease is not None:
                    lease.close()
            finally:
                handle = getattr(self, '_log_file', None)
                if handle:
                    handle.close()


def full_auto_sweep(freq_hz: float = 2_412_000_000,
                     sample_rate_hz: float = 5_000_000,
                     pps: float = 10.0,
                     progress_callback=None,
                     cancel_check=None) -> dict:
    """Full automated sweep: persistent-session gain sweep, calibration, threshold tuning.

    Does not ask for cable/OTA — sweeps the whole gain space and picks the
    best combination by detection score (processed frames minus false triggers).

    Persistent session design: one TXRX subprocess is launched once and gains
    are retuned live via a control file. This avoids the ~17s startup per
    measurement that a per-measurement BackendController session would incur.
    Threshold requires flowgraph restart (sync_short is a C++ block without
    a live setter), so only those measurements still restart.

    Safety: TX attenuation never goes below 0 dB (full power). PlutoSDR+ at
    2.4 GHz outputs ~+7 dBm max (5 mW) which is well below ISM band limits
    and harmless to people at any realistic distance.

    progress_callback(phase, step, total, message) is called throughout.
    cancel_check() is called between steps — if it returns True, the sweep
    raises CalibrationCancelled after finishing the current measurement.
    """
    def _progress(phase, step, total, message):
        if progress_callback is not None:
            progress_callback(phase, step, total, message)

    def _check_cancel():
        if cancel_check is not None and cancel_check():
            raise CalibrationCancelled("User cancelled calibration")

    # Operating-point grid: (tx_atten, rx_gain) pairs covering cable through
    # far OTA. Chosen to probe the practical space with ~12 samples rather
    # than a dense grid — each point exercises a distinct path-loss regime.
    gain_combos = [
        (60, 20),  # cable with attenuator
        (40, 25),  # cable low-loss
        (30, 25),  # close OTA
        (20, 30),
        (15, 30),  # medium OTA
        (10, 35),
        (5,  40),  # far OTA
        (0,  40),
        (0,  50),
        (0,  60),  # edge OTA (max RX gain range)
        (30, 40),
        (15, 45),
    ]

    # --- Phase 1: Gain sweep via persistent session ---
    _progress("gain_sweep", 0, len(gain_combos),
              "Launching persistent TXRX for live gain retune...")

    session = None
    gain_results = []
    try:
        # Start persistent session at threshold 0.56 (low — maximises sensitivity)
        session = PersistentTxRxSession(
            freq_hz=freq_hz,
            sample_rate_hz=sample_rate_hz,
            pps=pps,
            threshold=0.50,
            tx_atten_init=gain_combos[0][0],
            rx_gain_init=gain_combos[0][1],
        )

        for i, (tx_a, rx_g) in enumerate(gain_combos):
            _check_cancel()
            _progress("gain_sweep", i + 1, len(gain_combos),
                      f"TX_atten={tx_a} dB, RX_gain={rx_g} dB")
            session.retune(float(tx_a), float(rx_g), settle_s=1.0)
            det = session.measure(duration_s=4.0)

            processed = det.get("bundles_complete", 0)
            gate = det.get("gate_passed", 0)
            foreign = det.get("foreign_ignored", 0)
            lock_comp = det.get("lock_completed", 0)
            # Score: completed bundles are gold; gate-passed contribute; foreign penalise
            score = processed * 10 + gate * 2 + lock_comp * 3 - foreign * 2
            gain_results.append({
                "tx_atten_db": float(tx_a),
                "rx_gain_db": float(rx_g),
                "score": score,
                "det": det,
            })
    finally:
        if session is not None:
            session.stop()

    if not gain_results:
        raise RuntimeError("Gain sweep: no measurements")
    expected_gain_packets = 4.0 * float(getattr(session, "_pps", pps))
    gain_results.sort(
        key=lambda result: _gain_candidate_sort_key(result, expected_gain_packets),
        reverse=True,
    )
    best_gain = gain_results[0]
    tx_atten_final = best_gain["tx_atten_db"]
    rx_gain_final = best_gain["rx_gain_db"]

    # --- Phase 2: Hardware calibration ---
    _check_cancel()
    _progress("calibration", 0, 1,
              f"Calibrating at TX={tx_atten_final}, RX={rx_gain_final}...")
    cal_ok = run_calibration(
        tx_atten_final, rx_gain_final,
        freq_hz, sample_rate_hz, 0.74, pps,
    )
    _progress("calibration", 1, 1,
              "Calibration saved" if cal_ok else "Calibration failed, using previous")

    # --- Phase 3: Threshold sweep (restarts required — sync_short has no live setter) ---
    thresholds = [0.56, 0.65, 0.74]
    _progress("threshold_sweep", 0, len(thresholds),
              f"Testing {len(thresholds)} sync thresholds...")

    threshold_results = []
    for i, thr in enumerate(thresholds):
        _check_cancel()
        _progress("threshold_sweep", i + 1, len(thresholds),
                  f"threshold={thr:.2f}")
        det = run_detection_test(
            tx_atten_final, rx_gain_final,
            freq_hz, sample_rate_hz, thr, pps, duration_s=6.0,
        )
        paired = det.get("paired", 0)
        processed = det.get("total_processed", 0)
        wifi_starts = det.get("wifi_starts", 0)
        tx_expected = int(pps * 6)
        false_triggers = max(0, wifi_starts - tx_expected * 2)
        score = paired * 10 + processed * 2 - false_triggers * 3
        threshold_results.append({
            "threshold": thr, "score": score, **det,
        })

    threshold_results.sort(key=lambda r: r["score"], reverse=True)
    best_threshold = threshold_results[0]["threshold"]

    _progress("done", 1, 1, "Sweep complete")

    # Measured power — from the best gain combo's session diag
    # (not a standalone power reading; approximate via lock_completed rate)
    best_det = best_gain["det"]

    return {
        "tx_gain_db": -tx_atten_final,
        "rx_gain_db": rx_gain_final,
        "sync_short_threshold": best_threshold,
        "rx_gain_mode": "manual",
        "measured_power_dbfs": None,  # not measured in fast sweep
        "calibration_ok": cal_ok,
        "gain_candidates": gain_results,
        "threshold_results": threshold_results,
    }


def setup_auto(args) -> dict:
    """Full auto sweep via CLI — prints progress to stdout."""
    print("[SETUP] Mode: AUTO (full parameter sweep)")
    print(f"[SETUP] Frequency: {args.freq / 1e6:.3f} MHz")
    print()

    last_phase = [None]
    t_start = [time.time()]

    def _cli_progress(phase, step, total, message):
        if phase != last_phase[0]:
            last_phase[0] = phase
            elapsed = int(time.time() - t_start[0])
            phase_names = {
                "gain_sweep": "Phase 1: Power sweep",
                "gain_detection": "Phase 2: Detection test at top candidates",
                "calibration": "Phase 3: Hardware calibration",
                "threshold_sweep": "Phase 4: Sync threshold sweep",
                "done": "Complete",
            }
            print(f"\n[{elapsed:>4d}s] [SETUP] {phase_names.get(phase, phase)}")
        elapsed = int(time.time() - t_start[0])
        print(f"  [{elapsed:>4d}s] [{step}/{total}] {message}")

    result = full_auto_sweep(
        freq_hz=args.freq,
        sample_rate_hz=args.sample_rate,
        pps=args.pps,
        progress_callback=_cli_progress,
    )

    print()
    print(f"[SETUP] Selected: TX atten={-result['tx_gain_db']} dB, "
          f"RX gain={result['rx_gain_db']} dB, threshold={result['sync_short_threshold']}")
    return result


def main():
    args = _build_parser().parse_args()

    print("=" * 60)
    print("  Radio Setup Tool")
    print("=" * 60)
    print()

    if args.mode == "cable":
        result = setup_cable(args)
    elif args.mode == "auto":
        result = setup_auto(args)
    else:
        result = setup_ota(args)

    session_cfg = export_session_config(result, args)

    # Determine output path
    if args.output:
        out_path = Path(args.output)
    else:
        suffix_map = {"cable": "cable", "ota": "ota", "auto": "auto"}
        suffix = suffix_map.get(args.mode, "auto")
        out_path = Path(f"tools/_setup_{suffix}.json")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(session_cfg, indent=2), encoding="utf-8")

    print()
    print("=" * 60)
    print("  Setup Complete")
    print("=" * 60)
    print(f"  Mode:       {args.mode}")
    print(f"  TX gain:    {session_cfg['tx_gain_db']} dB")
    print(f"  RX gain:    {session_cfg['rx_gain_db']} dB")
    print(f"  Threshold:  {session_cfg['sync_short_threshold']}")
    print(f"  Power:      {result.get('measured_power_dbfs', 'n/a')} dBFS")
    print(f"  Config:     {out_path}")
    print()
    print("  Next steps:")
    print(f"    python tools/recording_session.py --mode test --config {out_path}")
    print(f"    python tools/recording_session.py --mode recording --config {out_path} --tag my_demo")
    print("=" * 60)


if __name__ == "__main__":
    main()
