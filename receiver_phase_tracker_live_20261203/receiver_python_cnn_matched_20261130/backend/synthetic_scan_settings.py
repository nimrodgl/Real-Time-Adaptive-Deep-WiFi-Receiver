"""Shared modulation defaults and validation for synthetic scans."""
import math

from ai.common.gui_channel import INDOOR_PROFILES

SCAN_MAX_SNR_DB = 50.0
SCAN_NOISE_MAX_DB = 60.0


def gui_scan_settings(channel: dict, settings: dict) -> dict:
    result = dict(channel)
    profile = str(result.get("channel_profile", "off"))
    if profile not in INDOOR_PROFILES:
        raise ValueError("Unknown GUI channel profile")
    if result.get("fading_mode", "static") not in {"static", "block_rayleigh"}:
        raise ValueError("Unknown GUI fading mode")
    for key, low, high in (
        ("channel_evolution_alpha", 0, 1), ("nonlinear_evm_pct", 0, 100),
        ("nonlinear_ampm_deg", -360, 360), ("nonlinear_memory_depth", 0, 4),
        ("channel_seed", 0, 2**32-1), ("alpha_pct", 0, 100), ("tau", 0, 63),
        ("cfo", -1, 1), ("interference_tone_offset_subcarriers", -32, 32),
    ):
        if key in result:
            value = float(result[key])
            if not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f"Invalid GUI channel setting: {key}")
    if result.get("interference_sir_db") is not None:
        if not math.isfinite(float(result["interference_sir_db"])):
            raise ValueError("Invalid GUI interference SIR")
    result.update(settings)
    for key, low, high in (("start_snr_db", -1, SCAN_MAX_SNR_DB), ("end_snr_db", -1, SCAN_MAX_SNR_DB),
                          ("sample_count", 1, 10000), ("max_points", 0, 10000)):
        value = float(result[key])
        if not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"Invalid GUI scan setting: {key}")
        if key in {"sample_count", "max_points"} and value != int(value):
            raise ValueError(f"GUI scan setting must be an integer: {key}")
    if float(result["end_snr_db"]) > float(result["start_snr_db"]):
        raise ValueError("Scan end SNR must not exceed start SNR")
    return result


SCAN_START_SNR_DB = {"bpsk_1_2": 20.0, "qpsk_1_2": 26.0, "qam16_1_2": 40.0, "qam64_2_3": 40.0}


def scan_defaults(modulation):
    """Return fresh defaults for a PHY enum, rate name, or display label."""
    label = str(getattr(modulation, "value", modulation) or "").lower()
    key = ("qam64_2_3" if "64" in label else "qpsk_1_2" if "qpsk" in label
           else "qam16_1_2" if "16" in label else "bpsk_1_2")
    start = SCAN_START_SNR_DB[key]
    return dict(start_snr_db=start, end_snr_db=-1.0, sample_count=100, max_points=0)
