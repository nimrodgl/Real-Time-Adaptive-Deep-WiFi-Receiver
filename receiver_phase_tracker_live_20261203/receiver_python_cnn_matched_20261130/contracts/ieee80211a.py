"""IEEE 802.11a legacy OFDM PPDU layout shared by TX and RX."""

from __future__ import annotations


FFT_SAMPLES = 64
CP_SAMPLES = 16
OFDM_SYMBOL_SAMPLES = CP_SAMPLES + FFT_SAMPLES

STF_SAMPLES = 160
STF_SHORT_SYMBOL_SAMPLES = 16
STF_REPETITIONS = 10

LTF_SAMPLES = 160
LTF_GUARD_SAMPLES = 32
LTF_LONG_SYMBOLS = 2

SIGNAL_SYMBOLS = 1
PREAMBLE_SAMPLES = STF_SAMPLES + LTF_SAMPLES
FRAME_STRUCTURE = "STF | LTF | L-SIG | DATA"


def post_sync_symbol_count(data_symbols: int) -> int:
    """Return FFT vectors emitted after sync: two LTF, SIGNAL, then DATA."""
    return LTF_LONG_SYMBOLS + SIGNAL_SYMBOLS + max(0, int(data_symbols))


def ppdu_sample_count(data_symbols: int) -> int:
    """Return time-domain samples in one 20 MHz legacy OFDM PPDU."""
    return PREAMBLE_SAMPLES + (
        SIGNAL_SYMBOLS + max(0, int(data_symbols))
    ) * OFDM_SYMBOL_SAMPLES


def ppdu_layout(data_symbols: int) -> dict:
    """Return a JSON-safe description of transmitted and extracted fields."""
    data_symbols = max(0, int(data_symbols))
    signal_start = PREAMBLE_SAMPLES
    data_start = signal_start + OFDM_SYMBOL_SAMPLES
    return {
        "standard": "IEEE 802.11a legacy OFDM PPDU",
        "frame_structure": FRAME_STRUCTURE,
        "sample_rate_reference_hz": 20_000_000,
        "time_domain": {
            "stf": {
                "start_sample": 0,
                "sample_count": STF_SAMPLES,
                "short_symbol_samples": STF_SHORT_SYMBOL_SAMPLES,
                "repetitions": STF_REPETITIONS,
                "rx_role": "detection, AGC, coarse timing and coarse CFO",
            },
            "ltf": {
                "start_sample": STF_SAMPLES,
                "sample_count": LTF_SAMPLES,
                "guard_samples": LTF_GUARD_SAMPLES,
                "long_symbols": LTF_LONG_SYMBOLS,
                "rx_role": "fine timing, fine CFO and LS channel estimation",
            },
            "l_sig": {
                "start_sample": signal_start,
                "sample_count": OFDM_SYMBOL_SAMPLES,
                "ofdm_symbols": SIGNAL_SYMBOLS,
            },
            "data": {
                "start_sample": data_start,
                "sample_count": data_symbols * OFDM_SYMBOL_SAMPLES,
                "ofdm_symbols": data_symbols,
            },
            "total_samples": ppdu_sample_count(data_symbols),
        },
        "post_sync_fft": {
            "stf": {
                "included": False,
                "reason": "consumed by time-domain synchronization before FFT",
            },
            "ltf": {"start_symbol": 0, "symbol_count": LTF_LONG_SYMBOLS},
            "l_sig": {"start_symbol": 2, "symbol_count": SIGNAL_SYMBOLS},
            "data": {"start_symbol": 3, "symbol_count": data_symbols},
            "total_symbols": post_sync_symbol_count(data_symbols),
        },
    }
