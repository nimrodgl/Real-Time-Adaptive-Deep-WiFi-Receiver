"""
Shared channel overlay module — single source of truth for the GUI runtime
channel impairments (static or packet-block-fading indoor TDL, CFO, AWGN,
and two-tap stress).

Used by both:
  - The runtime backend overlay in ``backend/ai_bridge.py``
  - The offline data generator's ``gui_overlay`` mode in ``ai/data_generator.py``

Centralizing the math here guarantees that training data and the model's
runtime input pass through bit-exact channel realizations for the same
``(alpha_pct, tau, theta, cfo, snr_db)`` parameters.

Channel model
-------------
The legacy two-tap stress model is:

    h[0]   = 1
    h[tau] = alpha * exp(j*theta)
    H[k]   = FFT(h)[k]

CFO is applied receiver-side via IFFT → time-domain phase ramp → FFT, which
is mathematically equivalent to a time-domain CFO on the received baseband
signal. AWGN is added to all 64 FFT bins, with variance calibrated from the
*active subcarrier* (52 bins: 48 data + 4 pilot) signal power — matching the
runtime overlay convention.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from ai.common.data_io import seq_mask as _ACTIVE_MASK_52
from ai.common.environment_channel import PROFILES as ENV_PROFILES, EnvironmentState, parameters


N_FFT = 64
SAMPLE_RATE_HZ = 20_000_000.0
OFDM_SYMBOL_SAMPLES = 80
DEFAULT_CHANNEL_HOLD_PACKETS = 1
DEFAULT_CHANNEL_EVOLUTION_ALPHA = 0.9
CHANNEL_EVOLUTION_PREVIOUS_WEIGHT = DEFAULT_CHANNEL_EVOLUTION_ALPHA
CHANNEL_EVOLUTION_INNOVATION_WEIGHT = 1.0 - DEFAULT_CHANNEL_EVOLUTION_ALPHA

INDOOR_PROFILES: Dict[str, Dict[str, float | str]] = {
    "off": {"label": "Off", "rms_delay_ns": 0.0, "max_delay_ns": 0.0},
    "residential_los": {
        "label": "Residential LOS", "rms_delay_ns": 15.0, "max_delay_ns": 80.0,
    },
    "small_office_nlos": {
        "label": "Small Office NLOS", "rms_delay_ns": 30.0, "max_delay_ns": 200.0,
    },
    "typical_office_nlos": {
        "label": "Typical Office NLOS", "rms_delay_ns": 50.0, "max_delay_ns": 390.0,
    },
}

FADING_MODES = ("static", "block_rayleigh")
INDOOR_PROFILES.update({key: dict(label=p['label'], rms_delay_ns=p['rms_delay_ns'],
    max_delay_ns=p['max_delay_ns']) for key,p in ENV_PROFILES.items()})


def _rms_delay(delays_s: np.ndarray, powers: np.ndarray) -> float:
    powers = powers / np.sum(powers)
    mean_delay = float(np.sum(delays_s * powers))
    return float(np.sqrt(np.sum((delays_s - mean_delay) ** 2 * powers)))


def _indoor_profile_taps(
    profile: str,
    n_paths: int,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Return delays, normalized powers, and metadata for one profile."""
    if profile in ENV_PROFILES:
        delays,powers=parameters(profile)
        return delays,powers,EnvironmentState(profile,0,speed_kmh=0).metadata()
    if profile not in INDOOR_PROFILES or profile == "off":
        raise ValueError(f"unknown active indoor channel profile: {profile}")
    spec = INDOOR_PROFILES[profile]
    target_rms_s = float(spec["rms_delay_ns"]) * 1e-9
    max_delay_s = float(spec["max_delay_ns"]) * 1e-9
    delays_s = np.linspace(0.0, max_delay_s, max(2, int(n_paths)))

    low, high = max_delay_s / 1000.0, max_delay_s * 1000.0
    for _ in range(80):
        decay = 0.5 * (low + high)
        powers = np.exp(-delays_s / decay)
        if _rms_delay(delays_s, powers) < target_rms_s:
            low = decay
        else:
            high = decay
    powers = np.exp(-delays_s / (0.5 * (low + high)))
    powers /= np.sum(powers)
    metadata = {
        "profile": profile,
        "profile_label": str(spec["label"]),
        "rms_delay_ns": _rms_delay(delays_s, powers) * 1e9,
        "max_delay_ns": float(spec["max_delay_ns"]),
        "path_delays_ns": (delays_s * 1e9).tolist(),
        "path_powers_db": (10.0 * np.log10(powers)).tolist(),
    }
    return delays_s, powers, metadata


def _normalized_frequency_response(
    gains: np.ndarray,
    delays_s: np.ndarray,
    sample_rate_hz: float,
) -> np.ndarray:
    frequencies_hz = np.fft.fftfreq(N_FFT, d=1.0 / float(sample_rate_hz))
    response = np.sum(
        gains[:, None]
        * np.exp(-1j * 2.0 * np.pi * delays_s[:, None] * frequencies_hz[None, :]),
        axis=0,
    )
    response /= np.sqrt(np.mean(np.abs(response) ** 2))
    return response.astype(np.complex128)


@dataclass
class IndoorBlockFadingState:
    """Seeded Rayleigh TDL held constant for a configured packet block."""

    delays_s: np.ndarray
    powers: np.ndarray
    gains: np.ndarray
    response: np.ndarray
    coherence_packets: int
    evolution_alpha: float
    sample_rate_hz: float
    rng: np.random.Generator
    packet_index: int = 0

    def current_response(self) -> np.ndarray:
        return self.response.copy()

    def response_for_next_packet(self) -> np.ndarray:
        # Packet indices 0..coherence_packets-1 use the exact same tap gains.
        # Draw the next independent Rayleigh block only at the block boundary.
        if (
            self.packet_index > 0
            and self.packet_index % self.coherence_packets == 0
        ):
            previous_response = self.response
            self.gains = np.sqrt(self.powers / 2.0) * (
                self.rng.standard_normal(self.powers.size)
                + 1j * self.rng.standard_normal(self.powers.size)
            )
            innovation = _normalized_frequency_response(
                self.gains, self.delays_s, self.sample_rate_hz,
            )
            # Evolve the frequency response exactly at the packet-block
            # boundary.  The new response is then held for the next block.
            self.response = (
                self.evolution_alpha * previous_response
                + (1.0 - self.evolution_alpha) * innovation
            )
        self.packet_index += 1
        return self.current_response()

    @property
    def block_index(self) -> int:
        """Zero-based block containing the most recently returned packet."""
        return max(0, self.packet_index - 1) // self.coherence_packets

    @property
    def packet_in_block(self) -> int:
        """One-based position of the most recently returned packet."""
        if self.packet_index == 0:
            return 0
        return ((self.packet_index - 1) % self.coherence_packets) + 1


def build_indoor_block_fading_state(
    profile: str,
    seed: int,
    coherence_packets: int,
    *,
    evolution_alpha: float = DEFAULT_CHANNEL_EVOLUTION_ALPHA,
    n_paths: int = 12,
    sample_rate_hz: float = SAMPLE_RATE_HZ,
) -> Tuple[IndoorBlockFadingState, dict]:
    """Build a seeded Rayleigh TDL with an exact packet-count block hold."""
    if profile in ENV_PROFILES:
        state=EnvironmentState(profile,seed,sample_rate_hz)
        return state,state.metadata()
    delays_s, powers, metadata = _indoor_profile_taps(profile, n_paths)
    rng = np.random.default_rng(int(seed))
    gains = np.sqrt(powers / 2.0) * (
        rng.standard_normal(powers.size) + 1j * rng.standard_normal(powers.size)
    )
    coherence = max(1, int(coherence_packets))
    alpha = float(evolution_alpha)
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("evolution_alpha must be between 0 and 1")
    state = IndoorBlockFadingState(
        delays_s=delays_s,
        powers=powers,
        gains=gains,
        response=_normalized_frequency_response(
            gains, delays_s, float(sample_rate_hz),
        ),
        coherence_packets=coherence,
        evolution_alpha=alpha,
        sample_rate_hz=float(sample_rate_hz),
        rng=rng,
    )
    return state, {
        **metadata,
        "seed": int(seed),
        "fading_mode": "block_rayleigh",
        "coherence_packets": coherence,
        "packet_correlation": alpha,
        "channel_evolution_alpha": alpha,
        "block_transition": (
            f"H(t)={alpha:g}*H(t-1)+{1.0 - alpha:g}*H_innovation(t)"
        ),
    }


def build_indoor_channel_H(
    profile: str,
    seed: int,
    *,
    n_paths: int = 12,
    sample_rate_hz: float = SAMPLE_RATE_HZ,
) -> Tuple[np.ndarray, dict]:
    """Build one normalized, packet-static fractional-delay indoor channel."""
    if profile in ENV_PROFILES:
        state=EnvironmentState(profile,seed,sample_rate_hz,speed_kmh=0)
        return state.current_response(),state.metadata()
    delays_s, powers, metadata = _indoor_profile_taps(profile, n_paths)

    rng = np.random.default_rng(int(seed))
    phases = rng.uniform(-np.pi, np.pi, delays_s.size)
    if profile == "residential_los":
        phases[0] = 0.0
    gains = np.sqrt(powers) * np.exp(1j * phases)
    H = _normalized_frequency_response(gains, delays_s, sample_rate_hz)
    return H, {
        **metadata,
        "seed": int(seed),
        "fading_mode": "static",
        "coherence_packets": None,
        "packet_correlation": 1.0,
    }


# ---------------------------------------------------------------------------
# 2-tap multipath
# ---------------------------------------------------------------------------

def build_overlay_H(
    alpha_pct: int,
    tau: int,
    theta: Optional[float] = None,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, float]:
    """Build the 2-tap frequency response H[k] for the GUI multipath model.

    Parameters
    ----------
    alpha_pct : int
        Reflection amplitude in percent (0-100), maps to ``alpha = pct/100``.
    tau : int
        Reflection delay in FFT bins. GUI choices are {2, 4, 6, 8}.
    theta : float, optional
        Reflection phase in radians. If ``None``, drawn uniformly from
        ``[0, 2π)`` — using ``rng`` when provided, otherwise the global
        ``np.random`` state (which matches legacy backend behavior).
    rng : np.random.Generator, optional
        RNG used to draw ``theta`` when it is not specified.

    Returns
    -------
    (H, theta_used) : tuple
        ``H`` is a complex128 array of shape (64,). ``theta_used`` is the
        actual reflection phase used (echoed back so callers can record it).
    """
    alpha = alpha_pct / 100.0
    if theta is None:
        if rng is not None:
            theta = float(rng.uniform(0.0, 2.0 * np.pi))
        else:
            theta = float(np.random.uniform(0.0, 2.0 * np.pi))
    h = np.zeros(N_FFT, dtype=np.complex128)
    h[0] = 1.0
    h[tau] = alpha * np.exp(1j * theta)
    H = np.fft.fft(h)
    return H, theta






# ---------------------------------------------------------------------------
# AWGN (active-subcarrier-calibrated)
# ---------------------------------------------------------------------------







# ---------------------------------------------------------------------------
# Receiver-side residual CFO (creates ICI)
# ---------------------------------------------------------------------------



