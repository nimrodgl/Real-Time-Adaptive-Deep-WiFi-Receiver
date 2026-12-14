"""Pure helpers for selecting and sizing the Pluto TX schedule."""

# A three-packet 20 MS/s schedule at 7 packets/s needs 8,571,429 samples.
# Keep it in Pluto cyclic DMA: streaming 20 MS/s IQ over the 100 Mb/s IIO
# link sends the long silence gaps across Ethernet and reduces RF cadence.
MAX_CYCLIC_SAMPLES = 9_000_000
STREAMING_BUFFER_SAMPLES = 262_144


def calculate_tx_schedule(sample_rate_hz, tx_rate_pps, packet_lengths):
    """Return loop timing, silence lengths, and the required IIO TX mode."""
    sample_rate_hz = int(sample_rate_hz)
    tx_rate_pps = float(tx_rate_pps)
    packet_lengths = [int(length) for length in packet_lengths]
    if sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be positive")
    if tx_rate_pps <= 0:
        raise ValueError("tx_rate_pps must be positive")
    if not packet_lengths or any(length <= 0 for length in packet_lengths):
        raise ValueError("packet_lengths must contain positive values")

    packet_count = len(packet_lengths)
    loop_period_samples = round(sample_rate_hz * packet_count / tx_rate_pps)
    payload_samples = sum(packet_lengths)
    silence_samples = loop_period_samples - payload_samples
    if silence_samples < 0:
        maximum_pps = sample_rate_hz * packet_count / payload_samples
        raise ValueError(
            f"TX rate {tx_rate_pps:g} pps is too high for the generated "
            f"waveforms; maximum is {maximum_pps:.2f} pps"
        )

    base_gap, remainder = divmod(silence_samples, packet_count)
    gap_lengths = [base_gap] * packet_count
    gap_lengths[-1] += remainder
    return {
        "loop_period_samples": loop_period_samples,
        "packet_lengths": packet_lengths,
        "packet_samples": payload_samples,
        "gap_lengths": gap_lengths,
        "silence_samples": silence_samples,
        "mode": (
            "cyclic"
            if loop_period_samples <= MAX_CYCLIC_SAMPLES
            else "streaming"
        ),
    }
