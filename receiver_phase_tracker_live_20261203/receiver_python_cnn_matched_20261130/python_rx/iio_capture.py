# SPDX-License-Identifier: MIT
"""Standalone direct-libiio power measurement; normal RX keeps ARM UDP."""
from python_radio.native_iio import NativeIio
def measure_power(uri,lo_hz,sample_rate_hz,gain_mode,gain_db,count=32768):
    with NativeIio(uri) as radio:
        return radio.capture_power(lo_hz,sample_rate_hz,gain_mode,gain_db,count)
