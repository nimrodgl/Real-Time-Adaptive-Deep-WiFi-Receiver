# SPDX-License-Identifier: MIT
"""Measured per-modulation presets shared by GUI and confirmatory sweeps."""
RATES=dict(bpsk_1_2=6.,qpsk_1_2=12.,qam16_1_2=10.,qam64_2_3=20.)
GD_STEPS=dict(bpsk_1_2=.01,qpsk_1_2=.01,qam16_1_2=3e-5,qam64_2_3=3e-5)
BITS_TO_MODE={1:'bpsk_1_2',2:'qpsk_1_2',4:'qam16_1_2',6:'qam64_2_3'}

def gui_rate(mode,requested):
    """Use measured defaults as the ceiling while preserving a lower user rate."""
    return min(float(requested),RATES.get(mode,4.))

def apply_gui_step(head,bits):
    """Called after optimizer installation; inherited by each spawned GUI lane."""
    import os
    if os.environ.get('WIFI_GUI_CALIBRATED_PRESET')=='1':
        head.learning_rate=GD_STEPS[BITS_TO_MODE[bits]]
    return head.learning_rate
