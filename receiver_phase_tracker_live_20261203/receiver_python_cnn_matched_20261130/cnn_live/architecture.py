# SPDX-License-Identifier: MIT
"""Shared deployed architecture metadata for GUI, receipts and sweep audits."""
def describe(bits):
    if bits in (1,2):
        return dict(architecture='compact12',adaptive_real_parameters=12,CNN_channels=2,
                    inference_real_parameters=38,thresholds_adaptive=False)
    if bits in (4,6):
        return dict(architecture='combined36' if bits==4 else 'threshold20',
                    adaptive_real_parameters=36 if bits==4 else 20,CNN_channels=4,
                    inference_real_parameters=60 if bits==4 else 68,thresholds_adaptive=True)
    raise ValueError('Unsupported modulation')

def for_mode(mode):
    return describe({'bpsk_1_2':1,'qpsk_1_2':2,'qam16_1_2':4,'qam64_2_3':6}[mode])
