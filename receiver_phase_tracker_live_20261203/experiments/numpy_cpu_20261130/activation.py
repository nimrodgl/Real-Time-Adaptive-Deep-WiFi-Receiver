# SPDX-License-Identifier: MIT
"""Opt in explicitly, including Windows-spawned CNN workers."""
def activate():
    from cnn_live import bootstrap
    from optimizations import install_receiver
    if getattr(bootstrap.install,'_numpy_cpu_enabled',False):return
    previous=bootstrap.install
    def install(bridge,bits):
        previous(bridge,bits)
        install_receiver(bridge._waveform_receivers[bits])
    install._numpy_cpu_enabled=True
    bootstrap.install=install
