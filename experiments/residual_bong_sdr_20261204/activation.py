# SPDX-License-Identifier: MIT
"""Explicit activation for the worker and Windows-spawned SDR processing lanes."""
import importlib.util
from pathlib import Path


def activate():
    root = Path(__file__).resolve().parents[2]
    path = root / 'receiver_phase_tracker_live_20261203/experiments/numpy_cpu_20261130/activation.py'
    spec = importlib.util.spec_from_file_location('_rbs_numpy_activation', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    module.activate()
    import sys
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    from runtime import install
    install()
