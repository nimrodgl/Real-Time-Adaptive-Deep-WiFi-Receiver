"""Export auditable run metadata without acquiring or rescoring SDR packets."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def runtime_metadata() -> dict:
    """Describe the actual runtime; unknown physical RF details remain unknown."""
    versions = {}
    for name in ("numpy", "scipy", "pyzmq", "PyQt5", "psutil"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    processor = platform.processor() or None
    if sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                               r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                processor = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    physical_cores = affinity = memory_bytes = None
    try:
        import psutil
    except ImportError:
        pass
    else:
        try:
            physical_cores = psutil.cpu_count(logical=False)
            memory_bytes = psutil.virtual_memory().total
            if hasattr(psutil.Process(), "cpu_affinity"):
                affinity = psutil.Process().cpu_affinity()
        except (OSError, psutil.Error):
            pass
    return {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.platform(), "processor": processor,
        "logical_cpus": os.cpu_count(), "physical_cores": physical_cores,
        "memory_bytes": memory_bytes, "process_affinity_cpus": affinity,
        "python": sys.version, "python_executable": sys.executable,
        "package_versions": versions,
        "thread_environment": {key: os.environ.get(key) for key in (
            "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
        "cpu_scope": "host runtime; not a measurement of SDR ARM execution",
    }


def receiver_metadata(controller) -> dict:
    """Record the actual initialized pilot model sizes and application policies."""
    bridge = getattr(controller, "_ai_bridge", None)
    result = {"ltf_mode": getattr(bridge, "_ltf_bong_mode", None), "pilot_branches": {}}
    for label, name in (("BONG", "_pilot_bong"), ("one_step_SGD", "_pilot_sgd")):
        model = getattr(bridge, name, None)
        if model is None:
            continue
        values = {key: getattr(model, key, None) for key in (
            "total_params", "online_trainable_params", "optimizer", "residual_basis",
            "optimizer_neutral_inference", "learning_rate", "packet_retention",
            "bpsk_phase_mode", "qpsk_causal_innovation", "qpsk_residual_strength",
            "qam16_bong_pilot_mode", "qam16_bong_phase_strength",
            "qam16_bong_phase_adaptive_max_strength", "nonlinear_feature_dim")}
        values["class"] = type(model).__name__
        result["pilot_branches"][label] = values
    waveform=getattr(bridge,"_waveform_receiver",None)
    if waveform is not None:
        from ai.online.waveform_pilot import WAVEFORM_PROTOCOL
        result["qam16_data_receiver"]={
            "class":type(waveform).__name__,"protocol":dict(WAVEFORM_PROTOCOL),
            "branches":{label:{"optimizer":head.optimizer,
                "complex_mean_parameters":int(head.theta.size),
                "real_mean_parameters":int(2*head.theta.size),
                "packet_retention":head.retention,"prior_std":head.prior_std,
                "learning_rate":head.learning_rate if head.optimizer=='sgd' else None}
                for label,head in waveform.heads.items()},
            "scope":"16-QAM DATA only; pilot_branches above retain L-SIG/BPSK/QPSK settings"}
    result["data_receiver_profile"]=getattr(bridge,"_data_receiver_profile","legacy")
    result["lsig_channel_estimator"]=getattr(bridge,"_lsig_channel_estimator","current")
    receivers=getattr(bridge,"_waveform_receivers",{})
    if receivers:
        from ai.online.waveform_pilot import SIX_TAP_WAVEFORM_PROTOCOL
        result["waveform_data_receivers"]={str(bits):{
            "class":type(receiver).__name__,"protocol":dict(SIX_TAP_WAVEFORM_PROTOCOL),
            "bits_per_symbol":bits,"short_delay":receiver.short_delay,
            "branches":{label:{"optimizer":head.optimizer,
                "complex_mean_parameters":int(head.theta.size),
                "real_mean_parameters":int(2*head.theta.size),
                "packet_retention":head.retention,"prior_std":head.prior_std,
                "learning_rate":head.learning_rate if label=='sgd' else None}
                for label,head in receiver.heads.items()}}
            for bits,receiver in receivers.items()}
        result["qam16_data_receiver"]=result["waveform_data_receivers"]["4"]
        result["pilot_branches_scope"]="Legacy header bookkeeping only; DATA uses waveform_data_receivers"
    return result


def resolve(value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


