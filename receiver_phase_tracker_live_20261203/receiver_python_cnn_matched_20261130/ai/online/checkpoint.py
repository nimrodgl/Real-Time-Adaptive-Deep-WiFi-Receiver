"""Checkpoint loading for the online Bayesian equalizer.

The on-disk format is a NumPy ``.npz`` archive produced by the offline
checkpoint exporter.  Two versions are supported:

- v2 (current): native precision-DLR factorization.  The diagonal
  precision is stored as ``theta_log_prec_flat`` and the optional
  low-rank factor as ``theta_W_flat``.
- v1 (legacy): covariance-DLR with ``theta_logvar_flat`` and an
  optional low-rank factor ``theta_U_flat``.  Converted to precision
  via Woodbury at load time; the low-rank component cannot be
  expressed in v2's precision-DLR form and is dropped.

The checkpoint version is read from the optional ``checkpoint_version``
field; absence implies v1.
"""

from pathlib import Path
from typing import Union

import numpy as np

from ai.online.model import BayesianOnlineModel


def load_checkpoint(
    checkpoint_path: Union[str, Path],
    model: BayesianOnlineModel,
) -> None:
    """Load a BONG ``.npz`` checkpoint into ``model``'s precision-DLR state.

    Args:
        checkpoint_path: Path to the ``.npz`` checkpoint file.
        model: A ``BayesianOnlineModel`` instance to initialise.

    Raises:
        FileNotFoundError: If ``checkpoint_path`` does not exist.
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    data = np.load(checkpoint_path, allow_pickle=True)

    mu = data["theta_mu_flat"].astype(np.float64)
    version = int(data["checkpoint_version"]) if "checkpoint_version" in data else 1

    if version >= 2:
        psi_d = np.exp(data["theta_log_prec_flat"].astype(np.float64))
        if (
            "theta_W_flat" in data
            and data["theta_W_flat"].size > 0
            and data["theta_W_flat"].shape[1] > 0
        ):
            psi_W = data["theta_W_flat"].astype(np.float64)
        else:
            psi_W = None
    else:
        # v1 legacy: covariance-DLR → convert to precision diagonal via Woodbury.
        d = np.exp(data["theta_logvar_flat"].astype(np.float64))
        if (
            "theta_U_flat" in data
            and data["theta_U_flat"].size > 0
            and data["theta_U_flat"].shape[1] > 0
        ):
            U = data["theta_U_flat"].astype(np.float64)
            inv_d = 1.0 / d
            R_rank = U.shape[1]
            M = np.eye(R_rank) + (U * inv_d[:, None]).T @ U
            M_inv = np.linalg.inv(M)
            U_scaled = U * inv_d[:, None]
            correction = np.sum((U_scaled @ M_inv) * U_scaled, axis=1)
            psi_d = inv_d - correction
        else:
            psi_d = 1.0 / d
        psi_d = np.maximum(psi_d, 1e-8)
        psi_W = None

    model.initialize_state_precision_dlr(mu, psi_d=psi_d, psi_W=psi_W)
    if "modulation_adapter_bps" in data or "modulation_adapter_gains" in data:
        if not {
            "modulation_adapter_bps", "modulation_adapter_gains"
        }.issubset(data.files):
            raise ValueError(
                "Checkpoint must contain both modulation adapter arrays"
            )
        model.configure_modulation_adapters(
            data["modulation_adapter_bps"],
            data["modulation_adapter_gains"],
        )
    if "qam16_region_adapter_gains" in data:
        model.configure_qam16_region_adapters(
            data["qam16_region_adapter_gains"]
        )
    model.confidence_adapter_rules.clear()
    confidence_fields = {
        "confidence_adapter_rule_bps",
        "confidence_adapter_rule_gap_min",
        "confidence_adapter_rule_gap_max",
        "confidence_adapter_rule_gain_real",
        "confidence_adapter_rule_gain_imag",
        "confidence_adapter_rule_region",
    }
    present_confidence_fields = confidence_fields.intersection(data.files)
    if present_confidence_fields:
        if present_confidence_fields != confidence_fields:
            missing = sorted(confidence_fields - present_confidence_fields)
            raise ValueError(
                f"Checkpoint confidence adapter is missing arrays: {missing}"
            )
        rule_bps = np.asarray(
            data["confidence_adapter_rule_bps"], dtype=np.int64
        ).reshape(-1)
        rule_gap_min = np.asarray(
            data["confidence_adapter_rule_gap_min"], dtype=np.float64
        ).reshape(-1)
        rule_gap_max = np.asarray(
            data["confidence_adapter_rule_gap_max"], dtype=np.float64
        ).reshape(-1)
        rule_gain_real = np.asarray(
            data["confidence_adapter_rule_gain_real"], dtype=np.float64
        ).reshape(-1)
        rule_gain_imag = np.asarray(
            data["confidence_adapter_rule_gain_imag"], dtype=np.float64
        ).reshape(-1)
        rule_region = np.asarray(
            data["confidence_adapter_rule_region"]
        ).astype(str).reshape(-1)
        if len({
            len(rule_bps), len(rule_gap_min), len(rule_gap_max),
            len(rule_gain_real), len(rule_gain_imag), len(rule_region),
        }) != 1:
            raise ValueError(
                "Checkpoint confidence adapter arrays must have equal lengths"
            )
        for bps in np.unique(rule_bps):
            indices = np.flatnonzero(rule_bps == bps)
            rules = [{
                "gap_min": float(rule_gap_min[index]),
                "gap_max": float(rule_gap_max[index]),
                "gain_real": float(rule_gain_real[index]),
                "gain_imag": float(rule_gain_imag[index]),
                "region": str(rule_region[index]),
            } for index in indices]
            model.configure_confidence_adapter(int(bps), rules)
    model.ls_guard_by_bps.clear()

    if "ls_guard_bps" in data:
        guard_bps = np.asarray(data["ls_guard_bps"], dtype=np.int64).reshape(-1)
        guard_enabled = np.asarray(data["ls_guard_enabled"], dtype=bool).reshape(-1)
        guard_reliability = np.asarray(
            data["ls_guard_reliability_margin"], dtype=np.float64
        ).reshape(-1)
        guard_improvement = np.asarray(
            data["ls_guard_improvement_margin"], dtype=np.float64
        ).reshape(-1)
        guard_minimum_gap = (
            np.asarray(data["ls_guard_minimum_gap"], dtype=np.float64).reshape(-1)
            if "ls_guard_minimum_gap" in data
            else np.zeros_like(guard_reliability)
        )
        lengths = {
            len(guard_bps), len(guard_enabled), len(guard_reliability),
            len(guard_improvement), len(guard_minimum_gap),
        }
        if len(lengths) != 1:
            raise ValueError("Checkpoint LS-guard arrays must have equal lengths")
        for bps, enabled, reliability, improvement, minimum_gap in zip(
            guard_bps, guard_enabled, guard_reliability, guard_improvement,
            guard_minimum_gap,
        ):
            model.configure_ls_guard(
                int(bps), bool(enabled), float(reliability), float(improvement),
                minimum_ls_gap=float(minimum_gap),
            )

    if "ls_guard_rule_bps" in data:
        rule_bps = np.asarray(data["ls_guard_rule_bps"], dtype=np.int64).reshape(-1)
        rule_min = np.asarray(
            data["ls_guard_rule_gap_min"], dtype=np.float64
        ).reshape(-1)
        rule_max = np.asarray(
            data["ls_guard_rule_gap_max"], dtype=np.float64
        ).reshape(-1)
        rule_improvement = np.asarray(
            data["ls_guard_rule_improvement_margin"], dtype=np.float64
        ).reshape(-1)
        has_rule_region = "ls_guard_rule_region" in data
        rule_region = (
            np.asarray(data["ls_guard_rule_region"]).astype(str).reshape(-1)
            if has_rule_region
            else np.full(len(rule_bps), "all", dtype="U8")
        )
        if len({
            len(rule_bps), len(rule_min), len(rule_max),
            len(rule_improvement), len(rule_region),
        }) != 1:
            raise ValueError("Checkpoint LS-guard rule arrays must have equal lengths")
        for bps in np.unique(rule_bps):
            guard = model.ls_guard_by_bps.get(int(bps), {})
            rules = []
            for index in np.flatnonzero(rule_bps == bps):
                rule = {
                    "ls_gap_min": float(rule_min[index]),
                    "ls_gap_max": float(rule_max[index]),
                    "improvement_margin": float(rule_improvement[index]),
                }
                if has_rule_region:
                    rule["region"] = str(rule_region[index])
                rules.append(rule)
            model.configure_ls_guard(
                int(bps),
                bool(guard.get("enabled", True)),
                float(guard.get("reliability_margin", 0.0)),
                float(guard.get("improvement_margin", 0.0)),
                rules=rules,
                minimum_ls_gap=float(guard.get("minimum_ls_gap", 0.0)),
            )
