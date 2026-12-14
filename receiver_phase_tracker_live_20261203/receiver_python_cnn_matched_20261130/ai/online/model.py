"""
Online Bayesian model: NumPy-only implementation for continual learning.
Equalizer + analytic demapper architecture with multi-modulation support.
"""

import time

import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Union

from ai.common.data_io import seq_mask, data_idx_52, pilot_idx_52, get_long_frame_labels_52

SUPPORTED_BPS = (1, 2, 4)


def _build_constellation(bits_per_symbol: int) -> np.ndarray:
    """Build unit-average-power QAM constellation as [M, 2] (Re, Im)."""
    M = 2 ** bits_per_symbol
    if M == 2:
        pts = np.array([[-1.0, 0.0], [1.0, 0.0]], dtype=np.float64)
        return pts
    k = int(np.sqrt(M))
    levels = np.arange(-k + 1, k, 2, dtype=np.float64)
    I, Q = np.meshgrid(levels, levels[::-1])
    pts = np.stack([I.ravel(), Q.ravel()], axis=1)
    pts /= np.sqrt(np.mean(pts[:, 0] ** 2 + pts[:, 1] ** 2))
    return pts


def _build_bit_map(bits_per_symbol: int) -> np.ndarray:
    """Build [M, bits_per_symbol] bit-map table (MSB-first, natural ordering)."""
    M = 2 ** bits_per_symbol
    bit_map = np.zeros((M, bits_per_symbol), dtype=np.float64)
    for i in range(M):
        for b in range(bits_per_symbol):
            bit_map[i, b] = float((i >> (bits_per_symbol - 1 - b)) & 1)
    return bit_map


def conv1d_same_padding(x: np.ndarray, weight: np.ndarray, bias: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Conv1d with 'same' padding (output length = input length).

    Args:
        x: Input [C_in, L]
        weight: Weight [C_out, C_in, kernel_size]
        bias: Optional bias [C_out]

    Returns:
        Output [C_out, L]
    """
    C_out, C_in, kernel_size = weight.shape
    assert kernel_size % 2 == 1, f"kernel_size must be odd, got {kernel_size}"
    L = x.shape[1]
    pad = (kernel_size - 1) // 2

    if pad > 0:
        x_padded = np.pad(x, ((0, 0), (pad, pad)), mode='constant')
    else:
        x_padded = x

    # im2col: stack all kernel-offset slices → [C_in, K, L], then flatten to [C_in*K, L]
    cols = np.stack([x_padded[:, k:k + L] for k in range(kernel_size)], axis=1)  # [C_in, K, L]
    cols = cols.reshape(C_in * kernel_size, L)                                    # [C_in*K, L]

    # Single BLAS matmul replaces the triple Python loop
    output = weight.reshape(C_out, C_in * kernel_size) @ cols                    # [C_out, L]

    if bias is not None:
        output += bias[:, None]

    return output


def relu(x: np.ndarray) -> np.ndarray:
    """ReLU activation."""
    return np.maximum(0, x)


def relu_backward(dout: np.ndarray, pre_activation: np.ndarray) -> np.ndarray:
    """
    ReLU backward pass.

    Args:
        dout: Gradient w.r.t. ReLU output [D, C, L]
        pre_activation: Input to ReLU (before activation) [C, L]

    Returns:
        dx: Gradient w.r.t. ReLU input [D, C, L]
    """
    mask = (pre_activation > 0).astype(dout.dtype)
    dx = dout * mask[None, :, :]
    return dx


def elementwise_mul_backward(
    dout: np.ndarray,
    x: np.ndarray,
    scale: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Elementwise multiplication backward pass.
    Forward: x_scaled = x * scale

    Args:
        dout: Gradient w.r.t. x_scaled [D, 2, 52]
        x: Original input (before scaling) [2, 52]
        scale: Scale parameter [2, 52]

    Returns:
        (dx, dscale)
    """
    dx = dout * scale[None, :, :]
    dscale = dout * x[None, :, :]
    return dx, dscale


def conv1d_same_backward(
    dout: np.ndarray,
    x: np.ndarray,
    w: np.ndarray,
    bias_present: bool
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """
    Conv1d backward pass matching exact forward semantics.
    Fully vectorised over the D (Jacobian output dimension) axis — no Python
    loops over D.  The only remaining Python loop is over kernel_size (K=3),
    which is a compile-time-small constant.

    Args:
        dout: Gradient w.r.t. output [D, C_out, L]
        x: Input to forward pass [C_in, L]
        w: Weight tensor [C_out, C_in, kernel_size]
        bias_present: Whether bias was used in forward pass

    Returns:
        (dx, dw, db)  with dx [D, C_in, L], dw [D, C_out, C_in, kernel_size]
    """
    D, C_out, L = dout.shape
    C_in = x.shape[0]
    kernel_size = w.shape[2]
    assert kernel_size % 2 == 1, f"kernel_size must be odd, got {kernel_size}"

    pad = (kernel_size - 1) // 2
    if pad > 0:
        x_padded = np.pad(x, ((0, 0), (pad, pad)), mode='constant')
    else:
        x_padded = x

    # im2col of x: [C_in, K, L]
    cols = np.stack([x_padded[:, k:k + L] for k in range(kernel_size)], axis=1)

    # ---- dw: single BLAS DGEMM instead of einsum ----
    # dw[d,o,i,k] = sum_l dout[d,o,l] * cols[i,k,l]
    # Reshape: dout → [D*C_out, L],  cols → [C_in*K, L]
    # dw_flat = dout_2d @ cols_2d.T  →  [D*C_out, C_in*K]
    cols_2d = cols.reshape(C_in * kernel_size, L)                         # [C_in*K, L]
    dw_flat = dout.reshape(D * C_out, L) @ cols_2d.T                     # [D*C_out, C_in*K]
    dw = dw_flat.reshape(D, C_out, C_in, kernel_size)                    # [D, C_out, C_in, K]

    # ---- dx via transposed convolution: single DGEMM instead of batched transpose ----
    # d_cols_flat[d,j,l] = sum_o w_2d[o,j] * dout[d,o,l]
    # Flatten D and L into one axis to get a single DGEMM:
    #   dout_2d [D*L, C_out] (contiguous after reshape of transposed copy) @ w_2d.T? No —
    #   better: reshape dout to [D, C_out, L] → [C_out, D*L] via T for a single call.
    # Equivalent: (dout reshaped to [D*C_out, L]).T @ w.T gives wrong grouping.
    # Cleanest: treat as [D*L, C_out] = dout.reshape(D,C_out,L).transpose(0,2,1).reshape(D*L, C_out)
    # but that requires a contiguous copy.  Instead: reshape dout [D,C_out,L] to [D, C_out*L],
    # keep w_2d as [C_out, C_in*K], and note d_cols[d,j,l] = sum_o w_2d[o,j]*dout[d,o,l] is
    # equivalent to: for each d, [C_in*K, L] = w_2d.T @ dout[d].  Batch this as:
    #   dout_2d = dout.reshape(D, C_out, L)  (already this shape)
    #   d_cols_flat [D, C_in*K, L] = w_2d.T @ dout reshaped so C_out contracts first.
    # Single contiguous DGEMM: w_2d.T [C_in*K, C_out] @ dout.reshape(D*... needs 2d.
    # Use: [C_in*K, D*L] = w_2d.T @ dout.reshape(C_out, D*L) then transpose+reshape.
    w_2d = w.reshape(C_out, C_in * kernel_size)                          # [C_out, C_in*K]
    dout_cl = np.ascontiguousarray(dout.transpose(1, 0, 2)).reshape(C_out, D * L)  # [C_out, D*L]
    d_cols_cl = w_2d.T @ dout_cl                                         # [C_in*K, D*L]
    d_cols_flat = d_cols_cl.reshape(C_in * kernel_size, D, L).transpose(1, 0, 2)  # [D, C_in*K, L]
    d_cols = d_cols_flat.reshape(D, C_in, kernel_size, L)                # [D, C_in, K, L]

    # scatter-add: dx_padded[:, :, k:k+L] += d_cols[:, :, k, :]
    # Only K=3 iterations — acceptable
    if pad > 0:
        dx_padded = np.zeros((D, C_in, L + 2 * pad), dtype=dout.dtype)
        for k in range(kernel_size):
            dx_padded[:, :, k:k + L] += d_cols[:, :, k, :]
        dx = dx_padded[:, :, pad:pad + L]
    else:
        dx = np.zeros((D, C_in, L), dtype=dout.dtype)
        for k in range(kernel_size):
            dx += d_cols[:, :, k, :]

    # ---- db ----
    db = np.sum(dout, axis=2) if bias_present else None  # [D, C_out]

    return dx, dw, db


class BayesianOnlineModel:
    """
    Online Bayesian equalizer + analytic demapper model.
    NumPy-only, supports BPSK / QPSK / 16-QAM via switchable demapper.
    The CNN equalizer outputs [2, 52] (equalized I/Q) and the parameter count
    is modulation-independent.
    """

    def __init__(self, architecture_id: str, model_hparams: Dict[str, Any],
                 output_space: str = "logits", dlr_rank: int = 10):
        if architecture_id != "bayesian_equalizer_symbol_logits_1d":
            raise ValueError(f"Unsupported architecture_id: {architecture_id}")

        self.architecture_id = architecture_id
        self.output_space = output_space
        self.dlr_rank = dlr_rank

        self.in_dim = model_hparams["in_dim"]
        self.hidden_channels = tuple(model_hparams["hidden_channels"])
        self.kernel_size = model_hparams["kernel_size"]
        self.bits_per_symbol = model_hparams.get("bits_per_symbol", 1)
        assert self.kernel_size % 2 == 1, f"kernel_size must be odd, got {self.kernel_size}"

        self._build_parameter_layout()

        self._constellations: Dict[int, np.ndarray] = {}
        self._bit_maps: Dict[int, np.ndarray] = {}
        for bps in SUPPORTED_BPS:
            self._constellations[bps] = _build_constellation(bps)
            self._bit_maps[bps] = _build_bit_map(bps)

        # Precision-DLR state: Σ⁻¹ = diag(psi_d) + psi_W @ psi_W^T
        self.mu: Optional[np.ndarray] = None       # [P]
        self.psi_d: Optional[np.ndarray] = None    # [P]  precision diagonal
        self.psi_W: Optional[np.ndarray] = None    # [P, r]  precision low-rank factor
        self.mu0: Optional[np.ndarray] = None      # [P]
        self.psi_d0: Optional[np.ndarray] = None   # [P]
        self.psi_W0: Optional[np.ndarray] = None   # [P, r]
        self._last_update_metrics: Optional[Dict[str, float]] = None
        self.ls_guard_by_bps: Dict[int, Dict[str, Any]] = {}
        self.modulation_adapter_gains: Dict[int, np.ndarray] = {
            bps: np.array([1.0, 0.0], dtype=np.float64)
            for bps in SUPPORTED_BPS
        }
        self.qam16_region_adapter_gains = np.array(
            [[1.0, 0.0], [1.0, 0.0]], dtype=np.float64
        )
        self.confidence_adapter_rules: Dict[int, List[Dict[str, Any]]] = {}

    def _build_parameter_layout(self) -> None:
        """Build stable parameter ordering for N conv layers + classifier."""
        param_names = []
        param_shapes = []
        self._n_conv_layers = len(self.hidden_channels)

        param_names.append("diag_scale.mu")
        param_shapes.append((2, 52))

        # N conv layers: conv1, conv2, ..., convN
        in_ch = self.in_dim
        for i, out_ch in enumerate(self.hidden_channels):
            layer_name = f"conv{i + 1}"
            param_names.append(f"{layer_name}.weight.mu")
            param_shapes.append((out_ch, in_ch, self.kernel_size))
            param_names.append(f"{layer_name}.bias.mu")
            param_shapes.append((out_ch,))
            in_ch = out_ch

        param_names.append("classifier.weight.mu")
        param_shapes.append((2, self.hidden_channels[-1], 1))
        param_names.append("classifier.bias.mu")
        param_shapes.append((2,))

        self._param_names = param_names
        self._param_shapes = param_shapes

        name_to_slice = {}
        idx = 0
        for name, shape in zip(param_names, param_shapes):
            numel = int(np.prod(shape))
            name_to_slice[name] = (idx, idx + numel)
            idx += numel

        self._name_to_slice = name_to_slice
        self.total_params = idx

    @property
    def param_names(self) -> List[str]:
        return self._param_names

    @property
    def param_shapes(self) -> List[Tuple[int, ...]]:
        return self._param_shapes

    @property
    def name_to_slice(self) -> Dict[str, Tuple[int, int]]:
        return self._name_to_slice

    def initialize_state_precision_dlr(self, mu: np.ndarray, psi_d: np.ndarray,
                                        psi_W: Optional[np.ndarray] = None) -> None:
        """Initialize from precision-DLR components: Σ⁻¹ = diag(psi_d) + psi_W @ psi_W^T."""
        P = self.total_params
        if len(mu) != P:
            raise ValueError(f"mu length {len(mu)} != {P}")
        if len(psi_d) != P:
            raise ValueError(f"psi_d length {len(psi_d)} != {P}")

        self.mu = mu.astype(np.float64).copy()
        self.mu0 = mu.astype(np.float64).copy()
        self.psi_d = psi_d.astype(np.float64).copy()
        self.psi_d0 = psi_d.astype(np.float64).copy()

        r = self.dlr_rank
        if psi_W is not None and psi_W.size > 0:
            self.psi_W = psi_W.astype(np.float64).copy()
            self.psi_W0 = psi_W.astype(np.float64).copy()
        else:
            self.psi_W = np.zeros((P, max(r, 0)), dtype=np.float64)
            self.psi_W0 = np.zeros((P, max(r, 0)), dtype=np.float64)




    # ------------------------------------------------------------------ #
    #  Equalizer (CNN) forward
    # ------------------------------------------------------------------ #

    def configure_modulation_adapters(
        self, bits_per_symbol: np.ndarray, gains: np.ndarray
    ) -> None:
        """Install symmetry-preserving complex correction gains."""
        bps_values = np.asarray(bits_per_symbol, dtype=np.int64).reshape(-1)
        gain_values = np.asarray(gains, dtype=np.float64)
        if gain_values.shape != (len(bps_values), 2):
            raise ValueError(
                "Modulation adapter gains must have shape "
                f"({len(bps_values)}, 2), got {gain_values.shape}"
            )
        if not np.all(np.isfinite(gain_values)):
            raise ValueError("Modulation adapter gains must be finite")
        for bps, gain in zip(bps_values, gain_values):
            if int(bps) not in SUPPORTED_BPS:
                raise ValueError(f"Unsupported adapter bits_per_symbol: {bps}")
            self.modulation_adapter_gains[int(bps)] = gain.copy()
            if int(bps) == 4:
                self.qam16_region_adapter_gains[:] = gain

    def configure_qam16_region_adapters(self, gains: np.ndarray) -> None:
        """Install 16QAM gains ordered as inner then edge/corner."""
        values = np.asarray(gains, dtype=np.float64)
        if values.shape != (2, 2):
            raise ValueError(
                "16QAM region adapter gains must have shape (2, 2), "
                f"got {values.shape}"
            )
        if not np.all(np.isfinite(values)):
            raise ValueError("16QAM region adapter gains must be finite")
        self.qam16_region_adapter_gains = values.copy()
        self.modulation_adapter_gains[4] = values[1].copy()

    def configure_confidence_adapter(
        self, bits_per_symbol: int, rules: List[Dict[str, Any]],
    ) -> None:
        """Install LS-confidence-dependent correction gains for one modulation."""
        bps = int(bits_per_symbol)
        if bps not in SUPPORTED_BPS:
            raise ValueError(f"Unsupported adapter bits_per_symbol: {bps}")
        validated: List[Dict[str, Any]] = []
        for rule in rules:
            gap_min = float(rule["gap_min"])
            gap_max = float(rule["gap_max"])
            gain_real = float(rule["gain_real"])
            gain_imag = float(rule.get("gain_imag", 0.0))
            region = str(rule.get("region", "all"))
            if not np.all(np.isfinite((gap_min, gain_real, gain_imag))):
                raise ValueError("Confidence adapter values must be finite")
            if np.isnan(gap_max) or gap_min < 0.0 or gap_max <= gap_min:
                raise ValueError("Confidence adapter gap range is invalid")
            if region not in {"all", "inner", "outer"}:
                raise ValueError(f"Unsupported confidence adapter region: {region}")
            if bps != 4 and region != "all":
                raise ValueError("Inner/outer confidence rules require 16QAM")
            validated.append({
                "gap_min": gap_min,
                "gap_max": gap_max,
                "gain_real": gain_real,
                "gain_imag": gain_imag,
                "region": region,
            })
        if validated:
            self.confidence_adapter_rules[bps] = validated
        else:
            self.confidence_adapter_rules.pop(bps, None)

    def _qam16_inner_mask(self, x_frame: np.ndarray) -> np.ndarray:
        """Classify LS subcarriers into ideal inner or outer decision cells."""
        constellation = self._constellations[4]
        symbols = np.asarray(x_frame, dtype=np.float64).T
        labels = np.sum(
            (symbols[:, None, :] - constellation[None, :, :]) ** 2, axis=2
        ).argmin(axis=1)
        levels = np.abs(constellation)
        inner_level = np.min(levels[levels > 1e-12])
        inner_labels = (
            (levels[:, 0] <= inner_level + 1e-12)
            & (levels[:, 1] <= inner_level + 1e-12)
        )
        return inner_labels[labels]

    def _adapter_gains_per_subcarrier(
        self, x_frame: np.ndarray, bits_per_symbol: int,
    ) -> np.ndarray:
        """Return one complex adapter gain for each subcarrier."""
        rules = self.confidence_adapter_rules.get(int(bits_per_symbol))
        if rules:
            constellation = self._constellations[int(bits_per_symbol)]
            symbols = np.asarray(x_frame, dtype=np.float64).T
            distances = np.sum(
                (symbols[:, None, :] - constellation[None, :, :]) ** 2,
                axis=2,
            )
            nearest = np.partition(distances, 1, axis=1)[:, :2]
            gap = nearest[:, 1] - nearest[:, 0]
            gains = np.zeros((x_frame.shape[1], 2), dtype=np.float64)
            inner = self._qam16_inner_mask(x_frame) if int(bits_per_symbol) == 4 else None
            for rule in rules:
                mask = (gap >= rule["gap_min"]) & (gap < rule["gap_max"])
                if rule["region"] == "inner":
                    mask &= inner
                elif rule["region"] == "outer":
                    mask &= ~inner
                gains[mask, 0] = rule["gain_real"]
                gains[mask, 1] = rule["gain_imag"]
            return gains
        if int(bits_per_symbol) != 4:
            return np.repeat(
                self.modulation_adapter_gains[int(bits_per_symbol)][None, :],
                x_frame.shape[1], axis=0,
            )
        inner = self._qam16_inner_mask(x_frame)
        return np.where(
            inner[:, None],
            self.qam16_region_adapter_gains[0][None, :],
            self.qam16_region_adapter_gains[1][None, :],
        )

    def _apply_modulation_adapter(
        self, z_base: np.ndarray, x_frame: np.ndarray,
        bits_per_symbol: Optional[int] = None,
        ls_reference: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Scale and rotate the CNN correction relative to its LS input."""
        bps = bits_per_symbol if bits_per_symbol is not None else self.bits_per_symbol
        reference = (
            x_frame.astype(np.float64)
            if ls_reference is None else np.asarray(ls_reference, dtype=np.float64)
        )
        gains = self._adapter_gains_per_subcarrier(reference, int(bps))
        correction = z_base.astype(np.float64) - reference
        adapted = np.empty_like(correction)
        adapted[0] = gains[:, 0] * correction[0] - gains[:, 1] * correction[1]
        adapted[1] = gains[:, 1] * correction[0] + gains[:, 0] * correction[1]
        return reference + adapted

    def _forward_equalizer(self, theta_mu_flat: np.ndarray, x_frame: np.ndarray,
                           bits_per_symbol: Optional[int] = None,
                           ls_input_scale: float = 1.0) -> np.ndarray:
        """CNN equalizer only, returns z_hat [2, 52]."""
        if not np.isfinite(ls_input_scale) or ls_input_scale <= 0.0:
            raise ValueError(f"ls_input_scale must be positive, got {ls_input_scale}")
        params = self.unpack_flat_to_named(theta_mu_flat)
        x = x_frame.astype(np.float32)
        x = x * params["diag_scale.mu"]
        h = x
        for i in range(self._n_conv_layers):
            layer = f"conv{i + 1}"
            h = relu(conv1d_same_padding(h, params[f"{layer}.weight.mu"], params[f"{layer}.bias.mu"]))
        z_base = conv1d_same_padding(
            h, params["classifier.weight.mu"], params["classifier.bias.mu"]
        )
        return self._apply_modulation_adapter(
            z_base, x_frame, bits_per_symbol=bits_per_symbol,
            ls_reference=x_frame / float(ls_input_scale),
        )

    # ------------------------------------------------------------------ #
    #  Analytic demapper
    # ------------------------------------------------------------------ #

    def _analytic_demapper(self, z_hat: np.ndarray,
                           bits_per_symbol: Optional[int] = None) -> np.ndarray:
        """
        Analytic soft demapper producing per-bit LLRs.

        Scoring:
          - Compute distances to all constellation points: d_m = ||z - s_m||_2
          - Convert to inverse-distance scores: a_m = 1/(d_m + eps_inv)
          - Softmax over constellation points to get symbol probabilities: p_m = softmax(a)_m
          - For each bit b, sum probability mass over symbols with that bit:
              q1 = sum_{m: bit_b(m)=1} p_m
              q0 = sum_{m: bit_b(m)=0} p_m
            and output LLR: log(q1) - log(q0).
        eps_inv=0.1 keeps scores bounded (max=10) so softmax never collapses to zero,
        making a separate log-epsilon unnecessary.
        """
        bps = bits_per_symbol if bits_per_symbol is not None else self.bits_per_symbol
        constellation = self._constellations[bps]  # [M, 2]
        bit_map = self._bit_maps[bps]              # [M, bps]
        M = constellation.shape[0]

        eps_inv = 0.1  # bounds max score to 10, preventing softmax collapse

        z = z_hat.T  # [52, 2]
        diff = z[:, None, :] - constellation[None, :, :]  # [52, M, 2]
        dist = np.sqrt(np.sum(diff ** 2, axis=2))  # [52, M]

        scores = 1.0 / (dist + eps_inv)  # [52, M]

        # Stable softmax over constellation points
        scores_max = np.max(scores, axis=1, keepdims=True)
        exp_scores = np.exp(scores - scores_max)
        p = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)  # [52, M]

        out = np.zeros((52, bps), dtype=np.float64)
        for b in range(bps):
            mask1 = bit_map[:, b] == 1.0
            q1 = np.sum(p[:, mask1], axis=1)  # [52]
            q0 = 1.0 - q1
            out[:, b] = np.log(q1) - np.log(q0)
        return out.T.flatten()  # [bps, 52] -> [bps*52]

    def _hard_demapper(self, z_hat: np.ndarray) -> np.ndarray:
        """Return nearest-constellation bit signs for deployment decisions."""
        constellation = self._constellations[self.bits_per_symbol]
        distances = np.sum(
            (z_hat.T[:, None, :] - constellation[None, :, :]) ** 2,
            axis=2,
        )
        labels = distances.argmin(axis=1)
        bits = self._bit_maps[self.bits_per_symbol][labels]
        return (2.0 * bits.T - 1.0).reshape(-1)

    # ------------------------------------------------------------------ #
    #  Demapper Jacobian  J_dem [D, 104]
    # ------------------------------------------------------------------ #

    def _demapper_jacobian(self, z_hat: np.ndarray,
                           bits_per_symbol: Optional[int] = None) -> np.ndarray:
        """
        Analytic Jacobian of the demapper w.r.t. z_hat.

        Block-diagonal: 52 independent blocks of [bps, 2], so J_dem has non-zero
        entries only at (row=b*52+k, col=Re/Im of z_hat[k]).

        Returns:
            J_dem [bps*52, 2*52]   (rows ordered as [bps, 52].flatten(),
                                     cols ordered as [2, 52].flatten())
        """
        bps = bits_per_symbol if bits_per_symbol is not None else self.bits_per_symbol
        constellation = self._constellations[bps]  # [M, 2]
        bit_map = self._bit_maps[bps]              # [M, bps]
        M = constellation.shape[0]
        D = bps * 52

        eps_inv = 0.1  # must match forward demapper

        z = z_hat.T  # [52, 2]
        diff = z[:, None, :] - constellation[None, :, :]  # [52, M, 2]
        dist = np.sqrt(np.sum(diff ** 2, axis=2))  # [52, M]

        scores = 1.0 / (dist + eps_inv)  # [52, M]

        # Softmax probabilities p_m
        scores_max = np.max(scores, axis=1, keepdims=True)
        exp_scores = np.exp(scores - scores_max)
        p = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)  # [52, M]

        # da_m/dz for a_m = 1/(dist + eps_inv), using a clamped distance in d(dist)/dz
        # dist_safe avoids division by zero when z lands exactly on a constellation point.
        dist_safe = np.maximum(dist, eps_inv)  # [52, M]
        denom = dist_safe * (dist + eps_inv) ** 2  # [52, M]
        da = -(diff / denom[:, :, None])  # [52, M, 2]

        # E_p[da] over constellation points
        E_da = np.sum(p[:, :, None] * da, axis=1)  # [52, 2]

        J_dem = np.zeros((D, 104), dtype=np.float64)
        k_idx = np.arange(52)

        for b in range(bps):
            mask1 = bit_map[:, b] == 1.0  # [M]
            q1 = np.sum(p[:, mask1], axis=1)  # [52]
            q0 = 1.0 - q1                      # [52]

            # dq1/dz = sum_{m in S1} p_m*(da_m - E[da])
            p1 = p[:, mask1]                    # [52, |S1|]
            da1 = da[:, mask1, :]               # [52, |S1|, 2]
            sum_p1_da1 = np.sum(p1[:, :, None] * da1, axis=1)  # [52, 2]
            dq1_dz = sum_p1_da1 - q1[:, None] * E_da  # [52, 2]

            # d/dz log(q1) - log(q0)
            factor = (1.0 / q1) + (1.0 / q0)  # [52]
            dLLR_dz = dq1_dz * factor[:, None]  # [52, 2]

            row_idx = b * 52 + k_idx
            J_dem[row_idx, k_idx] = dLLR_dz[:, 0]        # d/d Re(z_hat[k])
            J_dem[row_idx, 52 + k_idx] = dLLR_dz[:, 1]  # d/d Im(z_hat[k])

        return J_dem

    # ------------------------------------------------------------------ #
    #  Full forward  (equalizer + demapper)
    # ------------------------------------------------------------------ #

    def forward(
        self, x_frame: np.ndarray, ls_input_scale: float = 1.0,
    ) -> np.ndarray:
        """
        Forward pass: CNN equalizer + analytic demapper.

        Args:
            x_frame: Input frame [2, 52]

        Returns:
            Bit logits [bits_per_symbol * 52]
        """
        if self.mu is None:
            raise ValueError("State not initialized. Call initialize_state() first.")
        return self._forward_outputs(
            self.mu, x_frame, ls_input_scale=ls_input_scale
        )

    def configure_ls_guard(
        self,
        bits_per_symbol: int,
        enabled: bool,
        reliability_margin: float = 0.0,
        improvement_margin: float = 0.0,
        rules: Optional[List[Dict[str, float]]] = None,
        minimum_ls_gap: float = 0.0,
    ) -> None:
        """Configure the validation-calibrated LS fallback for one modulation."""
        guard = {
            "enabled": bool(enabled),
            "reliability_margin": float(reliability_margin),
            "improvement_margin": float(improvement_margin),
        }
        if minimum_ls_gap > 0.0:
            guard["minimum_ls_gap"] = float(minimum_ls_gap)
        if rules is not None:
            guard["rules"] = [dict(rule) for rule in rules]
        self.ls_guard_by_bps[int(bits_per_symbol)] = guard

    def equalize_cnn(
        self, x_frame: np.ndarray, ls_input_scale: float = 1.0
    ) -> np.ndarray:
        """Return the CNN equalizer output without LS decision arbitration."""
        if self.mu is None:
            raise ValueError("State not initialized. Call initialize_state() first.")
        return self._forward_equalizer(
            self.mu,
            x_frame,
            bits_per_symbol=self.bits_per_symbol,
            ls_input_scale=ls_input_scale,
        )

    def equalize_guarded(
        self, x_frame: np.ndarray, ls_input_scale: float = 1.0
    ) -> np.ndarray:
        """Return BONG or exact pre-normalization LS constellation coordinates."""
        if self.mu is None:
            raise ValueError("State not initialized. Call initialize_state() first.")
        z_hat = self.equalize_cnn(x_frame, ls_input_scale=ls_input_scale)
        guard = self.ls_guard_by_bps.get(self.bits_per_symbol)
        if not guard or not guard["enabled"]:
            return z_hat
        if not np.isfinite(ls_input_scale) or ls_input_scale <= 0.0:
            raise ValueError(f"ls_input_scale must be positive, got {ls_input_scale}")

        constellation = self._constellations[self.bits_per_symbol]
        ls_symbols = (x_frame / float(ls_input_scale)).T
        bong_symbols = z_hat.T
        ls_dist2 = np.sum(
            (ls_symbols[:, None, :] - constellation[None, :, :]) ** 2, axis=2
        )
        bong_dist2 = np.sum(
            (bong_symbols[:, None, :] - constellation[None, :, :]) ** 2, axis=2
        )
        ls_ordered = np.partition(ls_dist2, 1, axis=1)[:, :2]
        bong_ordered = np.partition(bong_dist2, 1, axis=1)[:, :2]
        ls_gap = ls_ordered[:, 1] - ls_ordered[:, 0]
        bong_gap = bong_ordered[:, 1] - bong_ordered[:, 0]
        ls_labels = np.argmin(ls_dist2, axis=1)
        bong_labels = np.argmin(bong_dist2, axis=1)
        same_decision = ls_labels == bong_labels
        if self.bits_per_symbol == 4:
            levels = np.abs(constellation)
            inner_level = np.min(levels[levels > 1e-12])
            inner_labels = (
                (levels[:, 0] <= inner_level + 1e-12)
                & (levels[:, 1] <= inner_level + 1e-12)
            )
            inner_region = inner_labels[ls_labels]
        else:
            inner_region = np.zeros_like(same_decision, dtype=bool)
        rules = guard.get("rules", [])
        if rules:
            accept_correction = np.zeros_like(same_decision, dtype=bool)
            for rule in rules:
                region = str(rule.get("region", "all"))
                region_mask = (
                    inner_region if region == "inner"
                    else ~inner_region if region == "outer"
                    else np.ones_like(same_decision, dtype=bool)
                )
                accept_correction |= (
                    region_mask
                    & (ls_gap >= float(rule["ls_gap_min"]))
                    & (ls_gap < float(rule["ls_gap_max"]))
                    & (
                        bong_gap
                        >= ls_gap + float(rule["improvement_margin"])
                    )
                )
        else:
            accept_correction = (
                (ls_gap <= guard["reliability_margin"])
                & (bong_gap >= ls_gap + guard["improvement_margin"])
            )
        accept_correction &= ls_gap >= float(guard.get("minimum_ls_gap", 0.0))
        use_bong = same_decision | accept_correction

        selected_labels = np.where(use_bong, bong_labels, ls_labels)
        return constellation[selected_labels].T

    def forward_guarded(
        self, x_frame: np.ndarray, ls_input_scale: float = 1.0
    ) -> np.ndarray:
        """Use BONG only for corrections admitted by the calibrated LS guard."""
        guard = self.ls_guard_by_bps.get(self.bits_per_symbol)
        if not guard or not guard["enabled"]:
            z_hat = self._forward_equalizer(
                self.mu, x_frame, bits_per_symbol=self.bits_per_symbol,
                ls_input_scale=ls_input_scale,
            )
            return self._hard_demapper(z_hat)
        guarded_symbols = self.equalize_guarded(x_frame, ls_input_scale)
        constellation = self._constellations[self.bits_per_symbol]
        guarded_dist2 = np.sum(
            (guarded_symbols.T[:, None, :] - constellation[None, :, :]) ** 2,
            axis=2,
        )
        selected_labels = np.argmin(guarded_dist2, axis=1)
        selected_bits = self._bit_maps[self.bits_per_symbol][selected_labels]
        return (2.0 * selected_bits.T - 1.0).reshape(-1)

    def _forward_outputs(
        self, theta_mu_flat: np.ndarray, x_frame: np.ndarray,
        ls_input_scale: float = 1.0,
    ) -> np.ndarray:
        z_hat = self._forward_equalizer(
            theta_mu_flat, x_frame, bits_per_symbol=self.bits_per_symbol,
            ls_input_scale=ls_input_scale,
        )

        return self._analytic_demapper(z_hat)

    # ------------------------------------------------------------------ #
    #  Forward with cache (for Jacobian)
    # ------------------------------------------------------------------ #

    def _forward_with_cache(self, theta_mu_flat: np.ndarray, x_frame: np.ndarray) -> Dict[str, np.ndarray]:
        """Forward pass with activation cache for backpropagation."""
        params = self.unpack_flat_to_named(theta_mu_flat)
        x0 = x_frame.astype(np.float32)

        diag_scale = params["diag_scale.mu"]
        x_scaled = x0 * diag_scale

        # N conv layers with activation cache
        h_pre_list = []  # pre-ReLU activations
        h_list = []      # post-ReLU activations
        h_input = x_scaled
        for i in range(self._n_conv_layers):
            layer = f"conv{i + 1}"
            h_pre = conv1d_same_padding(h_input, params[f"{layer}.weight.mu"], params[f"{layer}.bias.mu"])
            h = relu(h_pre)
            h_pre_list.append(h_pre)
            h_list.append(h)
            h_input = h

        z_base = conv1d_same_padding(
            h_list[-1], params["classifier.weight.mu"], params["classifier.bias.mu"]
        )
        z_hat = self._apply_modulation_adapter(
            z_base, x_frame, bits_per_symbol=self.bits_per_symbol
        )

        cache = {
            "x0": x0,
            "diag_scale": diag_scale,
            "x_scaled": x_scaled,
            "z_hat": z_hat,
            "z_base": z_base,
            "params": params,
            "h_pre_list": h_pre_list,
            "h_list": h_list,
        }
        return cache

    # ------------------------------------------------------------------ #
    #  Jacobian
    # ------------------------------------------------------------------ #

    def jacobian(self, x_frame: np.ndarray, jacobian_mode: str = "analytic") -> np.ndarray:
        """
        Compute Jacobian H = d(bit_logits)/d(theta).

        Returns:
            H [D, P]  where D = bits_per_symbol * 52
        """
        if self.mu is None:
            raise ValueError("State not initialized. Call initialize_state() first.")
        if jacobian_mode == "analytic":
            return self._jacobian_analytic(self.mu, x_frame)
        elif jacobian_mode == "finite_diff":
            return self._jacobian_finite_diff(self.mu, x_frame)
        else:
            raise ValueError(f"Unknown jacobian_mode: {jacobian_mode}")

    def _jacobian_analytic(self, theta_mu_flat: np.ndarray, x_frame: np.ndarray,
                           validate: bool = False,
                           return_fwd_output: bool = False,
                           output_domain: str = "demapper"):
        """
        Two-stage analytic Jacobian:
          H_full [D, P] = J_demapper [D, 104] @ H_equalizer [104, P]

        If return_fwd_output=True, returns (H, y_hat_52) so the caller can
        avoid a redundant second forward pass.
        """
        D_eq = 2 * 52  # equalizer output dimension = 104
        P = self.total_params
        D = self.bits_per_symbol * 52

        cache = self._forward_with_cache(theta_mu_flat, x_frame)
        x0 = cache["x0"]
        diag_scale = cache["diag_scale"]
        x_scaled = cache["x_scaled"]
        h_pre_list = cache["h_pre_list"]
        h_list = cache["h_list"]
        z_hat = cache["z_hat"]
        params = cache["params"]

        classifier_weight = params["classifier.weight.mu"]

        # --- H_equalizer [104, P] via backprop through CNN ---
        dout_classifier = np.zeros((D_eq, 2, 52), dtype=np.float32)
        for d in range(D_eq):
            i = d // 52
            j = d % 52
            dout_classifier[d, i, j] = 1.0

        # Backward through classifier
        dh, d_classifier_weight, d_classifier_bias = conv1d_same_backward(
            dout_classifier, h_list[-1], classifier_weight, bias_present=True)

        # Backward through conv layers (reverse order)
        d_conv_weights = {}
        d_conv_biases = {}
        for i in range(self._n_conv_layers - 1, -1, -1):
            layer = f"conv{i + 1}"
            dh = relu_backward(dh, h_pre_list[i])
            input_to_layer = x_scaled if i == 0 else h_list[i - 1]
            dh, d_w, d_b = conv1d_same_backward(
                dh, input_to_layer, params[f"{layer}.weight.mu"], bias_present=True)
            d_conv_weights[layer] = d_w
            d_conv_biases[layer] = d_b

        _, d_diag_scale = elementwise_mul_backward(dh, x0, diag_scale)

        H_eq = np.zeros((D_eq, P), dtype=np.float64)

        start, end = self.name_to_slice["diag_scale.mu"]
        H_eq[:, start:end] = d_diag_scale.reshape(D_eq, -1).astype(np.float64)
        for i in range(self._n_conv_layers):
            layer = f"conv{i + 1}"
            start, end = self.name_to_slice[f"{layer}.weight.mu"]
            H_eq[:, start:end] = d_conv_weights[layer].reshape(D_eq, -1).astype(np.float64)
            start, end = self.name_to_slice[f"{layer}.bias.mu"]
            H_eq[:, start:end] = d_conv_biases[layer].reshape(D_eq, -1).astype(np.float64)
        start, end = self.name_to_slice["classifier.weight.mu"]
        H_eq[:, start:end] = d_classifier_weight.reshape(D_eq, -1).astype(np.float64)
        start, end = self.name_to_slice["classifier.bias.mu"]
        H_eq[:, start:end] = d_classifier_bias.reshape(D_eq, -1).astype(np.float64)

        # The adapter is fixed during online BONG updates, so only its linear
        # map of the CNN correction contributes to d(z_hat)/d(theta).
        gains = self._adapter_gains_per_subcarrier(
            x_frame, self.bits_per_symbol
        )
        adapter_matrix = np.empty((x_frame.shape[1], 2, 2), dtype=np.float64)
        adapter_matrix[:, 0, 0] = gains[:, 0]
        adapter_matrix[:, 0, 1] = -gains[:, 1]
        adapter_matrix[:, 1, 0] = gains[:, 1]
        adapter_matrix[:, 1, 1] = gains[:, 0]
        H_eq = np.einsum(
            "kij,jkp->ikp", adapter_matrix, H_eq.reshape(2, 52, P)
        ).reshape(D_eq, P)

        if output_domain == "equalizer":
            if validate:
                raise ValueError(
                    "finite-difference validation is only available for demapper output"
                )
            if return_fwd_output:
                return H_eq, z_hat.astype(np.float64).reshape(-1)
            return H_eq
        if output_domain != "demapper":
            raise ValueError(f"Unsupported Jacobian output domain: {output_domain}")

        # --- J_demapper [D, 104] ---
        J_dem = self._demapper_jacobian(z_hat.astype(np.float64))

        # --- H_full = J_dem @ H_eq ---
        H = J_dem @ H_eq

        if validate:
            H_fd = self._jacobian_finite_diff(theta_mu_flat, x_frame, eps=1e-6)
            rel_err = np.abs(H - H_fd) / (np.abs(H_fd) + 1e-8)
            if np.max(rel_err) > 1e-3:
                import warnings
                warnings.warn(f"Jacobian validation: max relative error = {np.max(rel_err):.2e}")

        if return_fwd_output:
            y_hat = self._analytic_demapper(z_hat.astype(np.float64))
            return H, y_hat
        return H

    def _jacobian_finite_diff(self, theta_mu_flat: np.ndarray, x_frame: np.ndarray,
                              eps: float = 1e-5) -> np.ndarray:
        """Finite-difference Jacobian (for validation)."""
        D = self.bits_per_symbol * 52
        P = len(theta_mu_flat)
        H = np.zeros((D, P), dtype=np.float64)
        y0 = self._forward_outputs(theta_mu_flat, x_frame)
        for i in range(P):
            theta_pert = theta_mu_flat.copy()
            theta_pert[i] += eps
            y_pert = self._forward_outputs(theta_pert, x_frame)
            H[:, i] = (y_pert - y0) / eps
        return H

    # ------------------------------------------------------------------ #
    #  BONG update (precision-DLR)
    # ------------------------------------------------------------------ #

    def update_parameters(
        self,
        H: np.ndarray,
        innovation: np.ndarray,
        alpha: float = 0.99,
        R: Union[float, np.ndarray] = 64.0,
        stabilization_jitter: float = 1e-6,
        compute_condition_number: bool = False,
    ) -> Dict[str, float]:
        if self.mu is None or self.psi_d is None:
            raise ValueError("State not initialized.")
        if self.mu0 is None or self.psi_d0 is None:
            raise ValueError("Initial state not stored.")

        mu_new, psi_d_new, psi_W_new, metrics = self._bong_update_step(
            mu=self.mu, psi_d=self.psi_d, psi_W=self.psi_W,
            mu0=self.mu0, psi_d0=self.psi_d0, psi_W0=self.psi_W0,
            H=H, innovation=innovation,
            alpha=alpha, R=R,
            stabilization_jitter=stabilization_jitter,
            compute_condition_number=compute_condition_number,
        )
        self.mu = mu_new
        self.psi_d = psi_d_new
        self.psi_W = psi_W_new
        return metrics

    @staticmethod
    def _project_dlr_precision(psi_d: np.ndarray, W_tilde: np.ndarray,
                                target_rank: int, epsilon: float = 1e-6
                                ) -> Tuple[np.ndarray, np.ndarray]:
        """Project diag(psi_d) + W_tilde @ W_tilde^T to DLR precision of given rank.

        All terms are ADDITIVE — no signed eigendecomposition needed.

        Returns:
            (psi_d_new [P], W_new [P, target_rank])
        """
        P = len(psi_d)
        n_cols = W_tilde.shape[1] if W_tilde.ndim == 2 else 0

        if target_rank == 0:
            psi_d_new = psi_d + (np.sum(W_tilde ** 2, axis=1) if n_cols > 0 else 0.0)
            return np.maximum(psi_d_new, epsilon), np.zeros((P, 0), dtype=np.float64)

        if n_cols == 0:
            return np.maximum(psi_d, epsilon), np.zeros((P, target_rank), dtype=np.float64)

        if n_cols <= target_rank:
            W_new = W_tilde
            if W_new.shape[1] < target_rank:
                W_new = np.hstack([W_new, np.zeros((P, target_rank - W_new.shape[1]),
                                                     dtype=np.float64)])
            return np.maximum(psi_d, epsilon), W_new

        # Gram eigendecomposition — all positive, standard eigen
        G = W_tilde.T @ W_tilde  # [n_cols, n_cols]
        eigvals, eigvecs = np.linalg.eigh(G)

        # Keep top target_rank eigenvalues
        top_idx = np.argsort(eigvals)[-target_rank:]
        W_new = W_tilde @ eigvecs[:, top_idx]  # [P, target_rank]

        # Absorb truncated contributions into diagonal
        total_frob = np.sum(W_tilde ** 2, axis=1)
        kept_frob = np.sum(W_new ** 2, axis=1)
        psi_d_new = psi_d + total_frob - kept_frob
        return np.maximum(psi_d_new, epsilon), W_new

    def _bong_update_step(
        self,
        mu: np.ndarray, psi_d: np.ndarray, psi_W: np.ndarray,
        mu0: np.ndarray, psi_d0: np.ndarray, psi_W0: np.ndarray,
        H: np.ndarray, innovation: np.ndarray,
        alpha: float = 0.99,
        R: Union[float, np.ndarray] = 64.0,
        stabilization_jitter: float = 1e-6,
        compute_condition_number: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
        """Precision-DLR BONG update step (LO-FI, paper Eq. 287-292).

        Σ⁻¹ = diag(psi_d) + psi_W @ psi_W^T throughout.
        Update is purely additive: Σ⁻¹_new = Σ⁻¹_pred + H^T R⁻¹ H.
        Mean update via Woodbury push-through. No P×P matrices created.
        """
        mu = np.asarray(mu, dtype=np.float64)
        psi_d = np.asarray(psi_d, dtype=np.float64)
        psi_W = np.asarray(psi_W, dtype=np.float64)
        H = np.asarray(H, dtype=np.float64)
        innovation = np.asarray(innovation, dtype=np.float64)

        P = len(mu)
        D = len(innovation)
        r = psi_W.shape[1] if psi_W.ndim == 2 else 0

        if H.shape != (D, P):
            raise ValueError(f"H shape {H.shape} != ({D}, {P})")
        if innovation.shape != (D,):
            raise ValueError(f"innovation shape {innovation.shape} != ({D},)")
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"alpha must be in [0,1], got {alpha}")

        # === 1. Prediction step (precision-space blending) ===
        mu_pred = alpha * mu + (1.0 - alpha) * mu0
        alpha_sq = alpha * alpha
        one_minus_alpha_sq = 1.0 - alpha_sq

        psi_d_pred = alpha_sq * psi_d + one_minus_alpha_sq * psi_d0

        # Low-rank prediction: blend W and W0
        r0 = psi_W0.shape[1] if psi_W0.ndim == 2 else 0
        if r > 0 or r0 > 0:
            parts = []
            if r > 0:
                parts.append(alpha * psi_W)
            if r0 > 0:
                parts.append(np.sqrt(one_minus_alpha_sq) * psi_W0)
            W_combined = np.hstack(parts) if parts else np.zeros((P, 0), dtype=np.float64)

            target_r = self.dlr_rank
            if W_combined.shape[1] > target_r and target_r > 0:
                G = W_combined.T @ W_combined
                eigvals, eigvecs = np.linalg.eigh(G)
                top_idx = np.argsort(eigvals)[-target_r:]
                W_pred = W_combined @ eigvecs[:, top_idx]
                # Absorb truncated into diagonal
                psi_d_pred = psi_d_pred + np.sum(W_combined ** 2, axis=1) - np.sum(W_pred ** 2, axis=1)
            else:
                W_pred = W_combined
        else:
            W_pred = np.zeros((P, 0), dtype=np.float64)

        # === 2. Observation noise R → A = diag(1/√R) ===
        if np.isscalar(R):
            R_diag = np.full(D, float(R), dtype=np.float64)
        else:
            R = np.asarray(R, dtype=np.float64)
            if R.ndim == 1:
                R_diag = R
            elif R.ndim == 2:
                R_diag = np.diag(R)
            else:
                raise ValueError(f"R must be scalar, 1D, or 2D, got {R.ndim}D")

        A_diag = 1.0 / np.sqrt(np.maximum(R_diag, stabilization_jitter))  # [D]

        # === 3. Precision update (purely additive) ===
        # H^T @ diag(A_diag) = H^T scaled column-wise  [P, D]
        HA = H.T * A_diag[None, :]  # [P, D]

        # W_tilde = [W_pred, HA]  — new precision columns
        W_tilde = np.hstack([W_pred, HA])  # [P, r_pred + D]

        # === 4. SVD projection to rank R ===
        psi_d_new, W_new = self._project_dlr_precision(
            psi_d_pred, W_tilde, target_rank=self.dlr_rank,
            epsilon=stabilization_jitter)

        # === 5. Mean update via Woodbury push-through ===
        # μ_new = μ_pred + Σ_new @ H^T @ R⁻¹ @ innovation
        # where Σ_new = (diag(psi_d_new) + W_new @ W_new^T)⁻¹
        v = H.T @ (innovation / R_diag)  # [P]
        r_new = W_new.shape[1] if W_new.ndim == 2 and W_new.shape[1] > 0 else 0

        u = v / psi_d_new  # [P]  — diagonal part of Woodbury
        if r_new > 0:
            B = W_new / psi_d_new[:, None]  # [P, r_new]
            M = np.eye(r_new) + W_new.T @ B  # [r_new, r_new]
            try:
                c = np.linalg.solve(M, B.T @ v)  # [r_new]
            except np.linalg.LinAlgError:
                c = np.linalg.pinv(M) @ (B.T @ v)
            mu_new = mu_pred + u - B @ c
        else:
            mu_new = mu_pred + u

        # === 6. Diagnostics ===
        precision_trace = float(np.sum(psi_d_new) + np.sum(W_new ** 2))

        # Covariance diagonal via Woodbury (for backward-compatible metrics)
        inv_psi = 1.0 / psi_d_new
        sigma_diag = inv_psi.copy()
        if r_new > 0:
            B_diag = W_new / psi_d_new[:, None]
            M_diag = np.eye(r_new) + W_new.T @ B_diag
            try:
                M_diag_inv = np.linalg.inv(M_diag)
            except np.linalg.LinAlgError:
                M_diag_inv = np.linalg.pinv(M_diag)
            BMinv = B_diag @ M_diag_inv
            sigma_diag = sigma_diag - np.sum(BMinv * B_diag, axis=1)

        # Effective gain norm: ||Σ_new @ H^T R⁻¹ innovation|| = ||u - B@c||
        gain_vec = u - (B @ c if r_new > 0 else 0.0)

        update_metrics = {
            "innovation_norm": float(np.linalg.norm(innovation)),
            "K_norm": float(np.linalg.norm(gain_vec)),
            "sigma_trace": float(np.sum(sigma_diag)),
            "sigma_diag_min": float(np.min(sigma_diag)),
            "sigma_diag_max": float(np.max(sigma_diag)),
            "sigma_symmetry_error": 0.0,
            "S_condition": float("nan"),
            "precision_trace": precision_trace,
        }
        return mu_new, psi_d_new, W_new, update_metrics

    # ------------------------------------------------------------------ #
    #  Targets / pack / unpack  (unchanged API)
    # ------------------------------------------------------------------ #

    def bits_to_targets(self, bits_frame: np.ndarray, target_eps: float = 1e-3) -> np.ndarray:
        bits = np.asarray(bits_frame, dtype=np.float64)
        if bits.ndim == 2:
            bits = bits.flatten()
        bits = np.clip(bits, 0.0, 1.0)
        p = bits + target_eps
        q = 1.0 - bits + target_eps
        return np.log(p / q).astype(np.float64)

    def unpack_flat_to_named(self, theta_flat: np.ndarray) -> Dict[str, np.ndarray]:
        if len(theta_flat) != self.total_params:
            raise ValueError(f"theta_flat length {len(theta_flat)} != total_params {self.total_params}")
        named_params = {}
        for name, shape in zip(self.param_names, self.param_shapes):
            start, end = self.name_to_slice[name]
            named_params[name] = theta_flat[start:end].reshape(shape)
        return named_params


    # ------------------------------------------------------------------ #
    #  Frame helpers
    # ------------------------------------------------------------------ #

    def _extract_frame_to_52(self, frame: Union[np.ndarray, List[Tuple[float, float]]]) -> np.ndarray:
        if isinstance(frame, list):
            if len(frame) != 64:
                raise ValueError(f"Frame must have 64 elements, got {len(frame)}")
            complex_frame = np.array([complex(re, im) for re, im in frame], dtype=np.complex64)
        elif isinstance(frame, np.ndarray):
            if frame.shape != (64,):
                raise ValueError(f"Frame must have shape (64,), got {frame.shape}")
            if np.iscomplexobj(frame):
                complex_frame = frame.astype(np.complex64)
            else:
                raise ValueError("If frame is numpy array, it must be complex")
        else:
            raise TypeError(f"Frame must be list of tuples or complex array, got {type(frame)}")
        rx_seq = complex_frame[seq_mask]
        x_frame = np.stack([rx_seq.real, rx_seq.imag], axis=0)
        return x_frame

    def _extract_data_bits_from_output(self, output_52: np.ndarray) -> np.ndarray:
        if output_52.ndim == 1:
            if len(output_52) != self.bits_per_symbol * 52:
                raise ValueError(f"Output length {len(output_52)} != bits_per_symbol * 52 = {self.bits_per_symbol * 52}")
            output_reshaped = output_52.reshape(self.bits_per_symbol, 52)
        else:
            output_reshaped = output_52
        data_output = output_reshaped[:, data_idx_52]
        return data_output.flatten()

    def get_last_update_metrics(self) -> Optional[Dict[str, float]]:
        return self._last_update_metrics

    # ------------------------------------------------------------------ #
    #  Inference
    # ------------------------------------------------------------------ #

    def inference(
        self,
        frame: Union[np.ndarray, List[Tuple[float, float]]],
        ls_input_scale: float = 1.0,
    ) -> np.ndarray:
        """
        Inference on a full frame, returning data-only bit logits.

        Returns:
            [bits_per_symbol * 48]
        """
        if self.mu is None:
            raise ValueError("State not initialized. Call initialize_state() first.")
        x_frame = self._extract_frame_to_52(frame)
        output_52 = self.forward_guarded(x_frame, ls_input_scale=ls_input_scale)

        return self._extract_data_bits_from_output(output_52)


    # ------------------------------------------------------------------ #
    #  update_weights  (BONG wrapper)
    # ------------------------------------------------------------------ #

    def update_weights(
        self,
        frame: Union[np.ndarray, List[Tuple[float, float]]],
        true_labels: Optional[np.ndarray] = None,
        alpha: float = 0.99,
        R: Union[float, np.ndarray] = 64.0,
        stabilization_jitter: float = 1e-6,
        target_eps: float = 1e-3,
        pilot_only: bool = False,
        ltf_all_carriers: bool = False,
        ltf_iq_targets: Optional[np.ndarray] = None,
    ) -> None:
        if self.mu is None:
            raise ValueError("State not initialized. Call initialize_state() first.")

        x_frame = self._extract_frame_to_52(frame)

        saved_bps = self.bits_per_symbol

        if pilot_only and ltf_all_carriers:
            raise ValueError(
                "pilot_only and ltf_all_carriers are mutually exclusive"
            )

        equalizer_supervision = pilot_only or ltf_all_carriers
        if equalizer_supervision:
            if ltf_iq_targets is not None:
                iq_target_complex = np.asarray(ltf_iq_targets)
                if iq_target_complex.shape == (2, 52):
                    iq_target = iq_target_complex.astype(np.float64)
                elif iq_target_complex.size == 52:
                    iq_target_complex = np.asarray(
                        iq_target_complex, dtype=np.complex128
                    ).reshape(52)
                    iq_target = np.stack((
                        iq_target_complex.real, iq_target_complex.imag
                    ))
                else:
                    raise ValueError(
                        "LTF I/Q targets must contain 52 complex targets "
                        "or have shape (2, 52)"
                    )
                selected_iq = (
                    iq_target[:, pilot_idx_52] if pilot_only else iq_target
                )
                y_target = np.concatenate((selected_iq[0], selected_iq[1]))
                ltf_labels_52 = None
            elif true_labels is None:
                ltf_labels_52 = get_long_frame_labels_52(bits_per_symbol=1)
            else:
                ltf_labels_52 = np.asarray(true_labels, dtype=np.float64)
                if len(ltf_labels_52) not in (52, 104):
                    raise ValueError(
                        "LTF labels must contain either 52 known BPSK labels "
                        "or 52 pairs of QPSK-expanded labels"
                    )
            if ltf_iq_targets is not None:
                pass
            elif len(ltf_labels_52) == 104:
                expanded = ltf_labels_52.reshape(52, 2)
                selected = expanded[pilot_idx_52] if pilot_only else expanded
                selected = np.rint(np.clip(selected, 0.0, 1.0)).astype(
                    np.int64
                )
                symbol_labels = selected[:, 0] * 2 + selected[:, 1]
                iq_target = self._constellations[2][symbol_labels]
                y_target = np.concatenate((iq_target[:, 0], iq_target[:, 1]))
            else:
                selected = (
                    ltf_labels_52[pilot_idx_52]
                    if pilot_only else ltf_labels_52
                )
                signs = 2.0 * np.clip(selected, 0.0, 1.0) - 1.0
                y_target = np.concatenate((signs, np.zeros_like(signs)))
            jacobian_started = time.perf_counter()
            H_all, y_hat_all = self._jacobian_analytic(
                self.mu,
                x_frame,
                return_fwd_output=True,
                output_domain="equalizer",
            )
            jacobian_ms = (time.perf_counter() - jacobian_started) * 1000.0
            if pilot_only:
                selected_rows = np.concatenate((
                    pilot_idx_52, 52 + pilot_idx_52
                ))
                H = H_all[selected_rows, :]
                y_hat = y_hat_all[selected_rows]
            else:
                H = H_all
                y_hat = y_hat_all
        elif true_labels is None:
            self.bits_per_symbol = 1
            bits_flat = get_long_frame_labels_52(bits_per_symbol=1)
        else:
            bits_flat = np.asarray(true_labels, dtype=np.float64)
            if len(bits_flat) != self.bits_per_symbol * 52:
                raise ValueError(
                    f"true_labels length {len(bits_flat)} != bits_per_symbol * 52 = {self.bits_per_symbol * 52}"
                )

        if not equalizer_supervision:
            y_target = self.bits_to_targets(bits_flat, target_eps=target_eps)

            # Compute Jacobian and forward output in one pass.
            jacobian_started = time.perf_counter()
            H, y_hat = self._jacobian_analytic(
                self.mu, x_frame, return_fwd_output=True
            )
            jacobian_ms = (time.perf_counter() - jacobian_started) * 1000.0

        if len(y_hat) != len(y_target):
            min_len = min(len(y_hat), len(y_target))
            y_hat = y_hat[:min_len]
            y_target = y_target[:min_len]
            H = H[:min_len, :]

        # Preserve historical DATA-bin behavior for callers that have not
        # opted into direct equalizer-domain LTF supervision.
        if true_labels is None and not equalizer_supervision:
            y_target = y_target[data_idx_52]
            y_hat = y_hat[data_idx_52]
            H = H[data_idx_52, :]

        innovation = y_target - y_hat
        posterior_started = time.perf_counter()
        update_metrics = self.update_parameters(
            H=H, innovation=innovation,
            alpha=alpha, R=R,
            stabilization_jitter=stabilization_jitter
        )
        update_metrics["jacobian_ms"] = jacobian_ms
        update_metrics["posterior_update_ms"] = (
            time.perf_counter() - posterior_started
        ) * 1000.0
        update_metrics["observation_mse"] = float(np.mean(innovation ** 2))
        self._last_update_metrics = update_metrics

        if true_labels is None and not equalizer_supervision:
            self.bits_per_symbol = saved_bps
