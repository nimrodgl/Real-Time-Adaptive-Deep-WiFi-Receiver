"""Tiny per-OFDM-symbol BONG pilot regression equalizer."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ai.common.data_io import (
    PN_SEQUENCE, pilot_base_signs, pilot_idx_64, seq_mask,
)


_PILOT_K = np.asarray([-21.0, -7.0, 7.0, 21.0]) / 21.0
_ACTIVE_K = (np.arange(64, dtype=np.float64) - 32.0)[seq_mask] / 21.0
_ACTIVE_BINS = np.flatnonzero(seq_mask)
_ACTIVE_DATA_MASK = ~np.isin(_ACTIVE_BINS, pilot_idx_64)
_PILOT_DESIGN = np.column_stack((np.ones(4), _PILOT_K))
_PILOT_REGRESSION_PINV = np.linalg.pinv(_PILOT_DESIGN)
_PILOT_QUADRATIC_DESIGN = np.column_stack((
    np.ones(4), _PILOT_K, _PILOT_K * _PILOT_K,
))
_PILOT_QUADRATIC_PINV = np.linalg.pinv(_PILOT_QUADRATIC_DESIGN)
_BPSK_PHASE_STRENGTH = 0.50
_QAM16_PHASE_CONFIDENCE_LOW = 0.65
_QAM16_PHASE_CONFIDENCE_HIGH = 0.85
_QAM16_PHASE_MAX_STRENGTH = 0.25
_QAM16_BONG_POSTERIOR_MAX_STRENGTH = 0.50
_QAM16_BONG_PHASE_STRENGTH_DEFAULT = 0.50
_QAM16_ADAPTIVE_CONFIDENCE_LOW = 0.60
_QAM16_ADAPTIVE_CONFIDENCE_HIGH = 0.72
_QAM16_AMPLITUDE_MAX_STRENGTH = 0.15
_QUADRATIC_COMPLEX_LIMITS = np.asarray(
    (0.12, 0.08, 0.06, 0.10, 0.08, 0.06), dtype=np.float64,
)
_LINEAR_PHASE_REAL_LIMITS = np.asarray(
    (0.12, 0.08, 0.10, 0.08), dtype=np.float64,
)
_QAM16_LEVELS = np.asarray(
    (-3.0, -1.0, 1.0, 3.0), dtype=np.float64,
) / np.sqrt(10.0)
_QAM16_CONSTELLATION = np.asarray([
    complex(real, imag) for imag in _QAM16_LEVELS for real in _QAM16_LEVELS
], dtype=np.complex128)


@dataclass(frozen=True)
class PilotBongResult:
    equalized_52: np.ndarray
    target_cpe_sco: np.ndarray
    predicted_cpe_sco: np.ndarray
    pilot_fit_rmse_rad: float
    pilot_confidence: float
    residual_gate: float
    temporal_alpha: float
    despread_pilots: np.ndarray
    expanded_phase_52: np.ndarray
    expanded_log_gain_52: np.ndarray
    phase_strength: float
    amplitude_strength: float
    update_ms: float
    training_ms: float
    inference_ms: float
    optimizer: str
    residual_training_target: np.ndarray
    residual_prediction_before: np.ndarray
    residual_prediction_after: np.ndarray
    residual_loss_before: float
    residual_loss_after: float
    optimizer_step_accepted: bool
    posterior_reliability: float = 0.0
    nonlinear_decisions_used: int = 0
    nonlinear_reliability: float = 0.0
    nonlinear_loss_before: float = 0.0
    nonlinear_loss_after: float = 0.0


class PilotRegressionBONG:
    """2x4 -> Conv1D(16,k=2,pad=1) -> LeakyReLU -> Linear(80,2).

    The Bayesian state uses a diagonal precision posterior. Each DATA symbol
    supplies its own supervised CPE/SCO target from the four known pilots. The
    pretrained convolution is frozen; BONG or SGD updates only the final linear
    layer before the correction is applied to that symbol.
    """

    DEFAULT_CHECKPOINT = (
        Path(__file__).resolve().parents[1] / "models" /
        "pilot_regression_bong" / "baseline.npz"
    )

    def __init__(self, alpha: float = 0.10, observation_variance: float = 0.02,
                 prior_precision: float = 100.0, seed: int = 80211,
                 checkpoint_path: Path | None = None,
                 confidence_rmse_low_rad: float = 0.06,
                 confidence_rmse_high_rad: float = 0.30,
                 temporal_alpha_clean: float = 0.85,
                 temporal_alpha_noisy: float = 0.35,
                 optimizer: str = "bong",
                 learning_rate: float = 0.01,
                 packet_retention: float = 0.10,
                 bpsk_alpha: float | None = None,
                 qpsk_alpha: float | None = None,
                 qam16_alpha: float | None = None,
                 bpsk_residual_strength: float = 1.0,
                 qpsk_residual_strength: float = 1.0,
                 qpsk_causal_innovation: bool = False,
                 qpsk_phase_mode: str = "legacy",
                 bpsk_phase_mode: str = "direct",
                 qam16_bong_phase_strength: float = (
                     _QAM16_BONG_PHASE_STRENGTH_DEFAULT
                 ),
                 qam16_bong_phase_adaptive_max_strength: float | None = None,
                 qam16_bong_pilot_mode: str = "learned_phase",
                 residual_basis: str = "linear_phase",
                 optimizer_neutral_inference: bool = False):
        rng = np.random.default_rng(seed)
        self.conv_w = rng.normal(0.0, 0.12, (16, 2, 2))
        self.conv_b = np.zeros(16)
        self.residual_basis = str(residual_basis).strip().lower()
        if self.residual_basis not in {
            "linear_phase", "linear_phase_real",
            "linear_phase_real_nonlinear", "quadratic_complex",
        }:
            raise ValueError(
                "residual_basis must be 'linear_phase', 'linear_phase_real', "
                "'linear_phase_real_nonlinear', or 'quadratic_complex'"
            )
        self.output_dim = {
            "linear_phase": 2,
            "linear_phase_real": 4,
            "linear_phase_real_nonlinear": 4,
            "quadratic_complex": 6,
        }[self.residual_basis]
        self.fc_w = np.zeros((self.output_dim, 80))
        self.fc_b = np.zeros(self.output_dim)
        self.baseline_loaded = False
        path = self.DEFAULT_CHECKPOINT if checkpoint_path is None else Path(checkpoint_path)
        if path.is_file():
            with np.load(path) as checkpoint:
                self.conv_w = np.asarray(checkpoint["conv_w"], dtype=np.float64)
                self.conv_b = np.asarray(checkpoint["conv_b"], dtype=np.float64)
                checkpoint_fc_w = np.asarray(
                    checkpoint["fc_w"], dtype=np.float64,
                )
                checkpoint_fc_b = np.asarray(
                    checkpoint["fc_b"], dtype=np.float64,
                )
                if checkpoint_fc_w.shape != (2, 80) or checkpoint_fc_b.shape != (2,):
                    raise ValueError(f"Invalid pilot CNN checkpoint shapes in {path}")
                self.fc_w[:2] = checkpoint_fc_w
                self.fc_b[:2] = checkpoint_fc_b
            if self.conv_w.shape != (16, 2, 2) or self.conv_b.shape != (16,):
                raise ValueError(f"Invalid pilot CNN checkpoint shapes in {path}")
            self.baseline_loaded = True
        self.alpha = float(alpha)
        self.alpha_by_bits_per_symbol = {
            1: self.alpha if bpsk_alpha is None else float(bpsk_alpha),
            2: self.alpha if qpsk_alpha is None else float(qpsk_alpha),
            4: self.alpha if qam16_alpha is None else float(qam16_alpha),
        }
        if any(
            not np.isfinite(value) or value <= 0.0
            for value in self.alpha_by_bits_per_symbol.values()
        ):
            raise ValueError("modulation-specific alpha values must be positive")
        self.optimizer = str(optimizer).lower()
        if self.optimizer not in {"bong", "bong_full", "sgd"}:
            raise ValueError("optimizer must be 'bong', 'bong_full', or 'sgd'")
        # Ablation-only switch: give SGD and BONG the same 16-QAM phase
        # application policy. The deployed default remains unchanged.
        self.optimizer_neutral_inference = bool(optimizer_neutral_inference)
        self.learning_rate = float(learning_rate)
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be finite and positive")
        self.observation_variance = float(observation_variance)
        self._prior_precision = float(prior_precision)
        self.packet_retention = float(packet_retention)
        if not 0.0 < self.packet_retention <= 1.0:
            raise ValueError("packet_retention must be in (0, 1]")
        self.bpsk_residual_strength = float(bpsk_residual_strength)
        self.qpsk_residual_strength = float(qpsk_residual_strength)
        self.qpsk_causal_innovation = bool(qpsk_causal_innovation)
        self.qpsk_phase_mode = str(qpsk_phase_mode).strip().lower()
        if self.qpsk_phase_mode not in {"legacy", "direct_cpe"}:
            raise ValueError("qpsk_phase_mode must be 'legacy' or 'direct_cpe'")
        self.bpsk_phase_mode = str(bpsk_phase_mode).strip().lower()
        if self.bpsk_phase_mode not in {"direct", "learned_half"}:
            raise ValueError("bpsk_phase_mode must be 'direct' or 'learned_half'")
        if not 0.0 <= self.bpsk_residual_strength <= 2.0:
            raise ValueError("bpsk_residual_strength must be in [0, 2]")
        if not 0.0 <= self.qpsk_residual_strength <= 2.0:
            raise ValueError("qpsk_residual_strength must be in [0, 2]")
        self.qam16_bong_phase_strength = float(qam16_bong_phase_strength)
        if not 0.0 <= self.qam16_bong_phase_strength <= 1.0:
            raise ValueError("qam16_bong_phase_strength must be in [0, 1]")
        self.qam16_bong_phase_adaptive_max_strength = float(
            self.qam16_bong_phase_strength
            if qam16_bong_phase_adaptive_max_strength is None
            else qam16_bong_phase_adaptive_max_strength
        )
        if not (self.qam16_bong_phase_strength
                <= self.qam16_bong_phase_adaptive_max_strength <= 1.0):
            raise ValueError(
                "qam16_bong_phase_adaptive_max_strength must be "
                "between qam16_bong_phase_strength and 1"
            )
        self.qam16_bong_pilot_mode = str(qam16_bong_pilot_mode).strip().lower()
        if self.qam16_bong_pilot_mode not in {
            "learned_phase", "direct_cpe_residual_slope",
        }:
            raise ValueError(
                "qam16_bong_pilot_mode must be learned_phase or "
                "direct_cpe_residual_slope"
            )
        self.confidence_rmse_low_rad = float(confidence_rmse_low_rad)
        self.confidence_rmse_high_rad = float(confidence_rmse_high_rad)
        if self.confidence_rmse_high_rad <= self.confidence_rmse_low_rad:
            raise ValueError("confidence RMSE high threshold must exceed low threshold")
        self.temporal_alpha_clean = float(temporal_alpha_clean)
        self.temporal_alpha_noisy = float(temporal_alpha_noisy)
        if not (0.0 < self.temporal_alpha_noisy <= self.temporal_alpha_clean <= 1.0):
            raise ValueError("temporal alphas must satisfy 0 < noisy <= clean <= 1")
        self._initial = self._pack().copy()
        self.precision = np.full(self._initial.size, self._prior_precision)
        # Full-covariance posterior for the shared 81-element last-layer
        # feature [hidden(80), bias]. Both output heads use the same feature
        # covariance while retaining independent weights.
        self.last_layer_covariance = np.eye(81, dtype=np.float64) / self._prior_precision
        # A separate compact residual head learns amplitude-dependent 16-QAM
        # distortion from reliable decisions. It never changes the pilot CNN.
        self.nonlinear_feature_dim = 10
        self.nonlinear_w = np.zeros((2, self.nonlinear_feature_dim))
        self.nonlinear_b = np.zeros(2)
        self.nonlinear_precision = np.full(
            2 * (self.nonlinear_feature_dim + 1), self._prior_precision,
        )
        self._previous_data_symbol: np.ndarray | None = None
        self._temporal_coefficients: np.ndarray | None = None
        self._causal_pilot_reference: np.ndarray | None = None
        self._packet_bits_per_symbol: int | None = None
        self.update_count = 0
        self.successful_update_count = 0
        self.last_update_ms = 0.0
        self.last_training_ms = 0.0
        self.last_inference_ms = 0.0

    @property
    def total_params(self) -> int:
        return int(self._initial.size)

    @property
    def online_trainable_params(self) -> int:
        return int(self.output_dim * 81)

    def reset(self) -> None:
        self._unpack(self._initial.copy())
        self.precision.fill(self._prior_precision)
        self.last_layer_covariance = (
            np.eye(81, dtype=np.float64) / self._prior_precision
        )
        self._temporal_coefficients = None
        self._causal_pilot_reference = None
        self.nonlinear_w.fill(0.0)
        self.nonlinear_b.fill(0.0)
        self.nonlinear_precision.fill(self._prior_precision)
        self._previous_data_symbol = None
        self.update_count = 0
        self.successful_update_count = 0
        self.last_update_ms = 0.0
        self.last_training_ms = 0.0
        self.last_inference_ms = 0.0

    def start_packet(self, data_bits_per_symbol: int | None = None) -> None:
        """Reset symbol-to-symbol phase memory at the packet boundary."""
        self._packet_bits_per_symbol = (
            None if data_bits_per_symbol is None else int(data_bits_per_symbol)
        )
        self._temporal_coefficients = None
        self._causal_pilot_reference = None
        self._previous_data_symbol = None
        if self.optimizer == "bong":
            # Diagonal equivalent of covariance inflation below. Forget old
            # packet evidence so a new block-fading realization can adapt.
            last_layer = self.precision[80:] * self.packet_retention
            minimum_precision = (
                self._prior_precision * self.packet_retention
            )
            self.precision[80:] = np.maximum(
                last_layer, minimum_precision,
            )
            self.nonlinear_precision = np.maximum(
                self.nonlinear_precision * self.packet_retention,
                minimum_precision,
            )
        elif self.optimizer == "bong_full":
            # The propagation channel can change sharply between packets.
            # Inflate posterior uncertainty so old packets cannot make the
            # Bayesian step progressively less adaptive than fixed-step SGD.
            inflated = self.last_layer_covariance / self.packet_retention
            eigenvalues, eigenvectors = np.linalg.eigh(inflated)
            maximum_variance = (
                1.0 / self._prior_precision / self.packet_retention
            )
            self.last_layer_covariance = (
                eigenvectors
                * np.clip(eigenvalues, 1e-12, maximum_variance)[None, :]
            ) @ eigenvectors.T

    def _pack(self) -> np.ndarray:
        return np.concatenate((self.conv_w.ravel(), self.conv_b,
                               self.fc_w.ravel(), self.fc_b))

    def _unpack(self, theta: np.ndarray) -> None:
        offset = 0
        size = 16 * 2 * 2
        self.conv_w = theta[offset:offset + size].reshape(16, 2, 2); offset += size
        self.conv_b = theta[offset:offset + 16]; offset += 16
        fc_weight_size = self.output_dim * 80
        self.fc_w = theta[offset:offset + fc_weight_size].reshape(
            self.output_dim, 80,
        )
        offset += fc_weight_size
        self.fc_b = theta[offset:offset + self.output_dim]

    def _pack_last_layer(self) -> np.ndarray:
        return np.concatenate((self.fc_w.ravel(), self.fc_b))

    def _unpack_last_layer(self, theta: np.ndarray) -> None:
        fc_weight_size = self.output_dim * 80
        self.fc_w = theta[:fc_weight_size].reshape(self.output_dim, 80)
        self.fc_b = theta[fc_weight_size:fc_weight_size + self.output_dim]

    def _forward(self, x: np.ndarray):
        # PyTorch Conv1d(k=2,padding=1) produces five positions for length four.
        padded = np.zeros((2, 6), dtype=np.float64)
        padded[:, 1:5] = x
        pre = (
            self.conv_w[:, :, 0] @ padded[:, :5]
            + self.conv_w[:, :, 1] @ padded[:, 1:6]
            + self.conv_b[:, None]
        )
        hidden = np.where(pre >= 0.0, pre, 0.1 * pre)
        flat = hidden.reshape(80)
        return self.fc_w @ flat + self.fc_b, (padded, pre, flat)


    def _last_layer_jacobian(self, cache) -> np.ndarray:
        """Return the final-layer Jacobian for every residual-basis head."""
        _windows, _pre, flat = cache
        weight_size = self.output_dim * 80
        jac = np.zeros((self.output_dim, self.online_trainable_params), dtype=np.float64)
        for output in range(self.output_dim):
            jac[output, output * 80:(output + 1) * 80] = flat
            jac[output, weight_size + output] = 1.0
        return jac


    @staticmethod
    def _target_from_pilots(phasors: np.ndarray) -> np.ndarray:
        """Fit CPE/SCO from pilots already despread to the common +1 label."""
        phases = PilotRegressionBONG._unwrap_four_phases(phasors)
        target = _PILOT_REGRESSION_PINV @ phases
        target[0] = np.angle(np.exp(1j * target[0]))
        return target

    @staticmethod
    def _unwrap_four_phases(phasors: np.ndarray) -> np.ndarray:
        """Specialized low-overhead phase unwrap for the four Wi-Fi pilots."""
        phases = np.angle(phasors)
        unwrapped = phases.copy()
        offset = 0.0
        two_pi = 2.0 * np.pi
        for index in range(1, 4):
            delta = phases[index] - phases[index - 1]
            if delta > np.pi:
                offset -= two_pi
            elif delta < -np.pi:
                offset += two_pi
            unwrapped[index] += offset
        return unwrapped

    def prepare_observation(self, symbol_64: np.ndarray, polarity_index: int,
                            bits_per_symbol: int):
        """Compute optimizer-independent pilot inputs once for BONG and SGD."""
        pilots = self.despread_bpsk_pilots(symbol_64, polarity_index)
        x = np.stack((pilots.real, pilots.imag))
        direct = self._direct_coefficients(pilots, bits_per_symbol)
        fit_rmse, confidence, residual_gate = self._pilot_confidence(
            pilots, direct, bits_per_symbol,
        )
        return pilots, x, direct, fit_rmse, confidence, residual_gate

    def _direct_coefficients(self, pilots: np.ndarray,
                             bits_per_symbol: int) -> np.ndarray:
        """Fit the correction basis directly from the four known pilots.

        The deployed path remains the two-parameter phase line. The coherent
        BPSK option adds a two-parameter real-gain line after phase removal.
        The quadratic experiment instead adds phase curvature and a quadratic
        log-magnitude surface.
        """
        linear = self._target_from_pilots(pilots)
        if self.residual_basis in {
            "linear_phase_real", "linear_phase_real_nonlinear",
        } and bits_per_symbol == 4:
            # The transmitted pilots are real BPSK.  Remove the fitted phase
            # first, then estimate gain only from the coherent real projection;
            # the quadrature component is pilot noise/model mismatch, not a
            # second amplitude observation.
            pilot_phase = linear[0] + linear[1] * _PILOT_K
            coherent_real = np.real(pilots * np.exp(-1j * pilot_phase))
            log_real_gain = np.log(np.maximum(coherent_real, 1e-6))
            gain_coefficients = _PILOT_REGRESSION_PINV @ log_real_gain
            return np.concatenate((linear, gain_coefficients))
        if self.residual_basis != "quadratic_complex" or bits_per_symbol != 4:
            if self.output_dim == 2:
                return linear
            return np.concatenate((
                linear, np.zeros(self.output_dim - 2, dtype=np.float64),
            ))

        phases = self._unwrap_four_phases(pilots)
        phase_coefficients = _PILOT_QUADRATIC_PINV @ phases
        phase_coefficients[0] = np.angle(np.exp(1j * phase_coefficients[0]))
        log_magnitudes = np.log(np.maximum(np.abs(pilots), 1e-6))
        amplitude_coefficients = _PILOT_QUADRATIC_PINV @ log_magnitudes
        return np.concatenate((phase_coefficients, amplitude_coefficients))

    @staticmethod
    def despread_bpsk_pilots(symbol_64: np.ndarray,
                             polarity_index: int) -> np.ndarray:
        """Map the four signed IEEE pilots to their common +1 reference.

        The pilot signs and 127-symbol polarity sequence are labels, not
        modulation data. Multiplying them out makes every pilot an observation
        of the same channel residual before its I/Q values enter the tiny CNN.
        """
        expected = pilot_base_signs * PN_SEQUENCE[polarity_index % 127]
        return np.asarray(symbol_64, dtype=np.complex128)[pilot_idx_64] * expected

    def _pilot_confidence(self, pilots: np.ndarray, direct: np.ndarray,
                          bits_per_symbol: int) -> tuple[float, float, float]:
        """Return fit RMSE, confidence, and residual activation gate.

        Four clean pilot phases closely follow their fitted CPE/SCO line, so
        the direct regression should pass through without a learned residual.
        As circular fit error grows, the offline denoising residual is enabled
        smoothly rather than switching discontinuously at one threshold.
        """
        if self.residual_basis == "quadratic_complex" and bits_per_symbol == 4:
            fitted = (
                direct[0] + direct[1] * _PILOT_K
                + direct[2] * _PILOT_K * _PILOT_K
            )
        else:
            fitted = direct[0] + direct[1] * _PILOT_K
        phase_error = np.angle(np.exp(1j * (np.angle(pilots) - fitted)))
        rmse = float(np.sqrt(np.mean(phase_error * phase_error)))
        span = self.confidence_rmse_high_rad - self.confidence_rmse_low_rad
        phase_normalized = float(np.clip(
            (rmse - self.confidence_rmse_low_rad) / span, 0.0, 1.0,
        ))
        normalized = phase_normalized
        if self.residual_basis in {
            "linear_phase_real", "linear_phase_real_nonlinear",
        } and bits_per_symbol == 4:
            fitted_log_gain = direct[2] + direct[3] * _PILOT_K
            fitted_phase = direct[0] + direct[1] * _PILOT_K
            phase_aligned = pilots * np.exp(-1j * fitted_phase)
            log_real_gain = np.log(np.maximum(phase_aligned.real, 1e-6))
            gain_error = log_real_gain - fitted_log_gain
            # Imaginary leakage after phase removal captures loss of coherence.
            leakage = phase_aligned.imag / np.maximum(
                np.abs(phase_aligned.real), 1e-6,
            )
            amplitude_rmse = float(np.sqrt(np.mean(
                gain_error * gain_error + leakage * leakage
            )))
            amplitude_normalized = float(np.clip(
                (amplitude_rmse - 0.04) / (0.25 - 0.04), 0.0, 1.0,
            ))
            normalized = max(phase_normalized, amplitude_normalized)
        elif self.residual_basis == "quadratic_complex" and bits_per_symbol == 4:
            fitted_log_gain = (
                direct[3] + direct[4] * _PILOT_K
                + direct[5] * _PILOT_K * _PILOT_K
            )
            log_gain_error = (
                np.log(np.maximum(np.abs(pilots), 1e-6)) - fitted_log_gain
            )
            amplitude_rmse = float(np.sqrt(np.mean(
                log_gain_error * log_gain_error
            )))
            amplitude_normalized = float(np.clip(
                (amplitude_rmse - 0.04) / (0.25 - 0.04), 0.0, 1.0,
            ))
            # Both the phase and magnitude surfaces must be trustworthy before
            # either nonlinear correction receives appreciable live strength.
            normalized = max(phase_normalized, amplitude_normalized)
        residual_gate = normalized * normalized * (3.0 - 2.0 * normalized)
        return rmse, 1.0 - residual_gate, residual_gate

    def _smooth_coefficients(self, estimate: np.ndarray,
                             confidence: float) -> tuple[np.ndarray, float]:
        """Confidence-weight the current correction against the prior symbol."""
        temporal_alpha = (
            self.temporal_alpha_noisy
            + (self.temporal_alpha_clean - self.temporal_alpha_noisy)
            * float(confidence)
        )
        if self._temporal_coefficients is None:
            smoothed = np.asarray(estimate, dtype=np.float64).copy()
            applied_alpha = 1.0
        else:
            previous = self._temporal_coefficients
            cpe_innovation = np.angle(np.exp(1j * (estimate[0] - previous[0])))
            smoothed = previous + temporal_alpha * (estimate - previous)
            smoothed[0] = previous[0] + temporal_alpha * cpe_innovation
            smoothed[0] = np.angle(np.exp(1j * smoothed[0]))
            applied_alpha = temporal_alpha
        self._temporal_coefficients = smoothed.copy()
        return smoothed, float(applied_alpha)

    @staticmethod
    def _qam16_phase_strength(confidence: float) -> float:
        """Conservatively enable pilot phase only when its fit is reliable."""
        span = _QAM16_PHASE_CONFIDENCE_HIGH - _QAM16_PHASE_CONFIDENCE_LOW
        normalized = float(np.clip(
            (float(confidence) - _QAM16_PHASE_CONFIDENCE_LOW) / span,
            0.0,
            1.0,
        ))
        smooth_confidence = normalized * normalized * (3.0 - 2.0 * normalized)
        return _QAM16_PHASE_MAX_STRENGTH * smooth_confidence

    def _qam16_bong_phase_floor(self, confidence: float) -> float:
        """Use current pilots to raise BONG phase application when reliable."""
        span = (_QAM16_ADAPTIVE_CONFIDENCE_HIGH
                - _QAM16_ADAPTIVE_CONFIDENCE_LOW)
        normalized = float(np.clip(
            (float(confidence) - _QAM16_ADAPTIVE_CONFIDENCE_LOW) / span,
            0.0, 1.0,
        ))
        smooth = normalized * normalized * (3.0 - 2.0 * normalized)
        return (self.qam16_bong_phase_strength
                + (self.qam16_bong_phase_adaptive_max_strength
                   - self.qam16_bong_phase_strength) * smooth)

    def _causal_residual_target(self, direct: np.ndarray, confidence: float,
                                enabled: bool) -> np.ndarray:
        """Return the bounded innovation from this pilot fit to the prior symbol.

        The reference is updated only from analytical pilot-line fits.  It is
        therefore identical in the matched BONG and SGD lanes even after their
        learned outputs diverge.  L-SIG seeds the reference without changing its
        established zero-residual behavior; only 16-QAM consumes the innovation.
        """
        previous = self._causal_pilot_reference
        if previous is None:
            self._causal_pilot_reference = direct.copy()
            return np.zeros(self.output_dim, dtype=np.float64)

        if enabled:
            innovation = previous - direct
            innovation[0] = np.angle(np.exp(1j * innovation[0]))
            limits = self._residual_limits()
            target = np.clip(innovation, -limits, limits)
        else:
            target = np.zeros(self.output_dim, dtype=np.float64)

        alpha = (
            self.temporal_alpha_noisy
            + (self.temporal_alpha_clean - self.temporal_alpha_noisy)
            * float(confidence)
        )
        direct_cpe_innovation = np.angle(
            np.exp(1j * (direct[0] - previous[0]))
        )
        updated = previous + alpha * (direct - previous)
        updated[0] = np.angle(np.exp(1j * (
            previous[0] + alpha * direct_cpe_innovation
        )))
        self._causal_pilot_reference = updated
        return target

    def _residual_limits(self) -> np.ndarray:
        if self.residual_basis in {
            "linear_phase_real", "linear_phase_real_nonlinear",
        }:
            return _LINEAR_PHASE_REAL_LIMITS
        if self.residual_basis == "quadratic_complex":
            return _QUADRATIC_COMPLEX_LIMITS
        return _QUADRATIC_COMPLEX_LIMITS[:2]

    def _nonlinear_features(self, values: np.ndarray) -> np.ndarray:
        z = np.asarray(values, dtype=np.complex128).ravel()
        radius2 = np.clip(np.abs(z) ** 2, 0.0, 2.5)
        previous = self._previous_data_symbol
        if previous is None or previous.shape != z.shape:
            previous = np.zeros_like(z)
        return np.column_stack((
            z.real, z.imag,
            z.real * radius2, z.imag * radius2,
            z.real * radius2 * radius2, z.imag * radius2 * radius2,
            z.real, -z.imag,  # conjugate/IQ-imbalance basis
            previous.real, previous.imag,
        ))

    def _decision_directed_update(
        self, corrected: np.ndarray,
    ) -> tuple[np.ndarray, int, float, float, float]:
        """Causally learn a bounded nonlinear residual from confident data."""
        data = np.asarray(corrected, dtype=np.complex128)[_ACTIVE_DATA_MASK]
        features = self._nonlinear_features(data)
        distances = np.abs(data[:, None] - _QAM16_CONSTELLATION[None, :])
        order = np.argsort(distances, axis=1)
        nearest = _QAM16_CONSTELLATION[order[:, 0]]
        first = distances[np.arange(data.size), order[:, 0]]
        second = distances[np.arange(data.size), order[:, 1]]
        margin = np.clip((second - first) / np.maximum(second, 1e-9), 0.0, 1.0)
        radial_confidence = np.clip((0.24 - first) / 0.12, 0.0, 1.0)
        weights = margin * radial_confidence
        selected = weights > 0.20
        used = int(np.count_nonzero(selected))
        self._previous_data_symbol = data.copy()
        if used < 8:
            return corrected, used, 0.0, 0.0, 0.0

        phi = np.column_stack((features[selected], np.ones(used)))
        target_complex = nearest[selected] - data[selected]
        targets = np.column_stack((target_complex.real, target_complex.imag))
        sample_weights = weights[selected]
        theta = np.column_stack((self.nonlinear_w, self.nonlinear_b))
        prediction = phi @ theta.T
        error = targets - prediction
        weight_sum = max(float(np.sum(sample_weights)), 1e-12)
        loss_before = float(np.sum(
            sample_weights[:, None] * error * error
        ) / weight_sum)
        reliability = 0.0
        if self.optimizer in {"bong", "bong_full"}:
            # This head deliberately uses diagonal BONG even when the pilot
            # phase head is configured for a full covariance posterior.
            variance = max(self.observation_variance, 1e-9)
            precision = self.nonlinear_precision.reshape(2, -1)
            energy = np.sum(sample_weights[:, None] * phi * phi, axis=0)
            score = (
                (sample_weights[:, None] * error).T @ phi
            ) / variance
            new_precision = precision + self.alpha * energy[None, :] / variance
            candidate = theta + self.alpha * score / new_precision
            posterior_variance = float(np.mean(
                np.sum(phi * phi / np.maximum(new_precision[0], 1e-12), axis=1)
            ))
            reliability = variance / max(variance + posterior_variance, 1e-12)
        else:
            gradient = -2.0 * (
                (sample_weights[:, None] * error).T @ phi
            ) / weight_sum
            candidate = theta - self.learning_rate * gradient
            new_precision = None

        delta = candidate - theta
        accepted = False
        step = 1.0
        for _ in range(8):
            trial = theta + step * delta
            trial_error = targets - phi @ trial.T
            loss_after = float(np.sum(
                sample_weights[:, None] * trial_error * trial_error
            ) / weight_sum)
            if np.isfinite(loss_after) and loss_after <= loss_before:
                accepted = True
                break
            step *= 0.5
        if accepted:
            self.nonlinear_w = trial[:, :-1]
            self.nonlinear_b = trial[:, -1]
            if new_precision is not None:
                self.nonlinear_precision = new_precision.ravel()
        else:
            loss_after = loss_before

        predicted = features @ self.nonlinear_w.T + self.nonlinear_b
        delta_complex = predicted[:, 0] + 1j * predicted[:, 1]
        maximum = 0.18 * np.maximum(np.abs(data), 1.0 / np.sqrt(10.0))
        delta_complex *= np.minimum(
            1.0, maximum / np.maximum(np.abs(delta_complex), 1e-12),
        )
        decision_quality = float(np.mean(sample_weights))
        strength = decision_quality * (
            float(np.clip(reliability, 0.0, 1.0))
            if self.optimizer in {"bong", "bong_full"} else 0.25
        )
        output = np.asarray(corrected, dtype=np.complex128).copy()
        output[_ACTIVE_DATA_MASK] += strength * delta_complex
        return output, used, reliability, loss_before, loss_after

    def _direct_qpsk(self, symbol_64, polarity_index, input_scale, started):
        """Current-pilot common phase only; no DATA CNN update or phase slope."""
        active=np.asarray(symbol_64,dtype=np.complex128)[seq_mask]
        pilots=self.despread_bpsk_pilots(symbol_64,polarity_index)
        valid=np.isfinite(pilots)&(np.abs(pilots)>1e-12)
        correlation=np.sum(pilots[valid])
        phase=(float(np.angle(correlation)) if abs(correlation)>1e-12*max(
            1.,float(np.sum(abs(pilots[valid])))) else 0.)
        output=active*np.exp(-1j*phase)/float(input_scale)
        fit_error=np.angle(pilots[valid]*np.exp(-1j*phase))
        confidence=float(abs(correlation)/max(float(np.sum(abs(pilots[valid]))),1e-12))
        elapsed=(time.perf_counter()-started)*1000.
        self.update_count+=1
        self.last_update_ms=self.last_inference_ms=elapsed
        self.last_training_ms=0.
        zeros=np.zeros(self.output_dim)
        return PilotBongResult(equalized_52=np.stack((output.real,output.imag)),
            target_cpe_sco=np.array([phase,0.]),predicted_cpe_sco=np.array([phase,0.]),
            pilot_fit_rmse_rad=float(np.sqrt(np.mean(fit_error**2))) if fit_error.size else 0.,
            pilot_confidence=confidence,residual_gate=0.,temporal_alpha=1.,despread_pilots=pilots,
            expanded_phase_52=np.full(52,phase),expanded_log_gain_52=np.zeros(52),
            phase_strength=1.,amplitude_strength=0.,update_ms=elapsed,training_ms=0.,inference_ms=elapsed,
            optimizer=self.optimizer,residual_training_target=zeros.copy(),
            residual_prediction_before=zeros.copy(),residual_prediction_after=zeros.copy(),
            residual_loss_before=0.,residual_loss_after=0.,optimizer_step_accepted=False)

    def update_then_equalize(self, symbol_64: np.ndarray, polarity_index: int,
                             input_scale: float,
                             bits_per_symbol: int = 1,
                             packet_ltf_snr_db: float | None = None,
                             prepared_observation=None,
                             ) -> PilotBongResult:
        started = time.perf_counter()
        if not np.isfinite(input_scale) or input_scale <= 0.0:
            raise ValueError("input_scale must be finite and positive")
        if bits_per_symbol == 2 and self.qpsk_phase_mode == "direct_cpe":
            return self._direct_qpsk(symbol_64,polarity_index,input_scale,started)
        if prepared_observation is None:
            prepared_observation = self.prepare_observation(
                symbol_64, polarity_index, bits_per_symbol,
            )
        pilots, x, direct, fit_rmse, confidence, residual_gate = (
            prepared_observation
        )
        # Keep the deployed QPSK zero-target path by default. The experimental
        # QPSK branch uses only this symbol's known pilots and preceding pilot
        # fits; both optimizer lanes receive the same causal target.
        residual_target = self._causal_residual_target(
            direct, confidence, enabled=(
                bits_per_symbol == 4
                or (bits_per_symbol == 2 and self.qpsk_causal_innovation)
            ),
        )
        training_started = time.perf_counter()
        prediction, cache = self._forward(x)
        jac = self._last_layer_jacobian(cache)
        trainable = self._pack_last_layer()
        # A zero residual is trustworthy when the direct pilot line fits well.
        # Keep a small update at low confidence so every 4-us symbol still
        # completes its causal optimizer step before being equalized.
        update_weight = 0.25 + 0.75 * confidence
        covariance_candidate = None
        posterior_reliability = 0.0
        if self.optimizer == "bong":
            variance = max(self.observation_variance, 1e-9)
            packet_bits = self._packet_bits_per_symbol or bits_per_symbol
            effective_alpha = self.alpha_by_bits_per_symbol.get(
                packet_bits, self.alpha,
            ) * update_weight
            new_precision = (
                self.precision[80:]
                + effective_alpha * np.sum(jac * jac, axis=0) / variance
            )
            score = np.sum(
                jac * (residual_target - prediction)[:, None], axis=0,
            ) / variance
            delta = effective_alpha * score / new_precision
            posterior_variances = np.sum(
                jac * jac / np.maximum(new_precision[None, :], 1e-12), axis=1,
            )
            posterior_variance = float(np.mean(posterior_variances))
            posterior_reliability = variance / max(
                variance + posterior_variance, 1e-12,
            )
        elif self.optimizer == "bong_full":
            phi = np.concatenate((cache[2], np.ones(1, dtype=np.float64)))
            covariance = self.last_layer_covariance
            effective_variance = max(
                self.observation_variance / max(update_weight, 1e-6), 1e-9,
            )
            projected = covariance @ phi
            innovation_variance = effective_variance + float(phi @ projected)
            gain = projected / innovation_variance
            innovation = residual_target - prediction
            delta_w = innovation[:, None] * gain[None, :]
            delta = np.concatenate((delta_w[:, :80].ravel(), delta_w[:, 80]))
            covariance_candidate = covariance - np.outer(gain, projected)
            covariance_candidate = 0.5 * (
                covariance_candidate + covariance_candidate.T
            )
            new_precision = self.precision
            posterior_variance = float(phi @ covariance_candidate @ phi)
            posterior_reliability = effective_variance / max(
                effective_variance + posterior_variance, 1e-12,
            )
        else:
            # One conventional full-batch gradient-descent step on the same
            # residual objective and the same final-layer parameters.
            # The training observation and objective match BONG's; deployed
            # residual strengths and phase application are configured
            # separately, so packet results are not an optimizer-only ablation.
            gradient = jac.T @ (prediction - residual_target)
            delta = -self.learning_rate * update_weight * gradient
            new_precision = self.precision

        # Backtrack cheaply so either published per-symbol optimizer step
        # always improves the identical two-parameter residual objective.
        baseline_loss = float(np.sum((prediction - residual_target) ** 2))
        step = 1.0
        accepted = False
        for _ in range(8):
            self._unpack_last_layer(trainable + step * delta)
            candidate = self.fc_w @ cache[2] + self.fc_b
            if np.all(np.isfinite(candidate)) and float(np.sum(
                    (candidate - residual_target) ** 2)) <= baseline_loss:
                accepted = True
                break
            step *= 0.5
        else:
            self._unpack_last_layer(trainable)
        if self.optimizer == "bong":
            self.precision[80:] = new_precision
            if accepted and np.linalg.norm(step * delta) > 1e-12:
                self.successful_update_count += 1
        elif self.optimizer == "bong_full":
            if accepted:
                # Backtracking scales the mean step only. The covariance
                # update is committed for an accepted Bayesian observation.
                self.last_layer_covariance = covariance_candidate
                if np.linalg.norm(step * delta) > 1e-12:
                    self.successful_update_count += 1
        trained_residual = self.fc_w @ cache[2] + self.fc_b
        trained_loss = float(np.sum(
            (trained_residual - residual_target) ** 2
        ))
        training_ms = (time.perf_counter() - training_started) * 1000.0
        inference_started = time.perf_counter()
        # The learned denoising residual is deliberately bounded so the tiny
        # CNN cannot move far away from the direct four-pilot regression.
        limits = self._residual_limits()
        bounded_residual = limits * np.tanh(trained_residual / limits)
        residual_bits = self._packet_bits_per_symbol or bits_per_symbol
        if residual_bits == 1:
            residual_strength = self.bpsk_residual_strength
        elif residual_bits == 2:
            residual_strength = self.qpsk_residual_strength
        else:
            residual_strength = 1.0
        gated = direct + residual_gate * residual_strength * bounded_residual
        gated[0] = np.angle(np.exp(1j * gated[0]))
        trained, temporal_alpha = self._smooth_coefficients(gated, confidence)
        active = np.asarray(symbol_64, dtype=np.complex64)[seq_mask]
        phase = trained[0] + trained[1] * _ACTIVE_K
        log_gain = np.zeros_like(_ACTIVE_K)
        if self.residual_basis in {
            "linear_phase_real", "linear_phase_real_nonlinear",
        } and bits_per_symbol == 4:
            log_gain = trained[2] + trained[3] * _ACTIVE_K
        elif self.residual_basis == "quadratic_complex" and bits_per_symbol == 4:
            phase = phase + trained[2] * _ACTIVE_K * _ACTIVE_K
            log_gain = (
                trained[3] + trained[4] * _ACTIVE_K
                + trained[5] * _ACTIVE_K * _ACTIVE_K
            )
        # Select how much of the trained phase reaches the live demapper. The
        # complete estimate remains available to the diagnostic shadow paths.
        if bits_per_symbol == 4:
            # The LTF ablation supports at most a quarter-strength phase
            # correction. Apply it only when the four-pilot line fit is clean.
            phase_strength = self._qam16_phase_strength(confidence)
            if (
                not self.optimizer_neutral_inference
                and self.optimizer in {"bong", "bong_full"}
                and confidence > _QAM16_PHASE_CONFIDENCE_LOW
            ):
                # BONG can distinguish a noisy pilot fit from an uncertain
                # learned correction through its posterior covariance. Let a
                # confident posterior apply more of the causal phase surface;
                # SGD has no calibrated uncertainty and retains the pilot-fit
                # gate above.
                posterior_strength = (
                    _QAM16_BONG_POSTERIOR_MAX_STRENGTH
                    * float(np.clip(posterior_reliability, 0.0, 1.0))
                )
                phase_strength = max(phase_strength, posterior_strength)
            amplitude_strength = (
                min(
                    _QAM16_AMPLITUDE_MAX_STRENGTH,
                    _QAM16_AMPLITUDE_MAX_STRENGTH
                    * phase_strength / _QAM16_PHASE_MAX_STRENGTH,
                )
                if self.residual_basis in {
                    "linear_phase_real", "linear_phase_real_nonlinear",
                    "quadratic_complex",
                } else 0.0
            )
            # Apply the configured BONG-only pilot-confidence phase floor
            # after deriving amplitude_strength, leaving amplitude unchanged.
            if self.optimizer_neutral_inference or self.optimizer in {"bong", "bong_full"}:
                if not self.optimizer_neutral_inference:
                    phase_strength = max(
                        phase_strength,
                        self._qam16_bong_phase_floor(confidence),
                    )
                if self.qam16_bong_pilot_mode == "direct_cpe_residual_slope":
                    # Four current-symbol pilots give a direct common phase.
                    # Only the learned frequency slope remains adaptive. A
                    # bounded slope cannot rotate all 48 DATA bins together.
                    valid = np.isfinite(pilots) & (np.abs(pilots) > 1e-12)
                    phasors = pilots[valid]
                    correlation = np.sum(phasors)
                    direct_cpe = (
                        float(np.angle(correlation))
                        if abs(correlation) > 1e-12 * max(
                            1.0, float(np.sum(np.abs(phasors)))
                        ) else 0.0
                    )
                    bounded_slope = float(np.clip(trained[1], -0.08, 0.08))
                    phase = (
                        direct_cpe
                        + phase_strength * bounded_slope * _ACTIVE_K
                    )
                    phase_strength = 1.0
        elif bits_per_symbol == 1:
            # Matched 239-byte SDR packet replay showed that the smoothed,
            # half-strength learned phase loses packets even with LS input.
            # Keep the causal pilot CNN update, but use this symbol's direct
            # four-pilot common phase for BPSK DATA. The legacy output remains
            # selectable for controlled comparisons.
            if self.bpsk_phase_mode == "direct":
                valid_pilots = np.isfinite(pilots) & (np.abs(pilots) > 1e-12)
                phasors = pilots[valid_pilots]
                correlation = np.sum(phasors)
                direct_cpe = (
                    float(np.angle(correlation))
                    if abs(correlation) > 1e-12 * max(
                        1.0, float(np.sum(np.abs(phasors)))
                    ) else 0.0
                )
                phase = np.full_like(_ACTIVE_K, direct_cpe)
                phase_strength = 1.0
            else:
                phase_strength = _BPSK_PHASE_STRENGTH
            amplitude_strength = 0.0
        else:
            phase_strength = 1.0
            amplitude_strength = 0.0
        # The experimental amplitude surface is deliberately weaker than the
        # phase surface because BPSK pilots cannot distinguish inner and outer
        # 16-QAM radii. It corrects only the smooth multiplicative envelope.
        corrected = (
            active * np.exp(-1j * phase_strength * phase)
            * np.exp(-amplitude_strength * log_gain)
            / float(input_scale)
        )
        nonlinear_decisions_used = 0
        nonlinear_reliability = 0.0
        nonlinear_loss_before = 0.0
        nonlinear_loss_after = 0.0
        nonlinear_training_ms = 0.0
        if (
            self.residual_basis == "linear_phase_real_nonlinear"
            and bits_per_symbol == 4
        ):
            nonlinear_started = time.perf_counter()
            (
                corrected, nonlinear_decisions_used,
                nonlinear_reliability, nonlinear_loss_before,
                nonlinear_loss_after,
            ) = self._decision_directed_update(corrected)
            nonlinear_training_ms = (
                time.perf_counter() - nonlinear_started
            ) * 1000.0
            training_ms += nonlinear_training_ms
        inference_ms = max(
            0.0,
            (time.perf_counter() - inference_started) * 1000.0
            - nonlinear_training_ms,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self.update_count += 1
        self.last_update_ms = elapsed_ms
        self.last_training_ms = training_ms
        self.last_inference_ms = inference_ms
        return PilotBongResult(
            equalized_52=np.stack((corrected.real, corrected.imag)),
            target_cpe_sco=direct[:2].copy(),
            predicted_cpe_sco=trained[:2].copy(),
            pilot_fit_rmse_rad=fit_rmse,
            pilot_confidence=confidence,
            residual_gate=residual_gate,
            temporal_alpha=temporal_alpha,
            despread_pilots=pilots.copy(),
            expanded_phase_52=phase.copy(),
            expanded_log_gain_52=log_gain.copy(),
            phase_strength=float(phase_strength),
            amplitude_strength=float(amplitude_strength),
            update_ms=elapsed_ms,
            training_ms=training_ms,
            inference_ms=inference_ms,
            optimizer=self.optimizer,
            residual_training_target=residual_target.copy(),
            residual_prediction_before=prediction.copy(),
            residual_prediction_after=trained_residual.copy(),
            residual_loss_before=baseline_loss,
            residual_loss_after=trained_loss,
            optimizer_step_accepted=accepted,
            posterior_reliability=float(posterior_reliability),
            nonlinear_decisions_used=nonlinear_decisions_used,
            nonlinear_reliability=float(nonlinear_reliability),
            nonlinear_loss_before=float(nonlinear_loss_before),
            nonlinear_loss_after=float(nonlinear_loss_after),
        )


class PilotConstellationResidual:
    """Expand four pilots over all 16-QAM regions and learn an I/Q residual.

    Each despread pilot is a direct complex observation of the residual channel
    at its subcarrier. Multiplying that observation by every ideal 16-QAM label
    creates 64 causal supervised examples. Radius-normalized loss gives all 16
    regions equal weight and puts radial (amplitude) and tangential (phase)
    displacement in the same dimensionless units. BONG and SGD update only the
    identical final linear layer over a fixed nonlinear feature map.
    """

    _CONSTELLATION = _QAM16_CONSTELLATION
    _FEATURE_DIM = 12

    def __init__(self, optimizer: str = "bong_full",
                 observation_variance: float = 0.02,
                 prior_precision: float = 100.0,
                 packet_retention: float = 0.10,
                 learning_rate: float = 0.01):
        self.optimizer = str(optimizer).strip().lower()
        if self.optimizer == "bong":
            self.optimizer = "bong_full"
        if self.optimizer not in {"bong_full", "sgd"}:
            raise ValueError("constellation residual optimizer must be BONG or SGD")
        self.observation_variance = float(observation_variance)
        self.prior_precision = float(prior_precision)
        self.packet_retention = float(packet_retention)
        self.learning_rate = float(learning_rate)
        if not 0.0 < self.packet_retention <= 1.0:
            raise ValueError("packet_retention must be in (0, 1]")
        self.fc_w = np.zeros((2, self._FEATURE_DIM), dtype=np.float64)
        self.fc_b = np.zeros(2, dtype=np.float64)
        self._initial = self._pack().copy()
        self.last_layer_covariance = (
            np.eye(self._FEATURE_DIM + 1, dtype=np.float64)
            / self.prior_precision
        )
        self.output_dim = 2
        self.residual_basis = "constellation_iq"
        self.baseline_loaded = True
        self.update_count = 0
        self.successful_update_count = 0
        self.last_update_ms = 0.0
        self.last_training_ms = 0.0
        self.last_inference_ms = 0.0

    @property
    def total_params(self) -> int:
        return int(self._initial.size)

    @property
    def online_trainable_params(self) -> int:
        return int(self._initial.size)

    def _pack(self) -> np.ndarray:
        return np.concatenate((self.fc_w.ravel(), self.fc_b))

    def _unpack(self, theta: np.ndarray) -> None:
        values = np.asarray(theta, dtype=np.float64)
        self.fc_w = values[:2 * self._FEATURE_DIM].reshape(
            2, self._FEATURE_DIM,
        )
        self.fc_b = values[2 * self._FEATURE_DIM:2 * self._FEATURE_DIM + 2]

    def reset(self) -> None:
        self._unpack(self._initial.copy())
        self.last_layer_covariance = (
            np.eye(self._FEATURE_DIM + 1, dtype=np.float64)
            / self.prior_precision
        )
        self.update_count = 0
        self.successful_update_count = 0
        self.last_update_ms = 0.0
        self.last_training_ms = 0.0
        self.last_inference_ms = 0.0

    def start_packet(self) -> None:
        if self.optimizer != "bong_full":
            return
        inflated = self.last_layer_covariance / self.packet_retention
        eigenvalues, eigenvectors = np.linalg.eigh(inflated)
        maximum_variance = (
            1.0 / self.prior_precision / self.packet_retention
        )
        self.last_layer_covariance = (
            eigenvectors
            * np.clip(eigenvalues, 1e-12, maximum_variance)[None, :]
        ) @ eigenvectors.T

    @staticmethod
    def _features(values: np.ndarray, carriers: np.ndarray) -> np.ndarray:
        z = np.asarray(values, dtype=np.complex128).ravel()
        k = np.asarray(carriers, dtype=np.float64).ravel()
        i = z.real
        q = z.imag
        radius2 = np.clip(i * i + q * q, 0.0, 2.5)
        k2 = k * k
        return np.column_stack((
            i, q, k,
            i * k, q * k,
            i * k2, q * k2,
            i * radius2, q * radius2,
            i * radius2 * radius2, q * radius2 * radius2,
            2.0 * i * q,
        ))

    @classmethod
    def _expanded_training_set(cls, pilots: np.ndarray):
        observed = []
        targets = []
        carriers = []
        weights = []
        for pilot, carrier in zip(pilots, _PILOT_K):
            for label in cls._CONSTELLATION:
                synthetic = label * pilot
                observed.append(synthetic)
                targets.append(label - synthetic)
                carriers.append(carrier)
                # Equalize inner/outer-region influence. With this weight, an
                # equal fractional amplitude or phase error has equal loss at
                # every one of the 16 labels.
                weights.append(1.0 / max(abs(label) ** 2, 1e-6))
        observed = np.asarray(observed, dtype=np.complex128)
        target_complex = np.asarray(targets, dtype=np.complex128)
        features = cls._features(observed, np.asarray(carriers))
        targets_iq = np.column_stack((target_complex.real, target_complex.imag))
        return features, targets_iq, np.asarray(weights, dtype=np.float64)

    @staticmethod
    def _confidence(pilots: np.ndarray) -> tuple[float, float]:
        design = np.column_stack((np.ones(4), _PILOT_K))
        fit_real = design @ (np.linalg.pinv(design) @ pilots.real)
        fit_imag = design @ (np.linalg.pinv(design) @ pilots.imag)
        rmse = float(np.sqrt(np.mean(
            (pilots.real - fit_real) ** 2 + (pilots.imag - fit_imag) ** 2
        )))
        normalized = float(np.clip((rmse - 0.04) / 0.21, 0.0, 1.0))
        rejection = normalized * normalized * (3.0 - 2.0 * normalized)
        return rmse, 1.0 - rejection

    def _predict(self, features: np.ndarray) -> np.ndarray:
        return features @ self.fc_w.T + self.fc_b[None, :]

    def update_then_equalize(self, symbol_64: np.ndarray, polarity_index: int,
                             input_scale: float,
                             bits_per_symbol: int = 1,
                             packet_ltf_snr_db: float | None = None
                             ) -> PilotBongResult:
        started = time.perf_counter()
        if not np.isfinite(input_scale) or input_scale <= 0.0:
            raise ValueError("input_scale must be finite and positive")
        pilots = PilotRegressionBONG.despread_bpsk_pilots(
            symbol_64, polarity_index,
        )
        direct = PilotRegressionBONG._target_from_pilots(pilots)
        fit_rmse, confidence = self._confidence(pilots)
        active = np.asarray(symbol_64, dtype=np.complex128)[seq_mask]

        # The experiment is strictly 16-QAM. L-SIG and other modulations pass
        # through with zero adaptation so their established paths do not move.
        if bits_per_symbol != 4:
            corrected = active / float(input_scale)
            elapsed = (time.perf_counter() - started) * 1000.0
            return PilotBongResult(
                equalized_52=np.stack((corrected.real, corrected.imag)),
                target_cpe_sco=direct.copy(),
                predicted_cpe_sco=direct.copy(),
                pilot_fit_rmse_rad=fit_rmse,
                pilot_confidence=confidence,
                residual_gate=0.0,
                temporal_alpha=1.0,
                despread_pilots=pilots.copy(),
                expanded_phase_52=np.zeros(52),
                expanded_log_gain_52=np.zeros(52),
                phase_strength=0.0,
                amplitude_strength=0.0,
                update_ms=elapsed, training_ms=0.0,
                inference_ms=elapsed, optimizer=self.optimizer,
                residual_training_target=np.zeros(2),
                residual_prediction_before=np.zeros(2),
                residual_prediction_after=np.zeros(2),
                residual_loss_before=0.0,
                residual_loss_after=0.0,
                optimizer_step_accepted=True,
            )

        features, targets, weights = self._expanded_training_set(pilots)
        training_started = time.perf_counter()
        before = self._pack().copy()
        prediction_before_all = self._predict(features)
        weighted_error = prediction_before_all - targets
        baseline_loss = float(np.mean(
            weights[:, None] * weighted_error * weighted_error
        ))
        covariance_candidate = None

        if self.optimizer == "bong_full":
            candidate_w = self.fc_w.copy()
            candidate_b = self.fc_b.copy()
            covariance = self.last_layer_covariance.copy()
            for feature, target, weight in zip(features, targets, weights):
                phi = np.concatenate((feature, np.ones(1)))
                projected = covariance @ phi
                variance = (
                    self.observation_variance / max(weight * confidence, 1e-6)
                    + float(phi @ projected)
                )
                gain = projected / max(variance, 1e-9)
                prediction = candidate_w @ feature + candidate_b
                update = (target - prediction)[:, None] * gain[None, :]
                candidate_w += update[:, :self._FEATURE_DIM]
                candidate_b += update[:, self._FEATURE_DIM]
                covariance -= np.outer(gain, projected)
                covariance = 0.5 * (covariance + covariance.T)
            candidate = np.concatenate((candidate_w.ravel(), candidate_b))
            covariance_candidate = covariance
        else:
            scale = weights / max(float(np.sum(weights)), 1e-12)
            gradient_w = 2.0 * (
                (scale[:, None] * weighted_error).T @ features
            )
            gradient_b = 2.0 * np.sum(
                scale[:, None] * weighted_error, axis=0,
            )
            candidate = before - self.learning_rate * np.concatenate((
                gradient_w.ravel(), gradient_b,
            ))

        delta = candidate - before
        accepted = False
        step = 1.0
        for _ in range(8):
            self._unpack(before + step * delta)
            candidate_prediction = self._predict(features)
            candidate_error = candidate_prediction - targets
            candidate_loss = float(np.mean(
                weights[:, None] * candidate_error * candidate_error
            ))
            if np.isfinite(candidate_loss) and candidate_loss <= baseline_loss:
                accepted = True
                break
            step *= 0.5
        if not accepted:
            self._unpack(before)
            candidate_prediction = prediction_before_all
            candidate_loss = baseline_loss
        elif self.optimizer == "bong_full":
            self.last_layer_covariance = covariance_candidate
        if accepted and np.linalg.norm(step * delta) > 1e-12:
            self.successful_update_count += 1
        training_ms = (time.perf_counter() - training_started) * 1000.0

        inference_started = time.perf_counter()
        data_features = self._features(active, _ACTIVE_K)
        predicted_delta = self._predict(data_features)
        delta_complex = predicted_delta[:, 0] + 1j * predicted_delta[:, 1]
        # Bound the learned displacement relative to each received point. The
        # same confidence strength applies to radial and tangential components.
        maximum = 0.35 * np.maximum(np.abs(active), 1.0 / np.sqrt(10.0))
        magnitude = np.abs(delta_complex)
        bounded_delta = delta_complex * np.minimum(
            1.0, maximum / np.maximum(magnitude, 1e-12),
        )
        correction_strength = 0.25 * confidence
        corrected = (
            active + correction_strength * bounded_delta
        ) / float(input_scale)
        inference_ms = (time.perf_counter() - inference_started) * 1000.0
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self.update_count += 1
        self.last_update_ms = elapsed_ms
        self.last_training_ms = training_ms
        self.last_inference_ms = inference_ms

        mean_target = np.mean(targets, axis=0)
        mean_before = np.mean(prediction_before_all, axis=0)
        mean_after = np.mean(candidate_prediction, axis=0)
        return PilotBongResult(
            equalized_52=np.stack((corrected.real, corrected.imag)),
            target_cpe_sco=direct.copy(),
            predicted_cpe_sco=direct.copy(),
            pilot_fit_rmse_rad=fit_rmse,
            pilot_confidence=confidence,
            residual_gate=1.0 - confidence,
            temporal_alpha=1.0,
            despread_pilots=pilots.copy(),
            expanded_phase_52=np.zeros(52),
            expanded_log_gain_52=np.zeros(52),
            phase_strength=float(correction_strength),
            amplitude_strength=float(correction_strength),
            update_ms=elapsed_ms,
            training_ms=training_ms,
            inference_ms=inference_ms,
            optimizer=self.optimizer,
            residual_training_target=mean_target,
            residual_prediction_before=mean_before,
            residual_prediction_after=mean_after,
            residual_loss_before=baseline_loss,
            residual_loss_after=candidate_loss,
            optimizer_step_accepted=accepted,
        )
