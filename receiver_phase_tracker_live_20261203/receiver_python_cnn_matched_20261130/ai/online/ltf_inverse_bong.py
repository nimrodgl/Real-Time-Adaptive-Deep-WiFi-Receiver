"""Standalone LTF-trained complex inverse-channel CNN for BONG."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ai.common.data_io import LONG_FRAME_SYMBOLS, seq_mask, subcarrier_to_64


LTF_REF = np.zeros(64, dtype=np.complex128)
for _carrier, _value in LONG_FRAME_SYMBOLS.items():
    LTF_REF[subcarrier_to_64[_carrier]] = _value


class LtfInverseBONG:
    """CNN [2,52] -> Conv(2,8,k3) -> LeakyReLU -> Conv(8,2,k1).

    It predicts the complex inverse channel directly. A diagonal BONG update
    uses the current packet's known LTF before the prediction equalizes L-SIG
    and DATA. Runtime output never consumes the LS branch's Y/H symbols.
    """

    DEFAULT_CHECKPOINT = (
        Path(__file__).resolve().parents[1] / "models" /
        "ltf_inverse_bong" / "baseline.npz"
    )

    def __init__(self, alpha=0.03, observation_variance=0.01,
                 prior_precision=200.0, checkpoint_path=None, seed=80211,
                 optimizer="bong", learning_rate=0.01,
                 qam16_residual_strength=0.10,
                 qam16_validation_tolerance=0.02,
                 qam16_clean_snr_db=35.0):
        rng = np.random.default_rng(seed)
        self.conv_w = rng.normal(0, .1, (8, 2, 3))
        self.conv_b = np.zeros(8)
        self.out_w = rng.normal(0, .05, (2, 8))
        self.out_b = np.zeros(2)
        path = self.DEFAULT_CHECKPOINT if checkpoint_path is None else Path(checkpoint_path)
        self.baseline_loaded = False
        if path.is_file():
            with np.load(path) as data:
                self.conv_w = np.asarray(data['conv_w'], dtype=np.float64)
                self.conv_b = np.asarray(data['conv_b'], dtype=np.float64)
                self.out_w = np.asarray(data['out_w'], dtype=np.float64)
                self.out_b = np.asarray(data['out_b'], dtype=np.float64)
            self.baseline_loaded = True
        self.alpha = float(alpha)
        self.optimizer = str(optimizer).strip().lower()
        if self.optimizer not in {"bong", "sgd"}:
            raise ValueError("optimizer must be 'bong' or 'sgd'")
        self.learning_rate = float(learning_rate)
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be finite and positive")
        self.observation_variance = float(observation_variance)
        self.prior_precision = float(prior_precision)
        self.qam16_residual_strength = float(qam16_residual_strength)
        self.qam16_validation_tolerance = float(qam16_validation_tolerance)
        self.qam16_clean_snr_db = float(qam16_clean_snr_db)
        if not 0.0 <= self.qam16_residual_strength <= 1.0:
            raise ValueError("qam16_residual_strength must be in [0, 1]")
        if not 0.0 <= self.qam16_validation_tolerance <= 1.0:
            raise ValueError("qam16_validation_tolerance must be in [0, 1]")
        self._initial = self._pack().copy()
        self.precision = np.full(self.total_params, self.prior_precision)
        self.update_count = 0
        self.successful_update_count = 0
        self.last_update_ms = 0.0
        self.last_loss_before = float("nan")
        self.last_loss_after = float("nan")
        self.last_residual_strength = 0.0
        self.last_residual_proposed_strength = 0.0
        self.last_residual_accepted = False
        self.last_base_validation_loss = float("nan")
        self.last_candidate_validation_loss = float("nan")

    @property
    def total_params(self):
        return 8 * 2 * 3 + 8 + 2 * 8 + 2

    def reset(self):
        self._unpack(self._initial.copy())
        self.precision.fill(self.prior_precision)
        self.update_count = 0
        self.successful_update_count = 0
        self.last_update_ms = 0.0
        self.last_loss_before = float("nan")
        self.last_loss_after = float("nan")
        self.last_residual_strength = 0.0
        self.last_residual_proposed_strength = 0.0
        self.last_residual_accepted = False
        self.last_base_validation_loss = float("nan")
        self.last_candidate_validation_loss = float("nan")

    def _pack(self):
        return np.concatenate((self.conv_w.ravel(), self.conv_b,
                               self.out_w.ravel(), self.out_b))

    def _unpack(self, theta):
        self.conv_w = theta[:48].reshape(8, 2, 3)
        self.conv_b = theta[48:56]
        self.out_w = theta[56:72].reshape(2, 8)
        self.out_b = theta[72:74]

    def _forward(self, x):
        padded = np.pad(np.asarray(x, dtype=np.float64), ((0, 0), (1, 1)))
        windows = np.stack([padded[:, i:i + 52] for i in range(3)], axis=1)
        pre = np.einsum('ock,ckl->ol', self.conv_w, windows) + self.conv_b[:, None]
        hidden = np.where(pre >= 0, pre, .1 * pre)
        output = np.einsum('oc,cl->ol', self.out_w, hidden) + self.out_b[:, None]
        return output

    def _forward_with_hidden(self, x):
        """Return the inverse prediction and frozen convolution features."""
        padded = np.pad(np.asarray(x, dtype=np.float64), ((0, 0), (1, 1)))
        windows = np.stack([padded[:, i:i + 52] for i in range(3)], axis=1)
        pre = np.einsum('ock,ckl->ol', self.conv_w, windows) + self.conv_b[:, None]
        hidden = np.where(pre >= 0, pre, .1 * pre)
        output = np.einsum('oc,cl->ol', self.out_w, hidden) + self.out_b[:, None]
        return output, hidden

    def _forward_with_jacobian(self, x):
        """Return prediction and the exact Jacobian in packed-weight order."""
        padded = np.zeros((2, 54), dtype=np.float64)
        padded[:, 1:53] = np.asarray(x, dtype=np.float64)
        windows = np.stack([padded[:, i:i + 52] for i in range(3)], axis=1)
        pre = np.einsum('ock,ckl->ol', self.conv_w, windows) + self.conv_b[:, None]
        slope = np.where(pre >= 0.0, 1.0, 0.1)
        hidden = np.where(pre >= 0.0, pre, 0.1 * pre)
        output = self.out_w @ hidden + self.out_b[:, None]

        # Rows follow output.ravel(): output head first, then carrier. Columns
        # follow _pack(): conv weights, conv biases, output weights, biases.
        upstream = self.out_w[:, :, None] * slope[None, :, :]
        jac = np.zeros((104, self.total_params), dtype=np.float64)
        jac[:, :48] = np.einsum(
            'ocl,ikl->olcik', upstream, windows,
        ).reshape(104, 48)
        jac[:, 48:56] = upstream.transpose(0, 2, 1).reshape(104, 8)
        for output_index in range(2):
            rows = slice(output_index * 52, (output_index + 1) * 52)
            weights = slice(56 + output_index * 8, 56 + (output_index + 1) * 8)
            jac[rows, weights] = hidden.T
            jac[rows, 72 + output_index] = 1.0
        return output, jac

    @staticmethod
    def _apply_inverse(packet_symbols, inverse):
        """Apply one 52-carrier inverse to every symbol in one vectorized pass."""
        packet = np.asarray(packet_symbols, dtype=np.complex128)
        corrected = np.zeros(packet.shape, dtype=np.complex128)
        corrected[:, seq_mask] = packet[:, seq_mask] * inverse[None, :]
        return [row for row in corrected]

    @staticmethod
    def _measurement(packet_symbols):
        ltf = .5 * (np.asarray(packet_symbols[0]) + np.asarray(packet_symbols[1]))
        channel = ltf[seq_mask] * LTF_REF[seq_mask]
        rms = float(np.sqrt(np.mean(np.abs(channel) ** 2)))
        if not np.isfinite(rms) or rms < 1e-8:
            raise ValueError('Invalid LTF channel RMS')
        normalized = channel / rms
        target = np.conj(normalized) / np.maximum(np.abs(normalized) ** 2, .04)
        target = np.minimum(np.abs(target), 3.0) * np.exp(1j * np.angle(target))
        x = np.stack((normalized.real, normalized.imag))
        y = np.stack((target.real, target.imag))
        return x, y, rms

    def update_then_equalize(self, packet_symbols):
        started = time.perf_counter()
        x, target, channel_rms = self._measurement(packet_symbols)
        prediction, jac = self._forward_with_jacobian(x)
        theta = self._pack()
        error = (target - prediction).ravel()
        variance = max(self.observation_variance, 1e-9)
        if self.optimizer == "bong":
            new_precision = (
                self.precision
                + self.alpha * np.sum(jac * jac, axis=0) / variance
            )
            delta = self.alpha * (jac.T @ error) / variance / new_precision
        else:
            # One full-batch SGD step on exactly the same LTF inverse MSE.
            # Dividing by the 104 real targets makes the learning rate
            # independent of the fixed 52-carrier tensor shape.
            new_precision = self.precision
            gradient = -2.0 * (jac.T @ error) / error.size
            delta = -self.learning_rate * gradient
        baseline_loss = float(np.mean(error ** 2))
        step = 1.0
        accepted = False
        for _ in range(8):
            self._unpack(theta + step * delta)
            candidate = self._forward(x)
            if np.all(np.isfinite(candidate)) and float(np.mean(
                    (candidate - target) ** 2)) <= baseline_loss:
                accepted = True
                break
            step *= .5
        else:
            self._unpack(theta)
        if self.optimizer == "bong":
            self.precision = new_precision
        inverse_iq = self._forward(x)
        final_loss = float(np.mean((inverse_iq - target) ** 2))
        inverse_norm = inverse_iq[0] + 1j * inverse_iq[1]
        # Keep deep fades from producing unbounded DATA samples. This limit is
        # part of the standalone network output and is not an LS fallback.
        inverse_norm = np.minimum(np.abs(inverse_norm), 3.0) * np.exp(
            1j * np.angle(inverse_norm)
        )
        inverse = inverse_norm / channel_rms
        result = self._apply_inverse(packet_symbols, inverse)
        self.update_count += 1
        if accepted and final_loss < baseline_loss - 1e-15:
            self.successful_update_count += 1
        self.last_loss_before = baseline_loss
        self.last_loss_after = final_loss
        self.last_update_ms = (time.perf_counter() - started) * 1000.0
        return result, self.last_update_ms

    def update_then_equalize_16qam(self, packet_symbols, ltf_snr_db=None):
        """Packet-local, noise-aware inverse used only for 16-QAM DATA.

        The posterior is reset before every packet, so no preceding channel
        observation can dominate the two current LTF repetitions.  Only the
        18-parameter output layer receives the causal BONG update.  Its output
        is a bounded residual around a regularized inverse derived inside this
        standalone branch; it never consumes the receiver's LS output.
        """
        started = time.perf_counter()
        prior_success_count = self.successful_update_count
        self.reset()
        # reset() restores the packet-local posterior; session telemetry must
        # remain cumulative across packet-local 16-QAM updates.
        self.successful_update_count = prior_success_count
        x, target, channel_rms = self._measurement(packet_symbols)
        prediction, hidden = self._forward_with_hidden(x)

        # Fast update of the final 2x8 weights and two biases. BONG and SGD
        # use the same packet-local observation, objective and safety gate.
        variance = max(self.observation_variance, 1e-9)
        error = target - prediction
        old_w = self.out_w.copy()
        old_b = self.out_b.copy()
        for output in range(2):
            weight_slice = slice(56 + output * 8, 56 + (output + 1) * 8)
            bias_index = 72 + output
            if self.optimizer == "bong":
                feature_energy = np.sum(hidden * hidden, axis=1)
                new_weight_precision = (
                    self.precision[weight_slice]
                    + self.alpha * feature_energy / variance
                )
                new_bias_precision = (
                    self.precision[bias_index]
                    + self.alpha * hidden.shape[1] / variance
                )
                self.out_w[output] += (
                    self.alpha * (hidden @ error[output]) / variance
                    / new_weight_precision
                )
                self.out_b[output] += (
                    self.alpha * np.sum(error[output]) / variance
                    / new_bias_precision
                )
                self.precision[weight_slice] = new_weight_precision
                self.precision[bias_index] = new_bias_precision
            else:
                count = float(hidden.shape[1])
                self.out_w[output] += (
                    2.0 * self.learning_rate
                    * (hidden @ error[output]) / count
                )
                self.out_b[output] += (
                    2.0 * self.learning_rate * np.sum(error[output]) / count
                )

        updated, _ = self._forward_with_hidden(x)
        if (not np.all(np.isfinite(updated)) or np.mean(
                (updated - target) ** 2) > np.mean((prediction - target) ** 2)):
            self.out_w = old_w
            self.out_b = old_b
            updated = prediction

        ltf0 = np.asarray(packet_symbols[0], dtype=np.complex128)[seq_mask]
        ltf1 = np.asarray(packet_symbols[1], dtype=np.complex128)[seq_mask]
        reference = LTF_REF[seq_mask]
        h0 = ltf0 * reference
        h1 = ltf1 * reference
        channel = .5 * (h0 + h1)
        normalized = channel / channel_rms
        # The disagreement of two repeated LTF observations approximates the
        # noise variance of their mean under stable-channel, uncorrelated-noise
        # assumptions. Regularization prevents deep-fade
        # amplification while vanishing on a clean repeated LTF.
        noise_variance = np.abs(h0 - h1) ** 2 / (
            4.0 * channel_rms * channel_rms
        )
        regularizer = np.maximum(noise_variance, 1e-8)
        base_inverse = np.conj(normalized) / (
            np.abs(normalized) ** 2 + regularizer
        )
        base_inverse = np.minimum(np.abs(base_inverse), 3.0) * np.exp(
            1j * np.angle(base_inverse)
        )

        learned_inverse = updated[0] + 1j * updated[1]
        residual = learned_inverse - base_inverse
        residual_bound = .15 * np.maximum(np.abs(base_inverse), .25)
        residual_scale = np.minimum(
            1.0, residual_bound / np.maximum(np.abs(residual), 1e-12)
        )
        residual *= residual_scale

        clean_ltf = (
            ltf_snr_db is not None and np.isfinite(ltf_snr_db)
            and float(ltf_snr_db) >= self.qam16_clean_snr_db
        )
        candidate_strength = (
            0.0 if clean_ltf else self.qam16_residual_strength
        )
        candidate_inverse = base_inverse + candidate_strength * residual

        def ltf_validation_loss(inverse):
            eq0 = (h0 / channel_rms) * inverse
            eq1 = (h1 / channel_rms) * inverse
            return float(.5 * (
                np.mean(np.abs(eq0 - 1.0) ** 2)
                + np.mean(np.abs(eq1 - 1.0) ** 2)
            ))

        base_loss = ltf_validation_loss(base_inverse)
        candidate_loss = ltf_validation_loss(candidate_inverse)
        validation_limit = (
            base_loss * (1.0 + self.qam16_validation_tolerance) + 1e-12
        )
        accepted = (
            candidate_strength > 0.0 and candidate_loss <= validation_limit
        )
        proposed_strength = candidate_strength
        proposed_loss = candidate_loss
        if not accepted:
            candidate_strength = 0.0
            candidate_inverse = base_inverse
            candidate_loss = base_loss

        inverse = candidate_inverse / channel_rms
        result = self._apply_inverse(packet_symbols, inverse)

        self.update_count = 1
        if accepted and candidate_loss < base_loss - 1e-15:
            self.successful_update_count += 1
        self.last_loss_before = base_loss
        self.last_loss_after = candidate_loss
        self.last_residual_strength = float(candidate_strength)
        self.last_residual_proposed_strength = float(proposed_strength)
        self.last_residual_accepted = bool(accepted)
        self.last_base_validation_loss = float(base_loss)
        self.last_candidate_validation_loss = float(proposed_loss)
        self.last_validation_loss = ltf_validation_loss(candidate_inverse)
        self.last_update_ms = (time.perf_counter() - started) * 1000.0
        return result, self.last_update_ms
