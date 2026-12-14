"""Bridge between admitted packets and the current LS/BONG/SGD receivers.

Packet-local six-tap LTF estimation supplies the analytic filter. Both adaptive
DATA branches use the same neural waveform correction and four known pilots,
with BONG or one-step SGD updating four complex coefficients per symbol.
"""

import copy
import gc

import logging
import os
import threading
import time
from collections import deque, OrderedDict
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np

from ai.common.config import BONGConfig
from ai.common.model_store import ModelEntry, ModulationProfile
from ai.online.model import BayesianOnlineModel, _build_constellation
from ai.online.pilot_regression_bong import (
    PilotConstellationResidual,
    PilotRegressionBONG,
)
from ai.online.ltf_inverse_bong import LtfInverseBONG
from ai.online.lean_ltf_observer import equalize_packet as lean_ltf_equalize_packet
from ai.online.lean_ltf_observer import observe_packet as observe_packet_ltf
from ai.online.lean_ltf_observer import estimate_channel as lean_ltf_estimate_channel
from ai.online.lean_ltf_observer import project_bpsk_short_delay, data_channel_taps
from ai.online.checkpoint import load_checkpoint
from ai.common.data_io import seq_mask as AI_SEQ_MASK, data_idx_52, subcarrier_to_64, LONG_FRAME_SYMBOLS
from python_rx.phy import soft_demap, data_decoder_mode
from ai.common.receiver_refinement import DataConfidence,ls_confidence,soft_metrics,settings as refinement_settings
from ai.common.bong16_options import options as bong16_options
from ai.common import gui_channel
from ai.common import ls_baseline
from backend.modulation_interpreter import (
    decode_l_sig,
    decode_equalized_l_sig_52,
    ENCODING_TO_NBPSC,
    resolve_signal_identity,
)
from contracts.ieee80211a import FRAME_STRUCTURE
from backend.lsig_hypotheses import select_header as select_lsig_header
from backend.lsig_hypotheses import decode_weighted_header

log = logging.getLogger(__name__)


def _with_gc_paused(function):
    """Pause cyclic GC for one allocation-heavy training task."""
    @wraps(function)
    def wrapped(*args, **kwargs):
        gc_was_enabled = gc.isenabled()
        if gc_was_enabled:
            gc.disable()
        try:
            return function(*args, **kwargs)
        finally:
            if gc_was_enabled:
                gc.enable()

    return wrapped

# Default model hyperparameters, used only by the deprecated direct-kwargs
# construction path retained for legacy tests.  Live/production code paths
# construct via ``AiBridge.from_model_entry`` using the new model store.
DEFAULT_MODEL_HPARAMS = {
    "in_dim": 2,
    "hidden_channels": (16, 32),
    "kernel_size": 3,
    "bits_per_symbol": 1,
}

# Map from ENCODING_TO_NBPSC n_bpsc value → modulation profile name.
# Used to select the per-modulation BONG hyperparameters on packet-LTF training
# steps. Even though the LTF sequence itself is BPSK by 802.11a spec,
# the CNN is being tuned to equalize a channel for DATA frames of the
# packet's declared modulation, so we key the α/R update on the L_SIG
# data modulation — not on LTF being BPSK.
_N_BPSC_TO_MOD_NAME = {1: "BPSK", 2: "QPSK", 4: "16QAM", 6: "64QAM"}
_PILOT_PHASE_SHADOW_STRENGTHS = (0.0, 0.25, 0.5, 0.75, 1.0)

# IEEE 802.11a 16-QAM decision threshold: 2/sqrt(10) ≈ 0.6325
_QPSK_UNIT = 1.0 / np.sqrt(2.0)
_QAM16_LEVELS = np.array([-3.0, -1.0, 1.0, 3.0], dtype=np.float64) / np.sqrt(10.0)

# The offline model is trained with unit-amplitude OFDM symbols.  Live FFT
# amplitude changes with TX attenuation and RX gain, so every packet is placed
# back on that canonical scale before either inference or online adaptation.
_LTF_TARGET_RMS = 1.0
_LTF_MIN_RMS = 1e-8

# A candidate is never scored on the LTF that trained it. It must improve on
# both the deployed BONG and immutable CNN checkpoint on two later packets.
_ADAPTATION_MIN_RELATIVE_IMPROVEMENT = 2.5e-4
_ADAPTATION_MIN_RELATIVE_IMPROVEMENT_BY_MODULATION = {
    # The latest causal BPSK scan showed repeatable gains in this range. Two
    # independent validation packets still have to confirm every candidate.
    "BPSK": 5.0e-5,
}
_ADAPTATION_REQUIRED_CONFIRMATIONS = 2
# This is a shaped-LTF residual proxy, not the receiver's physical SNR. Keep
# only a catastrophic-input floor; candidate-vs-baseline loss is the main gate.
_ADAPTATION_MIN_LTF_SNR_DB = -6.0
_ADAPTATION_MAX_RELATIVE_PARAMETER_STEP = 0.25
_ADAPTATION_CRC_COOLDOWN_PACKETS = 5


def _adaptation_min_relative_improvement(modulation: str) -> float:
    return float(_ADAPTATION_MIN_RELATIVE_IMPROVEMENT_BY_MODULATION.get(
        str(modulation), _ADAPTATION_MIN_RELATIVE_IMPROVEMENT
    ))

# Original-CNN models are diagnostic checkpoint baselines. These Bayesian
# posterior fields must never participate in online BONG updates.
_ORIGINAL_POSTERIOR_FIELDS = (
    "mu", "psi_d", "psi_W", "mu0", "psi_d0", "psi_W0",
)

# Build LTF reference once at module level (64-element complex)
_LTF_REF_64 = np.zeros(64, dtype=np.complex128)
for _sc_idx, _symbol in LONG_FRAME_SYMBOLS.items():
    _LTF_REF_64[subcarrier_to_64[_sc_idx]] = complex(_symbol)


def _expand_ltf_constellation_cloud(
    ltf_input: np.ndarray,
    ltf_reference: np.ndarray,
    bits_per_symbol: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Translate measured BPSK LTF residuals around each compatible QAM point.

    The LTF provides only the sign of I. For visualization, each carrier is
    replicated over constellation points with the same I sign. Its measured
    Euclidean error from the known BPSK target supplies the Q-axis displacement,
    so the diagnostic shows a packet-dependent cloud instead of fixed labels.
    """
    bps = bits_per_symbol if bits_per_symbol in (1, 2, 4, 6) else 1
    ideal_iq = _build_constellation(bps)
    ideal = ideal_iq[:, 0] + 1j * ideal_iq[:, 1]
    observed = np.asarray(ltf_input, dtype=np.complex128).ravel()
    reference = np.asarray(ltf_reference, dtype=np.complex128).ravel()
    count = min(observed.size, reference.size)
    cloud: List[complex] = []
    sign_counts = {-1.0: 0, 1.0: 0}

    for carrier_index, (sample, target) in enumerate(
        zip(observed[:count], reference[:count])
    ):
        target_sign = 1.0 if target.real >= 0.0 else -1.0
        compatible = ideal[np.sign(ideal.real) == target_sign]
        center = compatible[sign_counts[target_sign] % len(compatible)]
        sign_counts[target_sign] += 1
        residual = sample - target
        distance = float(abs(residual))
        if abs(residual.imag) > 1e-12:
            q_sign = 1.0 if residual.imag >= 0.0 else -1.0
        else:
            q_sign = 1.0 if carrier_index % 2 == 0 else -1.0
        displacement = complex(float(residual.real), q_sign * distance)
        cloud.append(center + displacement)

    return np.asarray(cloud, dtype=np.complex128), ideal


@dataclass
class AiResult:
    """Result of AI processing on one raw packet."""
    ai_hard_bytes: List[int]     # one byte per subcarrier, n_bpsc bits LSB-first (matches coded_bit_truth format)
    encoding: int                # from L_SIG decode (0-7)
    frame_bytes: int             # PSDU size from L_SIG (for codebook identity)
    n_bpsc: int                  # bits per subcarrier
    n_data_symbols: int          # number of DATA OFDM symbols processed
    training_ms: float           # complete packet-LTF training task wall-clock
    inference_ms: float          # complete adaptive packet inference wall-clock
    # Selected comparison lane: frozen full CNN or online pilot-residual SGD
    # CNN. The legacy field name is retained in persisted metric schemas.
    original_cnn_hard_bytes: List[int]
    cnn_comparison_mode: str
    bong_lsig_identity: Optional[Tuple[int, int]] = None
    sgd_lsig_identity: Optional[Tuple[int, int]] = None
    bong_lsig_valid: Optional[bool] = None
    sgd_lsig_valid: Optional[bool] = None
    lsig_diagnostics: Optional[Dict[str, Any]] = None
    # Standalone LTF inverse before the current symbol's pilot update. This is
    # diagnostic evidence for separating LTF errors from pilot-tracking errors.
    ltf_only_hard_bytes: Optional[List[int]] = None
    ai_soft_bits: Optional[np.ndarray] = None
    original_cnn_soft_bits: Optional[np.ndarray] = None
    ltf_only_soft_bits: Optional[np.ndarray] = None
    # Same-symbol diagnostic decisions for several fractions of the trained
    # pilot phase. They share one CNN/BONG update and do not alter live output.
    pilot_phase_shadow_hard_bytes: Optional[Dict[str, List[int]]] = None
    # Per-DATA-symbol telemetry for the live confidence-shrunk pilot phase.
    pilot_phase_strengths: Optional[List[float]] = None
    pilot_phase_confidences: Optional[List[float]] = None
    pilot_residual_target_norms: Optional[List[float]] = None
    pilot_optimizer_learning: Optional[Dict[str, List[float]]] = None
    active_bong_weight_delta: Optional[Dict[str, Dict[str, float]]] = None
    # Matched BONG-versus-SGD diagnostics for every 4-us DATA symbol.  These
    # expose small analogue differences that BER/BLER can hide after slicing.
    bong_sgd_pre_slicer_rms_delta_per_symbol: Optional[List[float]] = None
    bong_sgd_pre_slicer_max_delta_per_symbol: Optional[List[float]] = None
    bong_sgd_hard_bit_disagreements_per_symbol: Optional[List[int]] = None
    bong_sgd_hard_bits_compared_per_symbol: Optional[List[int]] = None
    ltf_packet_local_16qam: bool = False
    ltf_inverse_residual_strength: Optional[float] = None
    ltf_inverse_residual_proposed_strength: Optional[float] = None
    ltf_inverse_residual_accepted: Optional[bool] = None
    ltf_inverse_base_validation_loss: Optional[float] = None
    ltf_inverse_candidate_validation_loss: Optional[float] = None
    ltf_inverse_validation_loss: Optional[float] = None
    # Degraded LS baseline (populated only when synthetic channel overlay is active)
    degraded_ls_hard_bytes: Optional[List[int]] = None
    channel_overlay_active: bool = False
    inference_model_update_index: int = 0
    inference_training_packet_id: Optional[int] = None

    pilot_lane_learning_ms: Optional[float] = None
    pilot_lane_inference_ms: Optional[float] = None
    pilot_lane_successful_updates: Optional[int] = None


@dataclass
class ClassicalResult:
    """Result of the fast classical baseline path (LS+ZF+hard-slice).

    Computed synchronously in the ZMQ ingestion thread on the same symbols
    the AI worker will later process.  This is deliberately a separate,
    lightweight code path from `AiResult` so the ingestion thread is not
    blocked by the ~30–100 ms BONG update.
    """
    classical_hard_bytes: List[int]
    encoding: int
    frame_bytes: int
    n_bpsc: int
    n_data_symbols: int
    snr_db: Optional[float]
    effective_snr_db: Optional[float]
    channel_overlay_active: bool
    channel_estimation_ms: Optional[float] = None
    equalization_ms: Optional[float] = None
    soft_bits: Optional[np.ndarray] = None
    pilot_gain_soft_bits: Optional[np.ndarray] = None


@dataclass(frozen=True)
class InferenceModelSnapshot:
    """Published model references captured before a packet can train."""

    generation: int
    model: BayesianOnlineModel
    models_by_modulation: Dict[str, BayesianOnlineModel]
    original_model: BayesianOnlineModel
    original_models_by_modulation: Dict[str, BayesianOnlineModel]
    published_update_index: int = 0
    training_packet_ids_by_modulation: Optional[Dict[str, int]] = None
    published_update_indices_by_modulation: Optional[Dict[str, int]] = None


@dataclass
class _PendingAdaptation:
    """Private BONG candidate awaiting independent future-packet LTFs."""

    model: BayesianOnlineModel
    base_model: BayesianOnlineModel
    trained_packet_id: Optional[int]
    confirmations: int = 0


class AiBridge:
    """
    Adapter between demo system raw packets and the AI equalizer model.

    Instantiated once per session. Processes raw post-FFT packets:
    LS-equalize, optionally BONG-train on LTF, infer on DATA symbols.
    """

    def __init__(
        self,
        checkpoint_path: Path,
        model_hparams: Optional[Dict[str, Any]] = None,
        bong_hparams: Optional[Dict[str, Any]] = None,
        modulation_profiles: Optional[Dict[str, ModulationProfile]] = None,
        checkpoint_paths_by_mod: Optional[Dict[str, Path]] = None,
        require_family_checkpoint: bool = False,
        model_key: Optional[str] = None,
        cnn_pilot_sgd_enabled: bool = False,
        equalizer_architecture: str = "legacy",
    ):
        """Initialize an AiBridge.

        Preferred construction path is ``AiBridge.from_model_entry(entry)``
        which wires up everything from an ``ai.common.model_store.ModelEntry``.

        This direct constructor is retained for two callers:
          * ``from_model_entry`` itself (which forwards everything through)
          * legacy tests that still instantiate ``AiBridge`` with a raw
            checkpoint path and optional ``bong_hparams`` dict.

        Args:
            checkpoint_path: Path to the weights-only ``live.npz`` file.
            model_hparams: Architecture hparams + ``bits_per_symbol``.  If
                ``None``, falls back to ``DEFAULT_MODEL_HPARAMS``.
            bong_hparams: Legacy-shape dict with ``alpha_per_mod`` and
                ``r_scale_per_mod``.  Ignored when ``modulation_profiles``
                is provided.
            modulation_profiles: New-style dict of
                ``{modulation_name: ModulationProfile}`` from the model
                store.  When supplied, takes precedence over
                ``bong_hparams``.
            model_key: Optional model identity string used in log output.
        """
        hparams = model_hparams or DEFAULT_MODEL_HPARAMS.copy()
        self._model = BayesianOnlineModel(
            architecture_id="bayesian_equalizer_symbol_logits_1d",
            model_hparams=hparams,
        )
        self._checkpoint_path = Path(checkpoint_path)
        self._checkpoint_paths_by_mod = {
            name: Path(path)
            for name, path in (checkpoint_paths_by_mod or {}).items()
        }
        self._require_family_checkpoint = bool(require_family_checkpoint)
        self._model_key = model_key
        self._cnn_pilot_sgd_enabled = bool(cnn_pilot_sgd_enabled)
        self._equalizer_architecture = str(equalizer_architecture).lower()
        if self._equalizer_architecture != "legacy":
            raise ValueError(f"Unknown equalizer architecture: {equalizer_architecture}")
        self._last_data_modulation: Optional[str] = None
        load_checkpoint(self._checkpoint_path, self._model)
        self._models_by_modulation: Dict[str, BayesianOnlineModel] = {}
        if self._checkpoint_paths_by_mod:
            for name, path in self._checkpoint_paths_by_mod.items():
                profile = (modulation_profiles or {}).get(name)
                family_hparams = dict(hparams)
                if profile is not None:
                    family_hparams["bits_per_symbol"] = profile.bits_per_symbol
                family_model = BayesianOnlineModel(
                    architecture_id="bayesian_equalizer_symbol_logits_1d",
                    model_hparams=family_hparams,
                )
                load_checkpoint(path, family_model)
                self._models_by_modulation[name] = family_model
        # Immutable checkpoint baselines provide a fair per-packet reference
        # for showing the value added by online BONG adaptation.
        self._original_model = copy.deepcopy(self._model)
        self._original_models_by_modulation = {
            name: copy.deepcopy(model)
            for name, model in self._models_by_modulation.items()
        }
        self._freeze_original_cnn_posteriors()
        # Adaptive BONG path: one tiny pilot-regression update before each
        # 4-us DATA symbol. The checkpoint CNN remains the frozen baseline.
        pilot_bong_optimizer = os.environ.get(
            "WIFI_PILOT_BONG_OPTIMIZER", "bong",
        ).strip().lower()
        packet_retention = float(os.environ.get(
            "WIFI_PILOT_BONG_PACKET_RETENTION", "0.10",
        ))
        pilot_residual_basis = os.environ.get(
            "WIFI_PILOT_RESIDUAL_BASIS", "linear_phase_real_nonlinear",
        ).strip().lower()
        pilot_model_class = (
            PilotConstellationResidual
            if pilot_residual_basis == "constellation_iq"
            else PilotRegressionBONG
        )
        pilot_kwargs = {
            "optimizer": pilot_bong_optimizer,
            "packet_retention": packet_retention,
            "bpsk_alpha": float(os.environ.get(
                "WIFI_PILOT_BONG_BPSK_ALPHA", "0.0005",
            )),
            "qpsk_alpha": float(os.environ.get(
                "WIFI_PILOT_BONG_QPSK_ALPHA", "0.0005",
            )),
            "qam16_alpha": float(os.environ.get(
                "WIFI_PILOT_BONG_QAM16_ALPHA", "0.10",
            )),
            "bpsk_residual_strength": float(os.environ.get(
                "WIFI_PILOT_BONG_BPSK_RESIDUAL_STRENGTH", "1.25",
            )),
            "bpsk_phase_mode": os.environ.get(
                "WIFI_PILOT_BPSK_PHASE_MODE", "direct",
            ),
            "qpsk_residual_strength": float(os.environ.get(
                "WIFI_PILOT_BONG_QPSK_RESIDUAL_STRENGTH", "1.25",
            )),
            "qam16_bong_phase_strength": float(os.environ.get(
                "WIFI_PILOT_BONG_QAM16_PHASE_STRENGTH", "0.50",
            )),
        }
        pilot_kwargs["qam16_bong_phase_adaptive_max_strength"] = float(
            os.environ.get(
                "WIFI_PILOT_BONG_QAM16_PHASE_ADAPTIVE_MAX_STRENGTH",
                str(pilot_kwargs["qam16_bong_phase_strength"]),
            )
        )
        if pilot_model_class is PilotRegressionBONG:
            pilot_kwargs["residual_basis"] = pilot_residual_basis
            pilot_kwargs["qpsk_phase_mode"] = os.environ.get("WIFI_PILOT_QPSK_PHASE_MODE", "legacy")
            pilot_kwargs["qam16_bong_pilot_mode"] = os.environ.get(
                "WIFI_PILOT_BONG_QAM16_PILOT_MODE",
                "direct_cpe_residual_slope",
            )
            pilot_kwargs["qpsk_causal_innovation"] = os.environ.get(
                "WIFI_PILOT_QPSK_CAUSAL_INNOVATION", "0",
            ).strip().lower() in {"1", "true", "yes", "on"}
        self._pilot_bong = pilot_model_class(**pilot_kwargs)
        waveform_mode = os.environ.get("WIFI_QAM16_DATA_HEAD", "retained")
        if waveform_mode not in {"retained", "waveform_v1", "waveform_v2_guarded", "waveform_v3_fast_guarded"}:
            raise ValueError("Unknown WIFI_QAM16_DATA_HEAD")
        self._waveform_receiver = None
        self._data_receiver_profile = os.environ.get("WIFI_DATA_RECEIVER_PROFILE", "six_tap_waveform")
        self._lsig_channel_estimator = os.environ.get("WIFI_PILOT_LSIG_CHANNEL_ESTIMATOR", "six_tap")
        if self._data_receiver_profile != "six_tap_waveform":
            raise ValueError("Unknown WIFI_DATA_RECEIVER_PROFILE")
        if self._lsig_channel_estimator != "six_tap":
            raise ValueError("Unknown WIFI_PILOT_LSIG_CHANNEL_ESTIMATOR")
        self._waveform_receivers = {}
        if waveform_mode in {"waveform_v1", "waveform_v2_guarded", "waveform_v3_fast_guarded"}:
            from ai.online.waveform_pilot import WaveformPilotReceiver
            self._waveform_receiver = WaveformPilotReceiver()
        if self._data_receiver_profile == "six_tap_waveform":
            from ai.online.waveform_pilot import WaveformPilotReceiver
            self._waveform_receivers = {bits: WaveformPilotReceiver(bits, short_delay=True)
                                        for bits in (1,2,4,6)}
            self._waveform_receiver = self._waveform_receivers[4]
        log.info(
            "Pilot residual optimizer=%s packet_retention=%.3f basis=%s "
            "alpha(BPSK/QPSK/16QAM)=%.4g/%.4g/%.4g "
            "PSK-strength(BPSK/QPSK)=%.3g/%.3g BPSK-phase=%s "
            "QAM16-phase=%.3g adaptive-max=%.3g pilot-mode=%s",
            pilot_bong_optimizer, packet_retention, pilot_residual_basis,
            pilot_kwargs["bpsk_alpha"], pilot_kwargs["qpsk_alpha"],
            pilot_kwargs["qam16_alpha"],
            pilot_kwargs["bpsk_residual_strength"],
            pilot_kwargs["qpsk_residual_strength"],
            pilot_kwargs["bpsk_phase_mode"],
            pilot_kwargs["qam16_bong_phase_strength"],
            pilot_kwargs["qam16_bong_phase_adaptive_max_strength"],
            pilot_kwargs.get("qam16_bong_pilot_mode", "constellation_iq"),
        )
        # SGD comparison shares architecture, pilot inputs, targets, and
        # train-before-apply order. Deployed correction strengths and the
        # 16-QAM phase gate also differ, so this is not optimizer-only.
        sgd_kwargs = {
            "optimizer": "sgd", "learning_rate": 0.01,
            "bpsk_phase_mode": pilot_kwargs["bpsk_phase_mode"],
        }
        if pilot_kwargs.get("qpsk_causal_innovation", False):
            # Match the deployed QPSK correction strength for this controlled
            # innovation-target ablation. Both lanes see the same four pilots.
            sgd_kwargs["qpsk_causal_innovation"] = True
            sgd_kwargs["qpsk_residual_strength"] = pilot_kwargs[
                "qpsk_residual_strength"
            ]
        if pilot_model_class is PilotRegressionBONG:
            sgd_kwargs["residual_basis"] = pilot_residual_basis
            sgd_kwargs["qpsk_phase_mode"] = pilot_kwargs["qpsk_phase_mode"]
        self._pilot_sgd = pilot_model_class(**sgd_kwargs)
        self._ltf_bong = LtfInverseBONG()
        self._ltf_bong_mode = os.environ.get("WIFI_LTF_BONG_MODE", "lean").strip().lower()
        if self._ltf_bong_mode != "lean":
            raise ValueError(f"Unsupported WIFI_LTF_BONG_MODE={self._ltf_bong_mode!r}")
        self._pilot_ltf_frontend = os.environ.get("WIFI_PILOT_LTF_FRONTEND", "lean")
        self._bpsk_data_frontend = os.environ.get("WIFI_BPSK_DATA_FRONTEND", "current")
        if self._bpsk_data_frontend not in {"current", "delay6"}:
            raise ValueError("Unsupported BPSK DATA frontend")
        if self._bpsk_data_frontend == "delay6" and (
                self._ltf_bong_mode != "lean" or self._pilot_ltf_frontend != "lean"):
            raise ValueError("BPSK delay6 requires the lean LTF frontend")
        self._lsig_decoder = os.environ.get("WIFI_PILOT_LSIG_DECODER", "weighted_soft")
        self._lsig_min_margin = float(os.environ.get("WIFI_PILOT_LSIG_MIN_MARGIN", "0.02"))
        if self._lsig_decoder != "weighted_soft":
            raise ValueError("Unsupported pilot L-SIG decoder")
        if self._lsig_decoder == "weighted_soft" and self._ltf_bong_mode != "lean":
            raise ValueError("weighted_soft requires the Lean packet-local LTF frontend")
        if (self._data_receiver_profile == "six_tap_waveform" or self._lsig_channel_estimator == "six_tap") and (
                self._ltf_bong_mode != "lean" or self._pilot_ltf_frontend != "lean"
                or self._lsig_decoder != "weighted_soft"):
            raise ValueError("Six-tap profile requires lean LTF and weighted-soft L-SIG")
        if not np.isfinite(self._lsig_min_margin) or not 0 <= self._lsig_min_margin <= 1:
            raise ValueError("Invalid pilot L-SIG minimum margin")
        if self._pilot_ltf_frontend != "lean":
            raise ValueError(f"Unsupported pilot LTF frontend: {self._pilot_ltf_frontend}")
        if self._pilot_ltf_frontend == "ls" and self._ltf_bong_mode != "lean":
            raise ValueError("The shared LS LTF ablation requires lean pilot architecture")
        # Held-out dedicated-chain replay selected a smaller QPSK LTF step:
        # alpha 0.01 versus the BPSK default 0.03. Keep a separate model so
        # modulation changes cannot mix posterior precision or weights.
        self._ltf_bong_qpsk = LtfInverseBONG(
            alpha=float(os.environ.get("WIFI_LTF_QPSK_ALPHA", "0.01")),
        )
        self._ltf_sgd = LtfInverseBONG(
            optimizer="sgd", learning_rate=0.01,
        )
        self._ltf_sgd_qpsk = LtfInverseBONG(
            optimizer="sgd", learning_rate=0.01,
        )
        # Dedicated packet-local branch selected only after L-SIG identifies
        # 16-QAM. The common L-SIG/BPSK/QPSK path above remains unchanged.
        self._ltf_bong_16qam = LtfInverseBONG(
            qam16_residual_strength=float(os.environ.get(
                "WIFI_LTF_16QAM_RESIDUAL_STRENGTH", "0.10",
            )),
            qam16_validation_tolerance=float(os.environ.get(
                "WIFI_LTF_16QAM_VALIDATION_TOLERANCE", "0.02",
            )),
            qam16_clean_snr_db=float(os.environ.get(
                "WIFI_LTF_16QAM_CLEAN_SNR_DB", "35.0",
            )),
        )
        self._ltf_sgd_16qam = LtfInverseBONG(
            optimizer="sgd", learning_rate=0.01,
            qam16_residual_strength=float(os.environ.get(
                "WIFI_LTF_16QAM_RESIDUAL_STRENGTH", "0.10",
            )),
            qam16_validation_tolerance=float(os.environ.get(
                "WIFI_LTF_16QAM_VALIDATION_TOLERANCE", "0.02",
            )),
            qam16_clean_snr_db=float(os.environ.get(
                "WIFI_LTF_16QAM_CLEAN_SNR_DB", "35.0",
            )),
        )
        self._model_publish_lock = threading.Lock()
        self._timing_lock = threading.Lock()
        self._training_updates_published = 0
        self._training_updates_rejected = 0
        self._last_training_rejection_reason: Optional[str] = None
        self._last_published_training_packet_by_modulation: Dict[str, int] = {}
        self._last_published_update_by_modulation: Dict[str, int] = {}
        self._pending_adaptations: Dict[str, _PendingAdaptation] = {}
        self._adaptation_cooldown_by_modulation: Dict[str, int] = {}
        self._adaptation_gate_generation = 0
        self._training_gate_evaluations = 0
        self._adaptation_gate_context_snr_db: Optional[float] = None
        self._adaptation_gate_context_scan_id: Optional[str] = None
        # Published objects are immutable after pointer-swap. Keep enough
        # versions to serve delayed/out-of-order inference without using a
        # model trained by that packet or a later packet.
        self._published_model_history_by_modulation: Dict[str, deque] = {
            name: deque([(None, 0, model)], maxlen=128)
            for name, model in self._models_by_modulation.items()
        }
        self._initial_model = copy.deepcopy(self._model)
        self._initial_models_by_modulation = {
            name: copy.deepcopy(model)
            for name, model in self._models_by_modulation.items()
        }
        self._model_generation = 0
        self._weight_heatmap_snapshot: Optional[Dict[str, Any]] = None
        self._constellation_heatmap_lock = threading.Lock()
        self._constellation_heatmap_frames: deque = deque(maxlen=5)
        self._constellation_heatmap_modulation: Optional[str] = None
        self._constellation_heatmap_color_mode: Optional[str] = None
        self._constellation_heatmap_snapshot: Optional[Dict[str, Any]] = None
        self._constellation_heatmap_frame_index = 0
        self._constellation_heatmap_last_publish_frame = 0
        self._constellation_heatmap_last_publish_perf: Optional[float] = None

        # Resolve per-modulation runtime profiles.
        #
        # Precedence:
        #   1. ``modulation_profiles`` — new model-store path.
        #   2. ``bong_hparams``         — legacy dict passed directly.
        #   3. BONGConfig() defaults    — safety net for tests.
        #
        # LTF signs are known BPSK for every packet. L-SIG selects the family,
        # modulation-shaped I/Q targets, and alpha/R used for the update.
        self._modulation_profiles: Dict[str, ModulationProfile] = {}
        if modulation_profiles is not None:
            self._modulation_profiles = dict(modulation_profiles)
            self._alpha_per_mod = {
                name: prof.alpha
                for name, prof in modulation_profiles.items()
            }
            self._r_scale_per_mod = {
                name: prof.r_scale
                for name, prof in modulation_profiles.items()
            }
            self._bong_hparams_source = "model_store"
        elif bong_hparams is not None:
            _defaults = BONGConfig()
            self._alpha_per_mod = dict(bong_hparams.get(
                "alpha_per_mod", _defaults.alpha_per_mod,
            ))
            self._r_scale_per_mod = dict(bong_hparams.get(
                "r_scale_per_mod", _defaults.r_scale_per_mod,
            ))
            self._bong_hparams_source = "legacy-bong_hparams"
        else:
            _defaults = BONGConfig()
            self._alpha_per_mod = dict(_defaults.alpha_per_mod)
            self._r_scale_per_mod = dict(_defaults.r_scale_per_mod)
            self._bong_hparams_source = "BONGConfig-defaults"

        # Timing accumulators (exponential moving average)
        # Per-packet timing
        self._last_training_ms: Optional[float] = None
        self._last_inference_ms: Optional[float] = None
        self._avg_training_ms: Optional[float] = None
        self._avg_inference_ms: Optional[float] = None
        # Per-frame timing (one packet-LTF training frame, inference / N DATA frames)
        self._last_training_per_frame_ms: Optional[float] = None
        self._last_inference_per_frame_ms: Optional[float] = None
        self._avg_training_per_frame_ms: Optional[float] = None
        self._avg_inference_per_frame_ms: Optional[float] = None
        self._ema_alpha = 0.1  # EMA smoothing factor

        # QA: timing sample buffers for percentile computation (HG-06, QM-09, QM-10)
        _TIMING_BUFFER_SIZE = 500
        self._inference_samples: deque = deque(maxlen=_TIMING_BUFFER_SIZE)
        self._training_samples: deque = deque(maxlen=_TIMING_BUFFER_SIZE)
        self._training_loss_series: deque = deque(maxlen=_TIMING_BUFFER_SIZE)
        self._standalone_bong_loss_index = 0
        self._adaptation_gate_series: deque = deque(maxlen=_TIMING_BUFFER_SIZE)
        self._training_stage_last_ms: Dict[str, float] = {}
        self._training_stage_ema_ms: Dict[str, float] = {}
        self._optimizer_timing: Dict[str, Optional[float]] = {
            key: None for key in (
                "bong_last_learning", "bong_avg_learning",
                "bong_last_inference", "bong_avg_inference",
                "cnn_last_learning", "cnn_avg_learning",
                "cnn_last_inference", "cnn_avg_inference",
                "ls_last_estimation", "ls_avg_estimation",
                "ls_last_inference", "ls_avg_inference",
            )
        }

        self._packets_processed = 0








        # Constellation buffer: ring buffer of recent packets for visualization.
        # Keyed by packet_id, stores raw/corrected/ai_eq/n_bpsc per packet.
        _CONSTELLATION_BUFFER_SIZE = 200
        self._constellation_buffer: OrderedDict[int, dict] = OrderedDict()
        self._constellation_buffer_max: int = _CONSTELLATION_BUFFER_SIZE
        # (Legacy _last_* pointers removed — all captures use ring buffer now)

        # Synthetic overlay state — each disruption is independently active
        # when its parameter is non-zero/non-None.
        self._overlay_alpha_pct: int = 0
        self._overlay_tau: int = 4
        self._overlay_H: Optional[np.ndarray] = None  # (64,) complex frequency response
        self._overlay_theta: float = 0.0  # reflection phase (radians), randomized on each config
        # Display response starts from configured multipath and is replaced by
        # a measured all-impairment response after each packet is degraded.
        self._overlay_response_db: List[float] = [0.0] * 48
        self._overlay_noise_snr_db: Optional[float] = None
        self._overlay_channel_profile: str = "off"
        self._overlay_channel_seed: int = 80211
        self._overlay_fading_mode: str = "static"
        self._overlay_coherence_packets: int = gui_channel.DEFAULT_CHANNEL_HOLD_PACKETS
        self._overlay_evolution_alpha: float = gui_channel.DEFAULT_CHANNEL_EVOLUTION_ALPHA
        self._overlay_fading_state = None
        self._overlay_channel_metadata: Dict[str, Any] = {}
        self._overlay_target_snr_db: Optional[float] = None
        self._overlay_noise_metadata: Dict[str, Any] = {}
        self._overlay_rng = np.random.default_rng(self._overlay_channel_seed)
        self._overlay_waveform_emulator_enabled: bool = False
        self._overlay_nonlinear_evm_pct: float = 0.0
        self._overlay_nonlinear_ampm_deg: float = 0.0
        self._overlay_nonlinear_memory_depth: int = 0
        self._overlay_interference_sir_db: Optional[float] = None
        self._overlay_interference_tone_offset_subcarriers: float = 7.25
        self._overlay_cfo: float = 0.0  # normalized residual CFO (Δf units)

        log.info(
            "AiBridge initialized: model=%s checkpoint=%s params=%d",
            self._model_key or "(direct)",
            self._checkpoint_path,
            self._model.total_params,
        )
        log.info(
            "AiBridge BONG hparams (%s): alpha_per_mod=%s r_scale_per_mod=%s",
            self._bong_hparams_source,
            self._alpha_per_mod,
            self._r_scale_per_mod,
        )

    @classmethod
    def from_model_entry(
        cls, entry: ModelEntry, *, cnn_pilot_sgd_enabled: bool = False,
        equalizer_architecture: str = "legacy",
    ) -> "AiBridge":
        """Construct an ``AiBridge`` from a model-store ``ModelEntry``.

        This is the **canonical** way to instantiate the bridge from the
        backend.  It resolves the architecture, weights path, and
        per-modulation profiles from the entry in a single call.

        The online BONG model is constructed with ``bits_per_symbol`` set
        to the first supported modulation's value (normally BPSK, n_bpsc=1).
        Per-packet inference then mutates ``self._model.bits_per_symbol``
        based on the L_SIG-decoded encoding of each arriving packet.
        """
        return cls(
            checkpoint_path=entry.live_checkpoint,
            model_hparams=entry.legacy_model_hparams(),
            modulation_profiles=entry.modulation_profiles,
            checkpoint_paths_by_mod={
                name: entry.checkpoint_for_modulation(name)
                for name in entry.deployed_modulations
            },
            require_family_checkpoint=entry.uses_split_checkpoints,
            model_key=entry.key,
            cnn_pilot_sgd_enabled=cnn_pilot_sgd_enabled,
            equalizer_architecture=equalizer_architecture,
        )

    # ------------------------------------------------------------------ #
    #  Shared packet receiver LS preprocessing
    # ------------------------------------------------------------------ #


    @staticmethod
    def _ls_equalize_for_bong_training(
        raw_symbols: List[np.ndarray],
    ) -> List[np.ndarray]:
        """Build BONG supervision from an independently equalized LTF."""
        return ls_baseline.ls_equalize_ltf_holdout_for_training(raw_symbols)

    @staticmethod
    def _normalize_ltf_amplitude(
        symbols: List[np.ndarray],
    ) -> Tuple[List[np.ndarray], float]:
        """Normalize using both repetitions within the packet's LTF field."""
        return ls_baseline.normalize_ltf_amplitude(
            symbols,
            target_rms=_LTF_TARGET_RMS,
            min_rms=_LTF_MIN_RMS,
        )

    @staticmethod
    def _ltf_validation_mse(
        model: BayesianOnlineModel,
        ltf_frames: List[np.ndarray],
        target_frames: Optional[List[np.ndarray]] = None,
    ) -> float:
        """Measure equalizer MSE against the candidate's training target."""
        frame_mse = []
        for index, frame in enumerate(ltf_frames[:2]):
            if target_frames is None:
                expected_64 = _LTF_REF_64
            else:
                expected_64 = np.asarray(target_frames[index])
            expected_52 = expected_64[AI_SEQ_MASK]
            expected = np.stack((expected_52.real, expected_52.imag))
            x_frame = model._extract_frame_to_52(frame)
            predicted = model._forward_equalizer(model.mu, x_frame)
            error = predicted - expected
            frame_mse.append(float(np.mean(error ** 2)))
        return float(np.mean(frame_mse))

    def _record_training_rejection(self, reason: str) -> None:
        with self._timing_lock:
            self._training_updates_rejected += 1
            self._last_training_rejection_reason = reason
            rejected = self._training_updates_rejected
        if rejected <= 3 or rejected % 20 == 0:
            log.warning("AI training update rejected #%d: %s", rejected, reason)

    @staticmethod
    def _candidate_rejection_reason(
        candidate: BayesianOnlineModel,
        base_model: BayesianOnlineModel,
    ) -> Optional[str]:
        """Return a posterior-safety rejection reason, or ``None``."""
        for name in ("mu", "psi_d", "psi_W"):
            value = np.asarray(getattr(candidate, name))
            if not np.all(np.isfinite(value)):
                return f"non_finite_{name}"
        if np.any(np.asarray(candidate.psi_d) <= 0.0):
            return "non_positive_psi_d"
        base_mu = np.asarray(base_model.mu)
        delta = np.asarray(candidate.mu) - base_mu
        relative_step = float(
            np.linalg.norm(delta) / max(np.linalg.norm(base_mu), 1.0e-12)
        )
        if relative_step > _ADAPTATION_MAX_RELATIVE_PARAMETER_STEP:
            return f"parameter_step:{relative_step:.6f}"
        return None

    def reset_adaptation_gate(self, reason: str = "runtime boundary") -> None:
        """Drop unpublished candidates so they cannot cross channel boundaries."""
        with self._model_publish_lock:
            pending_count = len(self._pending_adaptations)
            self._pending_adaptations.clear()
            self._adaptation_cooldown_by_modulation.clear()
            self._adaptation_gate_generation += 1
        if pending_count:
            log.info(
                "Cleared %d pending BONG candidate(s): %s",
                pending_count,
                reason,
            )

    def set_adaptation_context(
        self,
        target_snr_db: Optional[float] = None,
        scan_id: Optional[str] = None,
    ) -> None:
        """Tag subsequent gate decisions with their synthetic scan point."""
        with self._model_publish_lock:
            self._adaptation_gate_context_snr_db = (
                None if target_snr_db is None else float(target_snr_db)
            )
            self._adaptation_gate_context_scan_id = (
                None if scan_id is None else str(scan_id)
            )

    def reset_adaptation_to_checkpoint(
        self, reason: str = "synthetic scan start",
    ) -> None:
        """Atomically restore writable checkpoint models for an independent scan."""
        with self._model_publish_lock:
            self._model = copy.deepcopy(self._initial_model)
            self._models_by_modulation = {
                name: copy.deepcopy(model)
                for name, model in self._initial_models_by_modulation.items()
            }
            self._training_updates_published = 0
            self._training_updates_rejected = 0
            self._last_training_rejection_reason = None
            self._last_published_training_packet_by_modulation.clear()
            self._last_published_update_by_modulation.clear()
            self._pending_adaptations.clear()
            self._adaptation_cooldown_by_modulation.clear()
            self._adaptation_gate_generation += 1
            self._training_gate_evaluations = 0
            self._adaptation_gate_context_snr_db = None
            self._adaptation_gate_context_scan_id = None
            self._published_model_history_by_modulation = {
                name: deque([(None, 0, model)], maxlen=128)
                for name, model in self._models_by_modulation.items()
            }
            self._model_generation += 1
        with self._timing_lock:
            self._training_loss_series.clear()
            self._adaptation_gate_series.clear()
            optimizer_timing = getattr(self, "_optimizer_timing", None)
            if optimizer_timing is not None:
                for key in optimizer_timing:
                    optimizer_timing[key] = None
        # These synchronous networks live outside the legacy published
        # model dictionaries and need their own checkpoint reset.
        for network_name in (
            "_ltf_bong", "_ltf_bong_qpsk", "_ltf_bong_16qam",
            "_ltf_sgd", "_ltf_sgd_qpsk", "_ltf_sgd_16qam",
            "_pilot_bong", "_pilot_sgd", "_waveform_receiver",
        ):
            network = getattr(self, network_name, None)
            if network is not None:
                network.reset()
        for bits, network in getattr(self, "_waveform_receivers", {}).items():
            if bits != 4:
                network.reset()
        log.info("BONG adaptation reset to checkpoint: %s", reason)

    # ------------------------------------------------------------------ #
    #  Synthetic post-FFT channel overlay
    # ------------------------------------------------------------------ #

    def set_channel_overlay(
        self,
        alpha_pct: int = 0,
        tau: int = 4,
        noise_snr_db: Optional[float] = None,
        cfo: float = 0.0,
        channel_profile: str = "off",
        channel_seed: int = 80211,
        target_snr_db: Optional[float] = None,
        fading_mode: str = "static",
        coherence_packets: int = gui_channel.DEFAULT_CHANNEL_HOLD_PACKETS,
        channel_evolution_alpha: float = gui_channel.DEFAULT_CHANNEL_EVOLUTION_ALPHA,
        waveform_emulator_enabled: bool = False,
        nonlinear_evm_pct: float = 0.0,
        nonlinear_ampm_deg: float = 0.0,
        nonlinear_memory_depth: int = 0,
        interference_sir_db: Optional[float] = None,
        interference_tone_offset_subcarriers: float = 7.25,
    ) -> None:
        """Update synthetic overlay parameters.

        Each disruption is independently active based on its own value:
          - Multipath: active when alpha_pct > 0
          - Noise: active when noise_snr_db is not None
          - CFO/ICI: active when cfo != 0

        Args:
            alpha_pct: reflection amplitude 0-100, maps to 0.0-1.0.
            tau: reflection delay in FFT bins (2, 4, 6, or 8).
            noise_snr_db: AWGN SNR in dB, or None for no added noise.
            cfo: normalized residual CFO in subcarrier spacings (Δf units),
                 0.0 = no CFO, typical range 0.0–0.20.
        """
        profile = str(channel_profile or "off")
        mode = str(fading_mode or "static")
        if mode not in gui_channel.FADING_MODES:
            raise ValueError(f"unknown fading mode: {mode}")
        # Live/synthetic runtime channels evolve every packet. Keep the
        # argument for compatibility with recorded artifacts and older tools.
        coherence = 1
        evolution_alpha = float(channel_evolution_alpha)
        if not 0.0 <= evolution_alpha <= 1.0:
            raise ValueError("channel_evolution_alpha must be between 0 and 1")
        previous_channel_key = (
            getattr(self, "_overlay_alpha_pct", None),
            getattr(self, "_overlay_tau", None),
            getattr(self, "_overlay_channel_profile", None),
            getattr(self, "_overlay_channel_seed", None),
            getattr(self, "_overlay_fading_mode", None),
            getattr(self, "_overlay_coherence_packets", None),
            getattr(self, "_overlay_evolution_alpha", None),
        )
        channel_key = (
            int(alpha_pct), int(tau), profile, int(channel_seed), mode, coherence,
            evolution_alpha,
        )

        self._overlay_alpha_pct = int(alpha_pct)
        self._overlay_tau = int(tau)
        self._overlay_noise_snr_db = noise_snr_db
        self._overlay_cfo = cfo
        self._overlay_channel_profile = profile
        self._overlay_channel_seed = int(channel_seed)
        self._overlay_fading_mode = mode
        self._overlay_coherence_packets = coherence
        self._overlay_evolution_alpha = evolution_alpha
        self._overlay_target_snr_db = target_snr_db
        self._overlay_waveform_emulator_enabled = bool(waveform_emulator_enabled)
        self._overlay_nonlinear_evm_pct = max(0.0, float(nonlinear_evm_pct))
        self._overlay_nonlinear_ampm_deg = float(nonlinear_ampm_deg)
        self._overlay_nonlinear_memory_depth = max(0, int(nonlinear_memory_depth))
        self._overlay_interference_sir_db = (
            None if interference_sir_db is None else float(interference_sir_db)
        )
        self._overlay_interference_tone_offset_subcarriers = float(
            interference_tone_offset_subcarriers
        )
        self._overlay_noise_metadata = {}
        self._overlay_rng = np.random.default_rng(self._overlay_channel_seed)

        if self._overlay_channel_profile != "off":
            if previous_channel_key != channel_key or getattr(
                self, "_overlay_H", None,
            ) is None:
                if mode == "block_rayleigh":
                    self._overlay_fading_state, self._overlay_channel_metadata = (
                        gui_channel.build_indoor_block_fading_state(
                            self._overlay_channel_profile,
                            self._overlay_channel_seed,
                            coherence,
                            evolution_alpha=evolution_alpha,
                        )
                    )
                    self._overlay_H = self._overlay_fading_state.current_response()
                else:
                    self._overlay_fading_state = None
                    self._overlay_H, self._overlay_channel_metadata = (
                        gui_channel.build_indoor_channel_H(
                            self._overlay_channel_profile,
                            self._overlay_channel_seed,
                        )
                    )
            self._overlay_channel_metadata.update({
                "fading_mode": mode,
                "coherence_packets": coherence if mode == "block_rayleigh" else None,
                "packet_correlation": evolution_alpha if mode == "block_rayleigh" else 1.0,
                "channel_evolution_alpha": evolution_alpha if mode == "block_rayleigh" else None,
                "block_transition": (
                    f"H(t)={evolution_alpha:g}*H(t-1)+"
                    f"{1.0 - evolution_alpha:g}*H_innovation(t)"
                    if mode == "block_rayleigh" else None
                ),
            })
            if self._overlay_channel_profile in gui_channel.ENV_PROFILES:
                self._overlay_channel_metadata.update({
                    "packet_correlation": None, "channel_evolution_alpha": None,
                    "block_transition": "Bell-spectrum fading evaluated at physical packet timestamps; legacy alpha unused",
                })
            self._overlay_theta = 0.0
        elif alpha_pct > 0:
            self._overlay_fading_state = None
            # Draw the phase reproducibly from the configured seed so changing
            # AWGN during a sweep does not silently change the channel.
            # H[k] = 1 + alpha * exp(j*(theta - 2*pi*k*tau/N))
            H, theta = gui_channel.build_overlay_H(
                alpha_pct=alpha_pct,
                tau=tau,
                rng=self._overlay_rng,
            )
            self._overlay_H = H
            self._overlay_theta = theta
            self._overlay_channel_metadata = {
                "profile": "two_tap_stress",
                "profile_label": "Two-tap stress",
                "seed": self._overlay_channel_seed,
                "rms_delay_ns": None,
                "max_delay_ns": float(tau) * 50.0,
                "fading_mode": "static",
                "coherence_packets": None,
                "packet_correlation": 1.0,
            }
        else:
            self._overlay_fading_state = None
            self._overlay_H = None
            self._overlay_channel_metadata = {
                "profile": "off",
                "profile_label": "Off",
                "seed": self._overlay_channel_seed,
                "fading_mode": "static",
                "coherence_packets": None,
                "packet_correlation": 1.0,
            }

        self._update_overlay_response()

        theta_deg = np.degrees(self._overlay_theta) if alpha_pct > 0 else 0.0
        log.info(
            "Overlay: profile=%s seed=%d fading=%s coherence=%d "
            "evolution_alpha=%.2f multipath_alpha=%d "
            "tau=%d theta=%.1f deg noise_snr=%s target_snr=%s cfo=%.3f active=%s",
            self._overlay_channel_profile, self._overlay_channel_seed,
            self._overlay_fading_mode, self._overlay_coherence_packets,
            self._overlay_evolution_alpha, alpha_pct, tau, theta_deg,
            noise_snr_db, target_snr_db, cfo,
            self.overlay_active,
        )

    def _update_overlay_response(self) -> None:
        """Refresh the displayed response from the active packet channel."""
        if self._overlay_H is not None:
            H_52 = self._overlay_H[AI_SEQ_MASK]
            H_48 = H_52[data_idx_52]
            self._overlay_response_db = (
                20.0 * np.log10(np.maximum(np.abs(H_48), 1e-10))
            ).tolist()
        else:
            self._overlay_response_db = [0.0] * 48

    def restart_channel_trajectory(self) -> None:
        """Restart the configured seeded block-fading trajectory."""
        if (
            self._overlay_channel_profile == "off"
            or self._overlay_fading_mode != "block_rayleigh"
        ):
            return
        self._overlay_fading_state, self._overlay_channel_metadata = (
            gui_channel.build_indoor_block_fading_state(
                self._overlay_channel_profile,
                self._overlay_channel_seed,
                self._overlay_coherence_packets,
                evolution_alpha=self._overlay_evolution_alpha,
            )
        )
        self._overlay_H = self._overlay_fading_state.current_response()
        self._update_overlay_response()

    def restart_noise_trajectory(self, sequence: int = 0) -> None:
        """Select a deterministic AWGN stream without changing channel taps."""
        noise_seed = np.random.SeedSequence([
            int(self._overlay_channel_seed), int(sequence), 0xA17E,
        ])
        self._overlay_rng = np.random.default_rng(noise_seed)
        self._overlay_noise_packet_index = 0
        self._overlay_noise_metadata = {
            "noise_sequence": int(sequence),
            "noise_seed_strategy": "channel_seed_plus_scan_sequence",
        }

    @property
    def overlay_active(self) -> bool:
        """True when any synthetic overlay is modifying symbols."""
        return (self._overlay_H is not None
                or self._overlay_noise_snr_db is not None
                or getattr(self, "_overlay_target_snr_db", None) is not None
                or abs(self._overlay_cfo) > 0.0
                or (
                    getattr(self, "_overlay_waveform_emulator_enabled", False)
                    and (
                        getattr(self, "_overlay_nonlinear_evm_pct", 0.0) > 0.0
                        or abs(getattr(self, "_overlay_nonlinear_ampm_deg", 0.0)) > 0.0
                    )
                )
                or getattr(self, "_overlay_interference_sir_db", None) is not None)

    @property
    def overlay_response_db(self) -> List[float]:
        """Deterministic channel-filter response for 48 data subcarriers."""
        return self._overlay_response_db

    @property
    def overlay_parameters(self) -> Dict[str, Any]:
        """Return the exact parameters represented by the response bar."""
        return {
            "alpha_pct": self._overlay_alpha_pct,
            "tau": self._overlay_tau,
            "theta_deg": float(np.degrees(self._overlay_theta)),
            "noise_snr_db": self._overlay_noise_snr_db,
            "target_snr_db": self._overlay_target_snr_db,
            "cfo": self._overlay_cfo,
            "waveform_emulator_enabled": self._overlay_waveform_emulator_enabled,
            "nonlinear_evm_pct": self._overlay_nonlinear_evm_pct,
            "nonlinear_ampm_deg": self._overlay_nonlinear_ampm_deg,
            "nonlinear_memory_depth": self._overlay_nonlinear_memory_depth,
            "interference_sir_db": self._overlay_interference_sir_db,
            "interference_tone_offset_subcarriers": (
                self._overlay_interference_tone_offset_subcarriers
            ),
            **self._overlay_channel_metadata,
            **self._overlay_noise_metadata,
        }

    def prepare_channel_symbols(
        self, raw_symbols_64: List[np.ndarray],
    ) -> Tuple[List[np.ndarray], bool]:
        """Apply the current synthetic channel once for all receiver paths."""
        if any(np.asarray(symbol).shape!=(64,) for symbol in raw_symbols_64):raise ValueError('Shared host FFT shape mismatch')
        return list(raw_symbols_64),self.overlay_active


    def _prepare_packet_ltf_training_frame(
        self,
        degraded_symbols: List[np.ndarray],
        n_bpsc: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Shape one known BPSK LTF into the packet's DATA constellation."""
        if len(degraded_symbols) < 2:
            raise ValueError("The complete packet LTF field is required")
        packet_ltf = 0.5 * (
            np.asarray(degraded_symbols[0], dtype=np.complex128)
            + np.asarray(degraded_symbols[1], dtype=np.complex128)
        )
        active = np.where(np.abs(_LTF_REF_64) > 0.01)[0]
        shaped_active, ideal = _expand_ltf_constellation_cloud(
            packet_ltf[active], _LTF_REF_64[active], n_bpsc
        )
        target_signs = np.where(_LTF_REF_64[active].real >= 0.0, 1.0, -1.0)
        target_active = np.empty(active.size, dtype=np.complex128)
        sign_counts = {-1.0: 0, 1.0: 0}
        for index, target_sign in enumerate(target_signs):
            compatible = ideal[np.sign(ideal.real) == target_sign]
            target_active[index] = compatible[
                sign_counts[target_sign] % len(compatible)
            ]
            sign_counts[target_sign] += 1

        shaped_frame = packet_ltf.copy()
        shaped_frame[active] = shaped_active
        target_frame = np.zeros(64, dtype=np.complex128)
        target_frame[active] = target_active
        return shaped_frame, target_frame

    @property
    def frame_pipeline_snapshot(self) -> Dict[str, Any]:
        """Describe the matched direct-IQ CNN, not the inactive legacy model."""
        from cnn_live.architecture import describe
        modulation=str(self._last_data_modulation or "BPSK").upper()
        bits=6 if "64" in modulation else (4 if "16" in modulation else (2 if "QPSK" in modulation else 1))
        meta=describe(bits);psk=bits in (1,2);total=meta['inference_real_parameters']
        return dict(model_key="bong_baseline",parameters=total,
            pretrained_checkpoint_parameters=52,ltf_parameters=0,ltf_mode="lean",
            pilot_parameters=total,pilot_online_trainable_parameters=meta['adaptive_real_parameters'],
            **meta,
            ltf_architecture="Analytical two-LTF estimate; per carrier for QAM, six taps for PSK",
            pilot_architecture=("Complex Conv1D 1->2 k3; fixed modReLU thresholds; fixed depthwise k3; 6 complex residual coefficients" if psk else
                "Complex Conv1D 1->4 k3; modReLU; depthwise k3; LTF-anchored FFT features plus four polynomial features"),
            training_source="Four known pilots in each DATA OFDM symbol; no payload training labels",
            training_tensor=("Four complex pilot residuals; six complex output/poly coefficients; frozen thresholds" if psk else
                "Four complex pilot residuals; real Jacobian for output coefficients and four activation thresholds"),
            training_cadence=("One GD or BONG step per DATA OFDM symbol; PSK thresholds frozen" if psk else
                "One GD or BONG step per DATA OFDM symbol; threshold warmup 16 steps"),
            inference_source="Actual synchronized CP-removed IQ windows; no IFFT reconstruction",
            inference_averaging="Private optimizer state retained across packets until a generation reset",
            covariance=("Proper-complex Gaussian for PSK BONG; none tracked by GD; neither used in common demapper" if psk else
                "Full real Gaussian for QAM BONG; none tracked by GD; neither used in common demapper"),
            output="48 DATA carriers -> common gain-calibrated soft demapper -> native soft Viterbi")

    @property
    def pilot_bong_enabled(self) -> bool:
        return True


    # ------------------------------------------------------------------ #
    #  Residual CFO (ICI) overlay
    # ------------------------------------------------------------------ #


    @property
    def overlay_cfo(self) -> float:
        """Current normalized residual CFO value (Δf units)."""
        return self._overlay_cfo

    @staticmethod
    def _estimate_snr_db(raw_symbols: List[np.ndarray]) -> Optional[float]:
        """Corrected active-carrier Es/N0 from the common two-LTF powers."""
        if len(raw_symbols) < 2:
            return None
        from python_rx.snr_measurement import measure
        return measure(raw_symbols[:2])['active_esn0_db']

    @staticmethod
    def _estimate_effective_snr_db(
        degraded: List[np.ndarray],
    ) -> Optional[float]:
        """Corrected post-overlay two-LTF SNR, on the same scale as input SNR.

        Repeating distortion can cancel in the LTF difference; this is not a
        calibrated total-distortion SINR or payload EVM measurement.
        """
        if len(degraded) < 2:
            return None
        from python_rx.snr_measurement import measure
        return measure(degraded[:2])['active_esn0_db']

    def compute_classical_only(
        self,
        raw_symbols_64: List[np.ndarray],
        signal_identity: Optional[Tuple[int, int]] = None,
        channel_symbols_64: Optional[List[np.ndarray]] = None,
        channel_overlay_active: Optional[bool] = None,
    ) -> Optional[ClassicalResult]:
        """Fast classical baseline path — no BONG, no model inference.

        Runs two-LTF LS, three-bin frequency smoothing, scalar MMSE, weighted
        pilot phase correction and CSI-aware soft decisions. The CNN lanes
        retain their own analytical LTF estimators and matched residual paths.

        SNR is computed from the raw (pre-equalization) LTF pair so
        the value reflects what the radio actually saw, not a normalized
        equalized quantity.

        Returns None if the packet is too short or L-SIG decoding fails.
        """
        if len(raw_symbols_64) < 4:
            return None

        # SNR uses the raw LTF pair to reflect the
        # physical channel, matching the old legacy OFDM SNR tag.
        snr_db = self._estimate_snr_db(raw_symbols_64)

        # packet receiver's LS equalizer consumes the raw frame-equalizer input.
        if channel_symbols_64 is None:
            degraded, overlay_active = self.prepare_channel_symbols(
                raw_symbols_64
            )
        else:
            degraded = channel_symbols_64
            overlay_active = (
                self.overlay_active
                if channel_overlay_active is None
                else bool(channel_overlay_active)
            )

        # Effective SNR is meaningful only when a synthetic overlay is active.
        # damage.  None when no overlay is active.
        effective_snr_db: Optional[float] = None
        if overlay_active:
            effective_snr_db = self._estimate_effective_snr_db(degraded)

        lsig = (
            resolve_signal_identity(*signal_identity)
            if signal_identity is not None
            else decode_l_sig(raw_symbols_64[0], raw_symbols_64[1], raw_symbols_64[2])
        )
        if lsig is None:
            return None
        encoding, frame_bytes, expected_n_data = lsig
        n_bpsc = ENCODING_TO_NBPSC[encoding]

        ls_timing={}
        hard_bytes = self._ls_equalize_and_slice(
            degraded, n_bpsc, expected_n_data, timing=ls_timing,
        )
        if hard_bytes is None:
            return None

        with self._timing_lock:
            for stage,key in (("estimation","channel_estimation_ms"),("inference","equalization_ms")):
                value=ls_timing[key]/max(1,expected_n_data)
                self._optimizer_timing['ls_last_'+stage]=value
                avg_key='ls_avg_'+stage
                self._optimizer_timing[avg_key]=self._ema_update(self._optimizer_timing[avg_key],value)

        return ClassicalResult(
            classical_hard_bytes=hard_bytes,
            encoding=encoding,
            frame_bytes=frame_bytes,
            n_bpsc=n_bpsc,
            n_data_symbols=expected_n_data,
            snr_db=snr_db,
            effective_snr_db=effective_snr_db,
            channel_overlay_active=overlay_active,
            channel_estimation_ms=ls_timing['channel_estimation_ms'],
            equalization_ms=ls_timing['equalization_ms'],
            soft_bits=ls_timing.get('soft_bits'),
            pilot_gain_soft_bits=ls_timing.get('pilot_gain_soft_bits'),
        )

    def _ls_equalize_and_slice(
        self,
        degraded_symbols: List[np.ndarray],
        n_bpsc: int,
        expected_n_data: int,
        *, timing=None,
    ) -> Optional[List[int]]:
        """Compute legacy OFDM LS hard decisions from packet symbols.

        Uses the same fixed Y/H, LTF amplitude scale and float32 I/Q inputs
        as BONG and CNN. The LS slicer restores constellation units using
        that scale, just like the models' LS reference. Returns hard bytes
        in split_symbols format, or ``None`` for a short packet.
        """
        if len(degraded_symbols) < 4:
            return None
        started=time.perf_counter() if timing is not None else None
        kwargs={'timing':timing} if timing is not None else {}
        prepared, scale = ls_baseline.preprocess_packet_for_receivers(
            degraded_symbols, _LTF_TARGET_RMS, _LTF_MIN_RMS, **kwargs,
        )
        decisions=ls_baseline.slice_preprocessed_packet(
            prepared, n_bpsc, expected_n_data, scale,
        )
        if timing is not None and data_decoder_mode() == 'soft':
            data = np.asarray(prepared[3:3+expected_n_data], dtype=np.complex64)[:, AI_SEQ_MASK][:, data_idx_52] / scale
            if refinement_settings()['confidence']=='gain_noise':
                context=ls_confidence(degraded_symbols,n_bpsc=n_bpsc)
                tracker=timing.pop('_causal_phase_tracker',None)
                if tracker is not None:
                    context._causal_phase_tracker=tracker
                    timing['CPE_tracker']=dict(policy='causal_two_state_CPE_frequency_v1',measurements=len(tracker.cache))
                active=np.asarray(prepared[3:3+expected_n_data],dtype=np.complex64)[:,AI_SEQ_MASK]/scale
                timing['soft_bits']=np.asarray([soft_metrics(z,degraded_symbols[3+i],i+1,n_bpsc,context) for i,z in enumerate(active)],np.float32).ravel()
            else:timing['soft_bits'] = soft_demap(data, n_bpsc).astype(np.float32).ravel()
        if timing is not None:
            timing['equalization_ms']=max(0.,(time.perf_counter()-started)*1000.-timing['channel_estimation_ms'])
        return decisions

    # ------------------------------------------------------------------ #
    #  IEEE 802.11a standard hard-decision slicing
    # ------------------------------------------------------------------ #

    @staticmethod
    def _ieee_hard_slice(z_hat: np.ndarray, n_bpsc: int) -> List[int]:
        """Apply IEEE 802.11a standard hard-decision mapping.

        Thin wrapper around ``ai.common.ls_baseline.ieee_hard_slice`` so
        the runtime backend and offline LS BER share one implementation.

        Args:
            z_hat: CNN equalizer output [2, 52] (Re, Im for 52 subcarriers)
            n_bpsc: bits per subcarrier (1=BPSK, 2=QPSK, 4=16-QAM, 6=64-QAM)

        Returns:
            List of int, one byte per data subcarrier (48 per OFDM symbol).
        """
        return ls_baseline.ieee_hard_slice(z_hat, n_bpsc)

    # ------------------------------------------------------------------ #
    #  Main processing
    # ------------------------------------------------------------------ #

    def _freeze_original_cnn_posteriors(self) -> None:
        """Capture and protect the checkpoint-only Original CNN state."""
        models = [self._original_model]
        models.extend(self._original_models_by_modulation.values())
        self._original_posterior_state = {}
        for model in models:
            state: Dict[str, np.ndarray] = {}
            for field in _ORIGINAL_POSTERIOR_FIELDS:
                value = getattr(model, field, None)
                if value is None:
                    continue
                array = np.asarray(value)
                state[field] = array.copy()
                array.setflags(write=False)
            self._original_posterior_state[id(model)] = state

    def _verify_original_cnn_posterior(self, model: BayesianOnlineModel) -> None:
        """Fail closed if diagnostic inference ever changes baseline weights."""
        expected = self._original_posterior_state.get(id(model))
        if expected is None:
            raise RuntimeError("Original CNN has no immutable checkpoint state")
        changed = [
            field
            for field, baseline in expected.items()
            if not np.array_equal(np.asarray(getattr(model, field)), baseline)
        ]
        if not changed:
            return

        # Restore the checkpoint state before surfacing the programming error.
        for field, baseline in expected.items():
            restored = baseline.copy()
            restored.setflags(write=False)
            setattr(model, field, restored)
        raise RuntimeError(
            "Original CNN posterior was modified: " + ", ".join(changed)
        )


    def capture_inference_model_snapshot(
        self,
        packet_id: Optional[int] = None,
    ) -> InferenceModelSnapshot:
        """Capture the newest model that is causal for ``packet_id``."""
        with self._model_publish_lock:
            models_by_modulation = dict(self._models_by_modulation)
            training_packet_ids = dict(
                self._last_published_training_packet_by_modulation
            )
            update_indices = dict(self._last_published_update_by_modulation)

            if packet_id is not None:
                packet_id = int(packet_id)
                histories = getattr(
                    self, "_published_model_history_by_modulation", {},
                )
                initial_models = getattr(
                    self, "_initial_models_by_modulation", {},
                )
                for modulation, current_model in list(
                    models_by_modulation.items()
                ):
                    current_training_packet = training_packet_ids.get(modulation)
                    if (
                        current_training_packet is None
                        or current_training_packet < packet_id
                    ):
                        continue

                    selected = None
                    for version in reversed(histories.get(modulation, ())):
                        trained_by_packet, update_index, candidate_model = version
                        if (
                            trained_by_packet is None
                            or trained_by_packet < packet_id
                        ):
                            selected = version
                            break
                    if selected is None:
                        selected = (
                            None,
                            0,
                            initial_models.get(modulation, current_model),
                        )

                    trained_by_packet, update_index, selected_model = selected
                    models_by_modulation[modulation] = selected_model
                    update_indices[modulation] = int(update_index)
                    if trained_by_packet is None:
                        training_packet_ids.pop(modulation, None)
                    else:
                        training_packet_ids[modulation] = int(trained_by_packet)

            return InferenceModelSnapshot(
                generation=self._model_generation,
                model=self._model,
                models_by_modulation=models_by_modulation,
                original_model=self._original_model,
                original_models_by_modulation=dict(
                    self._original_models_by_modulation
                ),
                published_update_index=self._training_updates_published,
                training_packet_ids_by_modulation=training_packet_ids,
                published_update_indices_by_modulation=update_indices,
            )

    def _is_stale_training_packet(
        self,
        data_modulation: str,
        packet_id: int,
    ) -> bool:
        """Reject updates that would move a modulation's model backward in time."""
        with self._model_publish_lock:
            latest_packet_id = (
                self._last_published_training_packet_by_modulation.get(
                    data_modulation
                )
            )
        return (
            latest_packet_id is not None
            and int(packet_id) <= latest_packet_id
        )

    @_with_gc_paused
    def train_raw_packet(
        self,
        raw_symbols_64: List[np.ndarray],
        training_model: Any,
        expected_generation: Optional[int] = None,
        packet_id: Optional[int] = None,
        signal_identity: Optional[Tuple[int, int]] = None,
        channel_symbols_64: Optional[List[np.ndarray]] = None,
    ) -> Optional[float]:
        """Train privately and publish only after future-packet validation."""
        del training_model  # Candidates are cloned from the deployed model below.
        if len(raw_symbols_64) < 4:
            return None
        training_task_started = time.perf_counter()

        if channel_symbols_64 is None:
            channel_symbols, _overlay_active = self.prepare_channel_symbols(
                raw_symbols_64
            )
        else:
            channel_symbols = channel_symbols_64
        degraded = self._ls_equalize_for_bong_training(channel_symbols)
        degraded, _normalization_scale = self._normalize_ltf_amplitude(degraded)

        result = (
            resolve_signal_identity(*signal_identity)
            if signal_identity is not None
            else decode_l_sig(raw_symbols_64[0], raw_symbols_64[1], raw_symbols_64[2])
        )
        if result is None:
            return None
        encoding, _frame_bytes, _expected_n_data = result
        n_bpsc = ENCODING_TO_NBPSC[encoding]
        data_mod = _N_BPSC_TO_MOD_NAME.get(n_bpsc, "BPSK")
        self._last_data_modulation = data_mod
        if (
            packet_id is not None
            and self._is_stale_training_packet(data_mod, int(packet_id))
        ):
            with self._model_publish_lock:
                latest_packet_id = (
                    self._last_published_training_packet_by_modulation[data_mod]
                )
            log.warning(
                "Skipping stale BONG training packet %d for %s; "
                "latest published packet is %d",
                int(packet_id), data_mod, latest_packet_id,
            )
            return None
        ltf_alpha = self._alpha_per_mod.get(
            data_mod, self._alpha_per_mod["BPSK"])
        ltf_r_scale = self._r_scale_per_mod.get(
            data_mod, self._r_scale_per_mod["BPSK"])
        ltf_frame, ltf_target = self._prepare_packet_ltf_training_frame(
            degraded, n_bpsc
        )
        preprocessing_finished = time.perf_counter()
        before_validation_started = preprocessing_finished
        with self._model_publish_lock:
            if (
                expected_generation is not None
                and expected_generation != self._model_generation
            ):
                return None
            gate_generation = self._adaptation_gate_generation
            current_model = self._models_by_modulation.get(data_mod, self._model)
            original_model = self._original_models_by_modulation.get(
                data_mod, self._original_model
            )
            pending = self._pending_adaptations.get(data_mod)
            cooldown = self._adaptation_cooldown_by_modulation.get(data_mod, 0)

        expected_52 = ltf_target[AI_SEQ_MASK]
        observed_52 = ltf_frame[AI_SEQ_MASK]
        ls_error = np.stack((
            observed_52.real - expected_52.real,
            observed_52.imag - expected_52.imag,
        ))
        ls_mse = float(np.mean(ls_error ** 2))
        signal_power = float(np.mean(np.stack((
            expected_52.real, expected_52.imag,
        )) ** 2))
        ltf_snr_db = (
            float("inf") if ls_mse <= 0.0
            else 10.0 * np.log10(max(signal_power, 1.0e-12) / ls_mse)
        )

        candidate_mse = None
        cnn_mse = None
        current_mse = None
        keep_pending = False
        publish_pending = False
        if pending is not None:
            threshold = None
            rejection_reason = None
            pending_packet = pending.trained_packet_id
            if (
                packet_id is not None
                and pending_packet is not None
                and int(packet_id) <= int(pending_packet)
            ):
                return None
            try:
                candidate_mse = self._ltf_validation_mse(
                    pending.model, [ltf_frame], target_frames=[ltf_target]
                )
                current_mse = self._ltf_validation_mse(
                    current_model, [ltf_frame], target_frames=[ltf_target]
                )
                cnn_mse = self._ltf_validation_mse(
                    original_model, [ltf_frame], target_frames=[ltf_target]
                )
                safety_reason = self._candidate_rejection_reason(
                    pending.model, pending.base_model
                )
                minimum_improvement = _adaptation_min_relative_improvement(
                    data_mod
                )
                validation_baseline_mse = min(current_mse, cnn_mse)
                threshold = (
                    1.0 - minimum_improvement
                ) * validation_baseline_mse
                if safety_reason is not None:
                    rejection_reason = safety_reason
                elif not np.isfinite(ltf_snr_db) and ls_mse > 0.0:
                    rejection_reason = "non_finite_ltf_snr"
                elif ltf_snr_db < _ADAPTATION_MIN_LTF_SNR_DB:
                    rejection_reason = f"ltf_snr:{ltf_snr_db:.3f}"
                elif not np.isfinite(candidate_mse):
                    rejection_reason = "non_finite_validation_loss"
                elif candidate_mse > threshold:
                    rejection_reason = (
                        f"validation:{candidate_mse:.8f}>{threshold:.8f}"
                    )
                else:
                    rejection_reason = None
                    pending.confirmations += 1
                    publish_pending = (
                        pending.confirmations
                        >= _ADAPTATION_REQUIRED_CONFIRMATIONS
                    )
                    keep_pending = not publish_pending
                    log.info(
                        "BONG gate validation passed modulation=%s "
                        "candidate=%.8f current=%.8f cnn=%.8f "
                        "ltf_snr_proxy=%.2f confirmation=%d/%d",
                        data_mod,
                        candidate_mse,
                        current_mse,
                        cnn_mse,
                        ltf_snr_db,
                        pending.confirmations,
                        _ADAPTATION_REQUIRED_CONFIRMATIONS,
                    )
            except Exception as exc:
                rejection_reason = f"validation_exception:{type(exc).__name__}"
                log.exception("BONG candidate validation failed")

            with self._timing_lock:
                self._training_gate_evaluations += 1
                evaluation_index = self._training_gate_evaluations
            decision = (
                "rejected"
                if rejection_reason is not None
                else "published"
                if publish_pending
                else "confirmed"
            )
            self._record_adaptation_gate(
                evaluation_index=evaluation_index,
                packet_id=packet_id,
                trained_packet_id=pending.trained_packet_id,
                modulation=data_mod,
                candidate_mse=candidate_mse,
                current_mse=current_mse,
                cnn_mse=cnn_mse,
                ls_mse=ls_mse,
                threshold_mse=threshold,
                ltf_snr_db=ltf_snr_db,
                decision=decision,
                reason=rejection_reason,
                confirmations=pending.confirmations,
            )
            self._record_training_loss(
                evaluation_index,
                cnn_mse if cnn_mse is not None else float("nan"),
                candidate_mse if candidate_mse is not None else float("nan"),
                ls_mse,
                data_mod,
            )
            if rejection_reason is not None:
                self._record_training_rejection(rejection_reason)

        before_validation_finished = time.perf_counter()
        published_model = None
        update_index = self._training_updates_published
        publication_started = before_validation_finished
        if publish_pending:
            # The private candidate is no longer mutated after pointer-swap,
            # so publishing it directly avoids a redundant full model copy.
            published_model = pending.model
            with self._model_publish_lock:
                if gate_generation != self._adaptation_gate_generation:
                    return None
                if data_mod in self._models_by_modulation:
                    self._models_by_modulation[data_mod] = published_model
                else:
                    self._model = published_model
                self._training_updates_published += 1
                update_index = self._training_updates_published
                self._last_published_update_by_modulation[data_mod] = update_index
                trained_packet_id = pending.trained_packet_id
                if trained_packet_id is not None:
                    self._last_published_training_packet_by_modulation[data_mod] = int(
                        trained_packet_id
                    )
                history = self._published_model_history_by_modulation.setdefault(
                    data_mod, deque(maxlen=128)
                )
                if not history:
                    history.append((
                        self._last_published_training_packet_by_modulation.get(
                            data_mod
                        ),
                        self._last_published_update_by_modulation.get(data_mod, 0),
                        current_model,
                    ))
                history.append((trained_packet_id, update_index, published_model))
                self._pending_adaptations.pop(data_mod, None)
                self._last_training_rejection_reason = None
            current_model = published_model
            log.info(
                "Published gated BONG update=%d modulation=%s trained_by_pid=%s",
                update_index,
                data_mod,
                pending.trained_packet_id,
            )
        elif keep_pending:
            training_finished = time.perf_counter()
            training_ms = (training_finished - training_task_started) * 1000.0
            self._record_training_timing(training_ms)
            self._record_training_stage_timing(
                max(1, evaluation_index),
                {
                    "preprocessing": (preprocessing_finished - training_task_started) * 1000.0,
                    "before_validation": (before_validation_finished - before_validation_started) * 1000.0,
                    "bong_update": 0.0,
                    "jacobian": 0.0,
                    "posterior_update": 0.0,
                    "after_validation": 0.0,
                    "model_copy": 0.0,
                    "publication": 0.0,
                },
            )
            return training_ms
        else:
            with self._model_publish_lock:
                if gate_generation == self._adaptation_gate_generation:
                    self._pending_adaptations.pop(data_mod, None)

        if cooldown > 0:
            with self._model_publish_lock:
                self._adaptation_cooldown_by_modulation[data_mod] = cooldown - 1
            training_finished = time.perf_counter()
            training_ms = (training_finished - training_task_started) * 1000.0
            self._record_training_timing(training_ms)
            return training_ms

        # Train a fresh private candidate on this packet. Its first score can
        # only come from a later packet, never from this training observation.
        candidate = copy.deepcopy(current_model)
        candidate.bits_per_symbol = n_bpsc
        update_started = time.perf_counter()
        try:
            candidate.update_weights(
                frame=ltf_frame,
                ltf_iq_targets=ltf_target[AI_SEQ_MASK],
                alpha=ltf_alpha,
                R=ltf_r_scale,
                ltf_all_carriers=True,
            )
            update_metrics = candidate.get_last_update_metrics() or {}
            safety_reason = self._candidate_rejection_reason(
                candidate, current_model
            )
            if safety_reason is not None:
                self._record_training_rejection(safety_reason)
                return None
        except Exception as exc:
            self._record_training_rejection(
                f"update_exception:{type(exc).__name__}"
            )
            log.exception("AI training candidate update failed")
            return None
        update_finished = time.perf_counter()
        with self._model_publish_lock:
            if gate_generation != self._adaptation_gate_generation:
                return None
            self._pending_adaptations[data_mod] = _PendingAdaptation(
                model=candidate,
                base_model=current_model,
                trained_packet_id=int(packet_id) if packet_id is not None else None,
            )

        training_finished = time.perf_counter()
        training_ms = (training_finished - training_task_started) * 1000.0
        stage_ms = {
            "preprocessing": (
                preprocessing_finished - training_task_started
            ) * 1000.0,
            "before_validation": (
                before_validation_finished - before_validation_started
            ) * 1000.0,
            "bong_update": (update_finished - update_started) * 1000.0,
            "jacobian": float(update_metrics.get("jacobian_ms", 0.0)),
            "posterior_update": float(
                update_metrics.get("posterior_update_ms", 0.0)
            ),
            "after_validation": 0.0,
            "model_copy": 0.0,
            "publication": (training_finished - publication_started) * 1000.0,
        }
        self._record_training_stage_timing(max(1, update_index), stage_ms)
        self._record_training_timing(training_ms)
        return training_ms

    def _record_training_stage_timing(
        self, update_index: int, stage_ms: Dict[str, float],
    ) -> None:
        """Record per-stage last/EMA timing and periodically log the split."""
        with self._timing_lock:
            self._training_stage_last_ms = dict(stage_ms)
            for name, value in stage_ms.items():
                self._training_stage_ema_ms[name] = self._ema_update(
                    self._training_stage_ema_ms.get(name), value
                )
            ema_snapshot = dict(self._training_stage_ema_ms)
        if update_index <= 3 or update_index % 100 == 0:
            log.info(
                "BONG training stages update=%d last_ms=%s ema_ms=%s",
                update_index,
                {name: round(value, 3) for name, value in stage_ms.items()},
                {name: round(value, 3) for name, value in ema_snapshot.items()},
            )

    def _record_training_timing(self, training_ms: float) -> None:
        with self._timing_lock:
            self._last_training_ms = training_ms
            self._avg_training_ms = self._ema_update(
                self._avg_training_ms, training_ms)
            self._training_samples.append(training_ms)
            train_per_frame = training_ms
            self._last_training_per_frame_ms = train_per_frame
            self._avg_training_per_frame_ms = self._ema_update(
                self._avg_training_per_frame_ms, train_per_frame)

    def _record_pilot_training_timing(self, total_ms: float, frames: int) -> None:
        """Record the tiny BONG update cost per 4-us DATA symbol."""
        per_frame = total_ms / max(int(frames), 1)
        with self._timing_lock:
            self._last_training_ms = total_ms
            self._avg_training_ms = self._ema_update(self._avg_training_ms, total_ms)
            self._training_samples.append(per_frame)
            self._last_training_per_frame_ms = per_frame
            self._avg_training_per_frame_ms = self._ema_update(
                self._avg_training_per_frame_ms, per_frame,
            )

    def _record_optimizer_comparison_timing(
        self,
        *,
        bong_learning_ms: float,
        bong_inference_ms: float,
        cnn_learning_ms: float,
        cnn_inference_ms: float,
        bong_symbol_count: int,
        cnn_symbol_count: int,
    ) -> None:
        """Record optimizer-only wall time per processed 4-us symbol."""
        values = {
            "bong_learning": bong_learning_ms / max(1, bong_symbol_count),
            "bong_inference": bong_inference_ms / max(1, bong_symbol_count),
            "cnn_learning": cnn_learning_ms / max(1, cnn_symbol_count),
            "cnn_inference": cnn_inference_ms / max(1, cnn_symbol_count),
        }
        with self._timing_lock:
            for name, value in values.items():
                self._optimizer_timing[f"{name.split('_')[0]}_last_{name.split('_')[1]}"] = float(value)
                avg_key = f"{name.split('_')[0]}_avg_{name.split('_')[1]}"
                self._optimizer_timing[avg_key] = self._ema_update(
                    self._optimizer_timing[avg_key], float(value),
                )

    def _record_training_loss(
        self,
        update_index: int,
        before_mse: float,
        after_mse: float,
        ls_mse: float,
        modulation: str,
    ) -> None:
        """Record accepted modulation-shaped LTF losses for GUI telemetry."""
        with self._timing_lock:
            self._training_loss_series.append((
                int(update_index),
                float(before_mse),
                float(after_mse),
                float(ls_mse),
                str(modulation),
            ))

    def _record_standalone_bong_loss(
        self, model: LtfInverseBONG, modulation: str,
    ) -> None:
        """Publish the active synchronous LTF-BONG loss to the GUI series."""
        before = float(getattr(model, "last_loss_before", float("nan")))
        after = float(getattr(model, "last_loss_after", float("nan")))
        if not (np.isfinite(before) and np.isfinite(after)):
            return
        self._standalone_bong_loss_index += 1
        self._record_training_loss(
            self._standalone_bong_loss_index,
            before,
            after,
            float("nan"),
            modulation,
        )

    @staticmethod
    def _finite_float_or_none(value: Optional[float]) -> Optional[float]:
        if value is None or not np.isfinite(value):
            return None
        return float(value)

    def _record_adaptation_gate(
        self,
        evaluation_index: int,
        packet_id: Optional[int],
        trained_packet_id: Optional[int],
        modulation: str,
        candidate_mse: Optional[float],
        current_mse: Optional[float],
        cnn_mse: Optional[float],
        ls_mse: float,
        threshold_mse: Optional[float],
        ltf_snr_db: float,
        decision: str,
        reason: Optional[str],
        confirmations: int,
    ) -> None:
        """Persist enough detail to audit every causal gate decision."""
        relative_current = None
        if (
            candidate_mse is not None
            and current_mse is not None
            and np.isfinite(candidate_mse)
            and np.isfinite(current_mse)
            and current_mse > 0.0
        ):
            relative_current = (current_mse - candidate_mse) / current_mse
        relative_cnn = None
        if (
            candidate_mse is not None
            and cnn_mse is not None
            and np.isfinite(candidate_mse)
            and np.isfinite(cnn_mse)
            and cnn_mse > 0.0
        ):
            relative_cnn = (cnn_mse - candidate_mse) / cnn_mse
        with self._model_publish_lock:
            target_snr_db = self._adaptation_gate_context_snr_db
            scan_id = self._adaptation_gate_context_scan_id
        with self._timing_lock:
            self._adaptation_gate_series.append({
                "evaluation_index": int(evaluation_index),
                "packet_id": None if packet_id is None else int(packet_id),
                "trained_packet_id": (
                    None
                    if trained_packet_id is None
                    else int(trained_packet_id)
                ),
                "modulation": str(modulation),
                "target_snr_db": target_snr_db,
                "scan_id": scan_id,
                "candidate_mse": self._finite_float_or_none(candidate_mse),
                "current_bong_mse": self._finite_float_or_none(current_mse),
                "frozen_cnn_mse": self._finite_float_or_none(cnn_mse),
                "ls_mse": self._finite_float_or_none(ls_mse),
                "threshold_mse": self._finite_float_or_none(threshold_mse),
                "relative_improvement_vs_current": (
                    self._finite_float_or_none(relative_current)
                ),
                "relative_improvement_vs_cnn": (
                    self._finite_float_or_none(relative_cnn)
                ),
                "ltf_snr_proxy_db": self._finite_float_or_none(ltf_snr_db),
                "decision": str(decision),
                "reason": reason,
                "confirmations": int(confirmations),
                "required_confirmations": (
                    _ADAPTATION_REQUIRED_CONFIRMATIONS
                ),
            })



    def _equalize_pilot_ltf(self, packet, n_bpsc, *, observation=None):
        """Change only the LTF inverse; each pilot lane keeps its own updates."""
        if self._pilot_ltf_frontend == "ls":
            # Exactly the LS branch's two-LTF Y/H and deep-fade guard, before
            # per-symbol phase correction. No oracle DATA or fitted labels.
            return ls_baseline.ls_equalize_symbols_64(packet)
        return lean_ltf_equalize_packet(packet, n_bpsc, observation=observation)

    def process_raw_packet(
        self,
        raw_symbols_64: List[np.ndarray],
        skip_training: bool = False,
        packet_id: Optional[int] = None,
        signal_identity: Optional[Tuple[int, int]] = None,
        channel_symbols_64: Optional[List[np.ndarray]] = None,
        channel_overlay_active: Optional[bool] = None,
        model_snapshot: Optional[InferenceModelSnapshot] = None,
        truth_symbols: Optional[List[complex]] = None,
        online_adaptation_enabled: Optional[bool] = None,
        pilot_lane_output_buffer: Optional[np.ndarray] = None,
    ) -> Optional[AiResult]:
        """
        Process a raw post-FFT packet.

        Args:
            raw_symbols_64: list of (64,) complex FFT arrays. Entries 0-1 are
                the repetitions inside one LTF field, entry 2 is L-SIG, and
                entries 3+ are DATA.
            skip_training: if True, skip legacy background-model training.
                The standalone LTF and pilot BONG paths still update before
                equalizing the current packet/symbol.
            packet_id: optional packet identifier for constellation buffer lookup.
            model_snapshot: weights captured before this packet was submitted
                for training, enforcing causal use by later packets only.
            truth_symbols: exact transmitted DATA symbols for this packet.
                Used only to color the live constellation; inference never
                consumes this information.

        Returns:
            AiResult or None if packet is too short or L_SIG decode fails.
        """
        if len(raw_symbols_64) < 4:
            log.debug("AI: packet too short (%d symbols), skipping",
                      len(raw_symbols_64))
            return None

        inference_task_started = time.perf_counter()

        # --- 0. Shared classical Y/H preprocessing ---
        # Optional overlays precede LS just like impairments from the radio.
        if channel_symbols_64 is None:
            channel_symbols, overlay_active = self.prepare_channel_symbols(
                raw_symbols_64
            )
        else:
            channel_symbols = channel_symbols_64
            overlay_active = (
                self.overlay_active
                if channel_overlay_active is None
                else bool(channel_overlay_active)
            )
        # Existing optional equalizer gates were calibrated on the legacy
        # scale. Preserve their behavior; all reported/control SNR is corrected.
        from python_rx.snr_measurement import measure as measure_ltf
        packet_ltf_snr_db = measure_ltf(channel_symbols[:2])['legacy_repeated_ltf_db']

        corrected, normalization_scale = ls_baseline.preprocess_packet_for_receivers(
            channel_symbols, _LTF_TARGET_RMS, _LTF_MIN_RMS,
        )
        degraded = corrected
        known_n_bpsc = (
            ENCODING_TO_NBPSC.get(int(signal_identity[0]))
            if signal_identity is not None else None
        )
        known_16qam = known_n_bpsc == 4
        known_qpsk = known_n_bpsc == 2
        # Standalone BONG learns its channel inverse directly from this
        # packet's LTF. It never consumes the LS branch's Y/H output.
        if self._ltf_bong_mode == "lean":
            lean_started = time.perf_counter()
            # Observe the LTF once. All later L-SIG/DATA symbols use this
            # packet's cached inverse-equalized buffers, in both pilot lanes.
            packet_ltf_observation = observe_packet_ltf(channel_symbols)
            bong_symbols = self._equalize_pilot_ltf(
                channel_symbols, known_n_bpsc or 1,
                observation=packet_ltf_observation,
            )
            ltf_bong_update_ms = (time.perf_counter() - lean_started) * 1000.0
        elif known_16qam:
            bong_symbols, ltf_bong_update_ms = (
                self._ltf_bong_16qam.update_then_equalize_16qam(
                    channel_symbols, ltf_snr_db=packet_ltf_snr_db,
                )
            )
        elif known_qpsk:
            bong_symbols, ltf_bong_update_ms = (
                self._ltf_bong_qpsk.update_then_equalize(channel_symbols)
            )
        else:
            bong_symbols, ltf_bong_update_ms = (
                self._ltf_bong.update_then_equalize(channel_symbols)
            )
        bong_symbols, bong_normalization_scale = ls_baseline.normalize_ltf_amplitude(
            bong_symbols, _LTF_TARGET_RMS, _LTF_MIN_RMS,
        )
        sgd_symbols = None
        sgd_normalization_scale = None
        ltf_sgd_update_ms = 0.0
        if self._cnn_pilot_sgd_enabled:
            # In lean mode both pilot optimizers start from the exact same
            # packet-local LTF observation and amplitude scale. No SGD LTF
            # model is updated, and the read-only symbol buffers are shared.
            if self._ltf_bong_mode == "lean":
                sgd_symbols = bong_symbols
                sgd_normalization_scale = bong_normalization_scale
            elif known_16qam:
                sgd_symbols, ltf_sgd_update_ms = (
                    self._ltf_sgd_16qam.update_then_equalize_16qam(
                        channel_symbols, ltf_snr_db=packet_ltf_snr_db,
                    )
                )
            elif known_qpsk:
                sgd_symbols, ltf_sgd_update_ms = (
                    self._ltf_sgd_qpsk.update_then_equalize(channel_symbols)
                )
            else:
                sgd_symbols, ltf_sgd_update_ms = (
                    self._ltf_sgd.update_then_equalize(channel_symbols)
                )
            if self._ltf_bong_mode != "lean":
                sgd_symbols, sgd_normalization_scale = (
                    ls_baseline.normalize_ltf_amplitude(
                        sgd_symbols, _LTF_TARGET_RMS, _LTF_MIN_RMS,
                    )
                )
        # L-SIG is also a 4-us post-LTF OFDM symbol. Each pilot optimizer
        # updates at polarity zero and independently decodes its own header.
        # Reset temporal phase state so no prior packet can influence L-SIG.
        self._pilot_bong.start_packet(data_bits_per_symbol=known_n_bpsc)
        lsig_observation = (
            self._pilot_bong.prepare_observation(
                bong_symbols[2], 0, 1,
            )
            if isinstance(self._pilot_bong, PilotRegressionBONG)
            else None
        )
        bong_lsig = self._pilot_bong.update_then_equalize(
            bong_symbols[2], polarity_index=0,
            input_scale=bong_normalization_scale, bits_per_symbol=1,
            **(
                {"prepared_observation": lsig_observation}
                if lsig_observation is not None else {}
            ),
        )
        pilot_sig_update_ms = bong_lsig.update_ms
        pilot_bong_learning_ms = bong_lsig.training_ms
        pilot_bong_inference_ms = bong_lsig.inference_ms
        cnn_comparison_learning_ms = ltf_sgd_update_ms
        cnn_comparison_inference_ms = 0.0
        if self._cnn_pilot_sgd_enabled:
            assert sgd_symbols is not None
            assert sgd_normalization_scale is not None
            self._pilot_sgd.start_packet(
                data_bits_per_symbol=known_n_bpsc
                if getattr(self._pilot_sgd, "qpsk_causal_innovation", False)
                else None
            )
            sgd_lsig_observation = (
                self._pilot_sgd.prepare_observation(
                    sgd_symbols[2], 0, 1,
                )
                if isinstance(self._pilot_sgd, PilotRegressionBONG)
                else None
            )
            sgd_lsig = self._pilot_sgd.update_then_equalize(
                sgd_symbols[2], polarity_index=0,
                input_scale=sgd_normalization_scale, bits_per_symbol=1,
                **(
                    {"prepared_observation": sgd_lsig_observation}
                    if sgd_lsig_observation is not None else {}
                ),
            )
            cnn_comparison_learning_ms += sgd_lsig.training_ms
            cnn_comparison_inference_ms += sgd_lsig.inference_ms

        if self._packets_processed == 0:
            ltf_amp = np.abs(raw_symbols_64[0][AI_SEQ_MASK]).mean()
            log.info(
                "AI: first packet LTF amplitude %.4f normalization_scale %.4f",
                ltf_amp, normalization_scale)

        # A trusted frame-equalizer header supplies only the common DATA
        # layout. It does not make a failed BONG or SGD header successful.
        lsig_diagnostics = None
        header_six_tap_channel = None
        if self._lsig_decoder == "weighted_soft":
            header_channel = (
                ls_baseline.ls_estimate_H(*channel_symbols[:2])[AI_SEQ_MASK]
                if self._pilot_ltf_frontend == "ls" else
                lean_ltf_estimate_channel(packet_ltf_observation, known_n_bpsc or 1)
            )
            if self._lsig_channel_estimator == "six_tap":
                six_tap_started = time.perf_counter()
                header_six_tap_channel = project_bpsk_short_delay(packet_ltf_observation)
                header_channel = header_six_tap_channel
                ltf_bong_update_ms += (time.perf_counter()-six_tap_started)*1000.
            bong_header, diagnostic = decode_weighted_header(channel_symbols[:3], header_channel)
            lsig_diagnostics = {"bong": diagnostic}
            sgd_header = None
            if self._cnn_pilot_sgd_enabled:
                sgd_header, diagnostic = decode_weighted_header(channel_symbols[:3], header_channel)
                lsig_diagnostics["sgd"] = diagnostic
        elif self._lsig_decoder == "dual_likelihood":
            bong_header, bong_header_diagnostic = select_lsig_header(
                channel_symbols[:3], bong_lsig.equalized_52, self._lsig_min_margin,
            )
            lsig_diagnostics = {"bong": bong_header_diagnostic}
            sgd_header = None
            if self._cnn_pilot_sgd_enabled:
                sgd_header, sgd_header_diagnostic = select_lsig_header(
                    channel_symbols[:3], sgd_lsig.equalized_52, self._lsig_min_margin,
                )
                lsig_diagnostics["sgd"] = sgd_header_diagnostic
        else:
            bong_header = decode_equalized_l_sig_52(bong_lsig.equalized_52)
            sgd_header = (
                decode_equalized_l_sig_52(sgd_lsig.equalized_52)
                if self._cnn_pilot_sgd_enabled else None
            )
        if self._lsig_channel_estimator == "six_tap" and lsig_diagnostics is not None:
            for diagnostic in lsig_diagnostics.values():
                diagnostic["channel_source"] = "six_tap_ltf"
        if signal_identity is not None:
            result = resolve_signal_identity(*signal_identity)
        else:
            available_headers = (bong_header, sgd_header)
            result = next((header for header in available_headers
                           if header is not None and
                           len(channel_symbols) >= 3 + header[2]), None)
        if result is None:
            log.debug("AI: L_SIG decode failed for packet with %d symbols",
                      len(raw_symbols_64))
            return None

        bong_lsig_valid = (
            bong_header is not None and bong_header[:2] == result[:2]
        )
        sgd_lsig_valid = (
            sgd_header is not None and sgd_header[:2] == result[:2]
        ) if self._cnn_pilot_sgd_enabled else None
        if lsig_diagnostics is not None and (
            not bong_lsig_valid or sgd_lsig_valid is False
            or any(d.get("decision") not in ("agree", "valid") for d in lsig_diagnostics.values())
        ):
            header_iq = np.asarray(channel_symbols[:3])
            lsig_diagnostics["post_overlay_header_iq"] = np.stack(
                (header_iq.real, header_iq.imag), axis=-1,
            ).tolist()

        encoding, frame_bytes, expected_n_data = result
        n_bpsc = ENCODING_TO_NBPSC[encoding]
        data_mod = _N_BPSC_TO_MOD_NAME.get(n_bpsc, "BPSK")
        self._last_data_modulation = data_mod
        if n_bpsc == 4 and not known_16qam:
            if self._ltf_bong_mode == "lean":
                lean_started = time.perf_counter()
                bong_symbols = self._equalize_pilot_ltf(
                    channel_symbols, n_bpsc, observation=packet_ltf_observation,
                )
                packet_local_ltf_ms = (time.perf_counter() - lean_started) * 1000.0
            else:
                bong_symbols, packet_local_ltf_ms = (
                    self._ltf_bong_16qam.update_then_equalize_16qam(
                        channel_symbols, ltf_snr_db=packet_ltf_snr_db,
                    )
                )
            ltf_bong_update_ms += packet_local_ltf_ms
            bong_symbols, bong_normalization_scale = (
                ls_baseline.normalize_ltf_amplitude(
                    bong_symbols, _LTF_TARGET_RMS, _LTF_MIN_RMS,
                )
            )
            if self._cnn_pilot_sgd_enabled:
                if self._ltf_bong_mode == "lean":
                    sgd_symbols = bong_symbols
                    sgd_normalization_scale = bong_normalization_scale
                else:
                    sgd_symbols, packet_local_sgd_ltf_ms = (
                        self._ltf_sgd_16qam.update_then_equalize_16qam(
                            channel_symbols, ltf_snr_db=packet_ltf_snr_db,
                        )
                    )
                    cnn_comparison_learning_ms += packet_local_sgd_ltf_ms
                    sgd_symbols, sgd_normalization_scale = (
                        ls_baseline.normalize_ltf_amplitude(
                            sgd_symbols, _LTF_TARGET_RMS, _LTF_MIN_RMS,
                        )
                    )
        elif n_bpsc == 2 and not known_qpsk:
            if self._ltf_bong_mode == "lean":
                lean_started = time.perf_counter()
                bong_symbols = self._equalize_pilot_ltf(
                    channel_symbols, n_bpsc, observation=packet_ltf_observation,
                )
                qpsk_ltf_ms = (time.perf_counter() - lean_started) * 1000.0
            else:
                bong_symbols, qpsk_ltf_ms = (
                    self._ltf_bong_qpsk.update_then_equalize(channel_symbols)
                )
            ltf_bong_update_ms += qpsk_ltf_ms
            bong_symbols, bong_normalization_scale = (
                ls_baseline.normalize_ltf_amplitude(
                    bong_symbols, _LTF_TARGET_RMS, _LTF_MIN_RMS,
                )
            )
            if self._cnn_pilot_sgd_enabled:
                if self._ltf_bong_mode == "lean":
                    sgd_symbols = bong_symbols
                    sgd_normalization_scale = bong_normalization_scale
                else:
                    sgd_symbols, qpsk_sgd_ltf_ms = (
                        self._ltf_sgd_qpsk.update_then_equalize(channel_symbols)
                    )
                    cnn_comparison_learning_ms += qpsk_sgd_ltf_ms
                    sgd_symbols, sgd_normalization_scale = (
                        ls_baseline.normalize_ltf_amplitude(
                            sgd_symbols, _LTF_TARGET_RMS, _LTF_MIN_RMS,
                        )
                    )
        # DATA-only experiment: header decisions above retain their original
        # inverse, likelihoods and model updates. Both adaptive DATA lanes use
        # the same projected LTF. Retain the original positive amplitude scale
        # and LTF/header buffers, including for future packet-state behavior.
        if (n_bpsc == 1 and getattr(self, "_bpsk_data_frontend", "current") == "delay6"
                and self._data_receiver_profile == "legacy"):
            data_started = time.perf_counter()
            projected = lean_ltf_equalize_packet(
                channel_symbols, 1, observation=packet_ltf_observation,
                channel_estimate=project_bpsk_short_delay(packet_ltf_observation),
            )
            bong_symbols = [*bong_symbols[:3], *[
                symbol * bong_normalization_scale for symbol in projected[3:]
            ]]
            ltf_bong_update_ms += (time.perf_counter() - data_started) * 1000.
            if self._cnn_pilot_sgd_enabled:
                sgd_symbols = bong_symbols
                sgd_normalization_scale = bong_normalization_scale
        active_ltf_bong = (
            self._ltf_bong_16qam if n_bpsc == 4
            else self._ltf_bong_qpsk if n_bpsc == 2
            else self._ltf_bong
        )
        if self._ltf_bong_mode != "lean":
            self._record_standalone_bong_loss(active_ltf_bong, data_mod)
        available_models = (
            model_snapshot.models_by_modulation
            if model_snapshot is not None
            else self._models_by_modulation
        )
        if self._require_family_checkpoint and data_mod not in available_models:
            log.warning(
                "AI skipped: model=%s has no deployed %s family checkpoint",
                self._model_key,
                data_mod,
            )
            return None
        if model_snapshot is not None:
            model = model_snapshot.models_by_modulation.get(
                data_mod, model_snapshot.model
            )
            original_model = model_snapshot.original_models_by_modulation.get(
                data_mod, model_snapshot.original_model
            )
            update_indices = (
                model_snapshot.published_update_indices_by_modulation or {}
            )
            inference_model_update_index = update_indices.get(data_mod, 0)
            training_packet_ids = (
                model_snapshot.training_packet_ids_by_modulation or {}
            )
            inference_training_packet_id = training_packet_ids.get(data_mod)
        else:
            with self._model_publish_lock:
                model = self._models_by_modulation.get(data_mod, self._model)
                original_model = self._original_models_by_modulation.get(
                    data_mod, self._original_model
                )
                inference_model_update_index = (
                    self._last_published_update_by_modulation.get(data_mod, 0)
                )
                inference_training_packet_id = (
                    self._last_published_training_packet_by_modulation.get(
                        data_mod
                    )
                )
        if (
            packet_id is not None
            and inference_training_packet_id is not None
            and inference_training_packet_id >= int(packet_id)
        ):
            raise RuntimeError(
                "Causal BONG violation: packet "
                f"{packet_id} selected weights trained by packet "
                f"{inference_training_packet_id}"
            )
        if n_bpsc == 6 and (self._data_receiver_profile != "six_tap_waveform" or not self.pilot_bong_enabled):
            raise ValueError("64QAM trial requires six_tap_waveform; no trained 64QAM CNN is deployed")
        model.bits_per_symbol = n_bpsc
        original_model.bits_per_symbol = n_bpsc

        # --- 2. Legacy adaptive-model timing bracket ---
        # The standalone LTF update already ran above because its output is
        # this BONG branch's channel inverse. The older LS-assisted update is
        # unreachable while pilot_bong_enabled is true.
        gc.disable()
        try:
            t_train_start = time.perf_counter()

            if not skip_training and not self.pilot_bong_enabled:
                # Key the per-mod hyperparameters on the packet's DATA
                # modulation (from L_SIG), not on LTF being BPSK. The CNN is
                # being adapted to equalize a channel for the upcoming DATA
                # frames, so a QPSK packet trains the LTF step with the QPSK
                # α/R, a 16QAM packet uses the 16QAM α/R, etc.
                ltf_alpha = self._alpha_per_mod.get(
                    data_mod, self._alpha_per_mod["BPSK"]
                )
                ltf_r_scale = self._r_scale_per_mod.get(
                    data_mod, self._r_scale_per_mod["BPSK"]
                )
                training_degraded = self._ls_equalize_for_bong_training(
                    channel_symbols
                )
                training_degraded, _ = self._normalize_ltf_amplitude(
                    training_degraded
                )
                ltf_frame, ltf_target = (
                    self._prepare_packet_ltf_training_frame(
                        training_degraded, n_bpsc
                    )
                )
                model.update_weights(
                    frame=ltf_frame,
                    ltf_iq_targets=ltf_target[AI_SEQ_MASK],
                    alpha=ltf_alpha, R=ltf_r_scale,
                    ltf_all_carriers=True,
                )

            t_train_end = time.perf_counter()
            training_ms = (
                (t_train_end - t_train_start) * 1000.0
                + (ltf_bong_update_ms if self._ltf_bong_mode == "cnn" else 0.0)
            )
        finally:
            gc.enable()

        # --- 3. DATA inference via equalizers + IEEE hard slicer ---
        # ``corrected`` is the output of the exact same
        # preprocess_packet_for_receivers() operation used by classical LS:
        # fixed packet-LTF Y/H, direct four-pilot CPE correction on every
        # 4-us symbol, then the packet LTF amplitude scale.  Keep the CNN
        # source named explicitly so a future path cannot accidentally feed
        # it raw or merely Y/H-equalized DATA symbols.
        cnn_data_symbols = corrected[3:3 + expected_n_data]
        n_data = len(cnn_data_symbols)
        waveform = getattr(self, "_waveform_receiver", None) if n_bpsc == 4 else None
        if self._data_receiver_profile == "six_tap_waveform":
            waveform = self._waveform_receivers.get(n_bpsc)
        if waveform is not None:
            if self._ltf_bong_mode != "lean" or self._pilot_ltf_frontend != "lean":
                raise ValueError("waveform_v3_fast_guarded requires the Lean LTF frontend")
            frontend_started = time.perf_counter()
            if self._data_receiver_profile == "six_tap_waveform":
                data_ltf_channel = header_six_tap_channel
                taps = data_channel_taps(n_bpsc)
                if taps == 0:
                    data_ltf_channel = .5*(packet_ltf_observation.h0+packet_ltf_observation.h1)
                elif taps != 6:
                    data_ltf_channel = project_bpsk_short_delay(packet_ltf_observation, n_taps=taps)
                waveform.start_packet(channel_symbols, observation=packet_ltf_observation,
                                      channel_estimate=data_ltf_channel,
                                      optimizers=('bong','sgd') if self._cnn_pilot_sgd_enabled else (self._pilot_bong.optimizer,))
            else:
                waveform.start_packet(channel_symbols,
                    optimizers=('bong','sgd') if self._cnn_pilot_sgd_enabled else (self._pilot_bong.optimizer,))
            pilot_bong_learning_ms += (time.perf_counter()-frontend_started)*1000

        gc.disable()
        try:
            all_hard_bytes: List[int] = []
            use_soft = data_decoder_mode() == 'soft'
            ai_soft, sgd_soft, ltf_soft = [], [], []
            confidence_context=(DataConfidence(channel_symbols[:2],waveform.frontend.channel,waveform.frontend.inverse,projection_taps=waveform.data_taps,n_bpsc=n_bpsc)
                if use_soft and waveform is not None and ((n_bpsc==6 and refinement_settings()['confidence']=='gain_noise')
                    or (n_bpsc==4 and bong16_options()['likelihood'])) else None)
            ltf_only_hard_bytes: List[int] = []
            shadow_strengths = (
                _PILOT_PHASE_SHADOW_STRENGTHS
                if n_bpsc == 4 and waveform is None and getattr(self, "_pilot_comparison_diagnostics", True)
                else ()
            )
            pilot_phase_shadow_hard_bytes = {
                f"{strength:.2f}": []
                for strength in shadow_strengths
            }
            pilot_phase_strengths: List[float] = []
            pilot_phase_confidences: List[float] = []
            pilot_residual_target_norms: List[float] = []
            pilot_optimizer_learning: Dict[str, List[float]] = {
                f"{optimizer}_{metric}": []
                for optimizer in ("bong", "sgd")
                for metric in (
                    "loss_before", "loss_after",
                    "prediction_norm_before", "prediction_norm_after",
                    "step_accepted", "posterior_reliability",
                    "nonlinear_loss_before", "nonlinear_loss_after",
                    "nonlinear_reliability", "nonlinear_decisions_used",
                )
            }
            bong_sgd_pre_slicer_rms_delta_per_symbol: List[float] = []
            bong_sgd_pre_slicer_max_delta_per_symbol: List[float] = []
            bong_sgd_hard_bit_disagreements_per_symbol: List[int] = []
            bong_sgd_hard_bits_compared_per_symbol: List[int] = []
            ai_eq_buf: List[np.ndarray] = []
            original_cnn_hard_bytes: List[int] = []
            pilot_update_ms = pilot_sig_update_ms
            for frame_index, _sym in enumerate(cnn_data_symbols):
                # Train on this 4-us symbol's four known pilots first, then
                # apply the updated [CPE, SCO] regression to its 48 DATA bins.
                if waveform is not None:
                    pilot_result = waveform.update_then_equalize(
                        channel_symbols[3 + frame_index], frame_index + 1, self._pilot_bong.optimizer,
                    )
                else:
                    pilot_observation = (
                        self._pilot_bong.prepare_observation(
                            bong_symbols[3 + frame_index], frame_index + 1,
                            n_bpsc,
                        )
                        if (isinstance(self._pilot_bong, PilotRegressionBONG)
                            and not (n_bpsc == 2 and self._pilot_bong.qpsk_phase_mode == "direct_cpe"))
                        else None
                    )
                    pilot_result = self._pilot_bong.update_then_equalize(
                        bong_symbols[3 + frame_index],
                        polarity_index=frame_index + 1,
                        input_scale=bong_normalization_scale,
                        bits_per_symbol=n_bpsc,
                        packet_ltf_snr_db=packet_ltf_snr_db,
                        **(
                            {"prepared_observation": pilot_observation}
                            if pilot_observation is not None else {}
                        ),
                    )
                if waveform is not None:
                    self._pilot_bong.successful_update_count += int(pilot_result.optimizer_step_accepted)
                pilot_update_ms += pilot_result.update_ms
                pilot_bong_learning_ms += pilot_result.training_ms
                pilot_bong_inference_ms += pilot_result.inference_ms
                z_hat = pilot_result.equalized_52
                pilot_phase_strengths.append(pilot_result.phase_strength)
                pilot_phase_confidences.append(pilot_result.pilot_confidence)
                pilot_residual_target_norms.append(float(np.linalg.norm(
                    pilot_result.residual_training_target
                )))
                pilot_optimizer_learning["bong_loss_before"].append(
                    pilot_result.residual_loss_before
                )
                pilot_optimizer_learning["bong_loss_after"].append(
                    pilot_result.residual_loss_after
                )
                pilot_optimizer_learning[
                    "bong_prediction_norm_before"
                ].append(float(np.linalg.norm(
                    pilot_result.residual_prediction_before
                )))
                pilot_optimizer_learning[
                    "bong_prediction_norm_after"
                ].append(float(np.linalg.norm(
                    pilot_result.residual_prediction_after
                )))
                pilot_optimizer_learning["bong_step_accepted"].append(
                    float(pilot_result.optimizer_step_accepted)
                )
                pilot_optimizer_learning["bong_posterior_reliability"].append(
                    pilot_result.posterior_reliability
                )
                for metric in (
                    "nonlinear_loss_before", "nonlinear_loss_after",
                    "nonlinear_reliability", "nonlinear_decisions_used",
                ):
                    pilot_optimizer_learning[f"bong_{metric}"].append(
                        float(getattr(pilot_result, metric))
                    )
                if not getattr(self, "_pilot_lane_only", False):
                    ai_eq_buf.append(z_hat.copy())
                if pilot_lane_output_buffer is not None:
                    pilot_lane_output_buffer[frame_index] = z_hat
                hard_bytes = self._ieee_hard_slice(z_hat, n_bpsc)
                if use_soft:
                    ai_soft.append(soft_metrics(z_hat,channel_symbols[3+frame_index],frame_index+1,n_bpsc,confidence_context,
                        neural_evidence=waveform.likelihood_evidence.get(self._pilot_bong.optimizer) if waveform is not None else None))
                all_hard_bytes.extend(hard_bytes)
                live_corrected = z_hat[0] + 1j * z_hat[1]
                for strength in shadow_strengths:
                    # Derive each absolute-strength shadow from the identical
                    # trained phase used by the live confidence-shrunk path.
                    shadow = live_corrected * np.exp(
                        1j * (pilot_result.phase_strength - strength)
                        * pilot_result.expanded_phase_52
                    )
                    pilot_phase_shadow_hard_bytes[f"{strength:.2f}"].extend(
                        self._ieee_hard_slice(
                            np.stack((shadow.real, shadow.imag)), n_bpsc,
                        )
                    )
                if getattr(self, "_pilot_comparison_diagnostics", True):
                    if self._data_receiver_profile == "six_tap_waveform":
                        # Matched channel/CPE-only ablation: separate the
                        # six-tap frontend gain from nonlinear learning.
                        base = np.asarray(channel_symbols[3 + frame_index]) * waveform.frontend.inverse
                        ltf_only = ls_baseline.correct_pilot_common_phase(base, frame_index+1,inverse=waveform.frontend.inverse)[AI_SEQ_MASK]
                    else:
                        ltf_only = np.asarray(
                            bong_symbols[3 + frame_index], dtype=np.complex128,
                        )[AI_SEQ_MASK] / float(bong_normalization_scale)
                    ltf_only_hard_bytes.extend(
                        self._ieee_hard_slice(
                            np.stack((ltf_only.real, ltf_only.imag)), n_bpsc,
                        )
                    )
                    if use_soft:
                        ltf_soft.append(soft_metrics(ltf_only,channel_symbols[3+frame_index],frame_index+1,n_bpsc,confidence_context))
                if self._cnn_pilot_sgd_enabled:
                    # Lean mode shares the packet LTF observation with BONG;
                    # CNN mode retains a private SGD LTF model. Pilot state
                    # and updates remain private to this comparison branch.
                    assert sgd_symbols is not None
                    assert sgd_normalization_scale is not None
                    if waveform is not None:
                        sgd_result = waveform.update_then_equalize(
                            channel_symbols[3 + frame_index], frame_index + 1, 'sgd',
                        )
                    else:
                        sgd_pilot_observation = (
                            self._pilot_sgd.prepare_observation(
                                sgd_symbols[3 + frame_index], frame_index + 1,
                                n_bpsc,
                            )
                            if (isinstance(self._pilot_sgd, PilotRegressionBONG)
                                and not (n_bpsc == 2 and self._pilot_sgd.qpsk_phase_mode == "direct_cpe"))
                            else None
                        )
                        sgd_result = self._pilot_sgd.update_then_equalize(
                            sgd_symbols[3 + frame_index],
                            polarity_index=frame_index + 1,
                            input_scale=sgd_normalization_scale,
                            bits_per_symbol=n_bpsc,
                            packet_ltf_snr_db=packet_ltf_snr_db,
                            **(
                                {"prepared_observation": sgd_pilot_observation}
                                if sgd_pilot_observation is not None else {}
                            ),
                        )
                    if waveform is not None:
                        self._pilot_sgd.successful_update_count += int(sgd_result.optimizer_step_accepted)
                    cnn_comparison_learning_ms += sgd_result.training_ms
                    cnn_comparison_inference_ms += sgd_result.inference_ms
                    pilot_optimizer_learning["sgd_loss_before"].append(
                        sgd_result.residual_loss_before
                    )
                    pilot_optimizer_learning["sgd_loss_after"].append(
                        sgd_result.residual_loss_after
                    )
                    pilot_optimizer_learning[
                        "sgd_prediction_norm_before"
                    ].append(float(np.linalg.norm(
                        sgd_result.residual_prediction_before
                    )))
                    pilot_optimizer_learning[
                        "sgd_prediction_norm_after"
                    ].append(float(np.linalg.norm(
                        sgd_result.residual_prediction_after
                    )))
                    pilot_optimizer_learning["sgd_step_accepted"].append(
                        float(sgd_result.optimizer_step_accepted)
                    )
                    pilot_optimizer_learning[
                        "sgd_posterior_reliability"
                    ].append(sgd_result.posterior_reliability)
                    for metric in (
                        "nonlinear_loss_before", "nonlinear_loss_after",
                        "nonlinear_reliability", "nonlinear_decisions_used",
                    ):
                        pilot_optimizer_learning[f"sgd_{metric}"].append(
                            float(getattr(sgd_result, metric))
                        )
                    sgd_hard_bytes = self._ieee_hard_slice(
                        sgd_result.equalized_52, n_bpsc,
                    )
                    original_cnn_hard_bytes.extend(sgd_hard_bytes)
                    if use_soft:
                        sgd_z = sgd_result.equalized_52
                        sgd_soft.append(soft_metrics(sgd_z,channel_symbols[3+frame_index],frame_index+1,n_bpsc,confidence_context,
                            neural_evidence=waveform.likelihood_evidence.get('sgd') if waveform is not None else None))
                    bong_equalized = z_hat[0] + 1j * z_hat[1]
                    sgd_equalized = (
                        sgd_result.equalized_52[0]
                        + 1j * sgd_result.equalized_52[1]
                    )
                    sample_delta = np.abs(bong_equalized - sgd_equalized)
                    bong_sgd_pre_slicer_rms_delta_per_symbol.append(float(
                        np.sqrt(np.mean(sample_delta * sample_delta))
                    ))
                    bong_sgd_pre_slicer_max_delta_per_symbol.append(float(
                        np.max(sample_delta)
                    ))
                    bit_mask = (1 << n_bpsc) - 1
                    bong_sgd_hard_bit_disagreements_per_symbol.append(sum(
                        ((int(bong_label) ^ int(sgd_label)) & bit_mask).bit_count()
                        for bong_label, sgd_label
                        in zip(hard_bytes, sgd_hard_bytes)
                    ))
                    bong_sgd_hard_bits_compared_per_symbol.append(
                        len(hard_bytes) * n_bpsc
                    )

            inference_ms = (
                (time.perf_counter() - inference_task_started) * 1000.0
                - training_ms
                - pilot_update_ms
            )
            inference_ms = max(0.0, inference_ms)
            training_ms += pilot_update_ms

            if (not self._cnn_pilot_sgd_enabled
                    and not getattr(self, "_pilot_lane_only", False)):
                # Diagnostic checkpoint inference is intentionally outside
                # the adapted-BONG timing bracket shown by the GUI.
                cnn_inference_started = time.perf_counter()
                for sym in cnn_data_symbols:
                    x_frame = original_model._extract_frame_to_52(sym)
                    original_z_hat = original_model.equalize_cnn(
                        x_frame, ls_input_scale=normalization_scale
                    )
                    original_cnn_hard_bytes.extend(
                        self._ieee_hard_slice(original_z_hat, n_bpsc)
                    )
                cnn_comparison_inference_ms = (
                    time.perf_counter() - cnn_inference_started
                ) * 1000.0
                self._verify_original_cnn_posterior(original_model)
        finally:
            gc.enable()

        # --- Buffer constellation data for visualization ---
        # (outside timing brackets — not included in telemetry)
        if not getattr(self, "_pilot_lane_only", False):
            self._update_constellation_heatmap(
                ai_eq_buf, data_mod, n_bpsc, truth_symbols=truth_symbols,
            )
        # The constellation's raw view must be the shared post-overlay packet,
        # including synthetic CFO, multipath, and AWGN when enabled.
        noisy_copy = ([s.copy() for s in channel_symbols]
                      if not getattr(self, "_pilot_lane_only", False) else [])
        corrected_copy = ([s.copy() for s in corrected]
                          if not getattr(self, "_pilot_lane_only", False) else [])

        # Ring buffer keyed by packet_id for all constellation captures
        if packet_id is not None and not getattr(self, "_pilot_lane_only", False):
            self._constellation_buffer[packet_id] = {
                "raw_symbols": noisy_copy,
                "corrected_symbols": corrected_copy,
                "ai_eq": [z.copy() for z in ai_eq_buf],
                "n_bpsc": n_bpsc,
            }
            while len(self._constellation_buffer) > self._constellation_buffer_max:
                self._constellation_buffer.popitem(last=False)

        # --- Update timing accumulators ---
        # Per-packet
        train_per_frame = training_ms
        infer_per_frame = inference_ms / n_data if n_data > 0 else inference_ms
        with self._timing_lock:
            self._last_inference_ms = inference_ms
            self._avg_inference_ms = self._ema_update(
                self._avg_inference_ms, inference_ms)
            self._inference_samples.append(inference_ms)
            self._last_inference_per_frame_ms = infer_per_frame
            self._avg_inference_per_frame_ms = self._ema_update(
                self._avg_inference_per_frame_ms, infer_per_frame)
        if pilot_update_ms > 0.0:
            self._record_pilot_training_timing(training_ms, n_data)
        elif not skip_training:
            self._record_training_timing(training_ms)
        self._record_optimizer_comparison_timing(
            bong_learning_ms=pilot_bong_learning_ms,
            bong_inference_ms=pilot_bong_inference_ms,
            cnn_learning_ms=cnn_comparison_learning_ms,
            cnn_inference_ms=cnn_comparison_inference_ms,
            bong_symbol_count=n_data + 1,
            cnn_symbol_count=(
                n_data + 1 if self._cnn_pilot_sgd_enabled else n_data
            ),
        )

        self._packets_processed += 1

        # --- 4. Degraded LS baseline (when overlay is active) ---
        # Compute LS decisions from the same pre-LS channel symbols as AI.
        degraded_ls_bytes = None
        if overlay_active:
            degraded_ls_bytes = ls_baseline.slice_preprocessed_packet(
                corrected, n_bpsc, expected_n_data, normalization_scale,
            )

        if self._packets_processed <= 5 or self._packets_processed % 20 == 0:
            log.info("AI pkt #%d: enc=%d n_bpsc=%d n_data=%d ai_bytes=%d "
                     "train=%.1fms infer=%.1fms overlay=%s",
                     self._packets_processed, encoding, n_bpsc, n_data,
                     len(all_hard_bytes), training_ms, inference_ms,
                     overlay_active)
            log.info(
                "STATISTICS: pkt=%d ltf_update_train_ms=%.3f "
                "amortized_per_active_ltf_carrier_ms=%.3f "
                "per_data_frame_infer_ms=%.3f avg_training_ms=%.3f "
                "avg_inference_ms=%.3f avg_ltf_update_train_ms=%.3f "
                "avg_per_data_frame_infer_ms=%.3f",
                self._packets_processed,
                train_per_frame,
                train_per_frame / 52.0,
                infer_per_frame,
                self._avg_training_ms if self._avg_training_ms is not None else training_ms,
                self._avg_inference_ms if self._avg_inference_ms is not None else inference_ms,
                self._avg_training_per_frame_ms
                if self._avg_training_per_frame_ms is not None else train_per_frame,
                self._avg_inference_per_frame_ms
                if self._avg_inference_per_frame_ms is not None else infer_per_frame,
            )

        if waveform is not None:
            lsig_diagnostics = dict(lsig_diagnostics or {})
            lsig_diagnostics["waveform_data"] = copy.deepcopy(waveform.packet_diagnostics)
        return AiResult(
            ai_soft_bits=np.asarray(ai_soft, dtype=np.float32).ravel() if use_soft else None,
            original_cnn_soft_bits=np.asarray(sgd_soft, dtype=np.float32).ravel() if use_soft else None,
            ltf_only_soft_bits=np.asarray(ltf_soft, dtype=np.float32).ravel() if use_soft else None,
            ai_hard_bytes=all_hard_bytes,
            encoding=encoding,
            frame_bytes=frame_bytes,
            n_bpsc=n_bpsc,
            n_data_symbols=n_data,
            training_ms=training_ms,
            inference_ms=inference_ms,
            original_cnn_hard_bytes=original_cnn_hard_bytes,
            cnn_comparison_mode=self.cnn_comparison_mode,
            bong_lsig_identity=(
                bong_header[:2] if bong_header is not None else None
            ),
            sgd_lsig_identity=(
                sgd_header[:2] if sgd_header is not None else None
            ),
            bong_lsig_valid=(
                bong_lsig_valid if self._ltf_bong_mode == "lean" else None
            ),
            sgd_lsig_valid=(
                sgd_lsig_valid if self._ltf_bong_mode == "lean" else None
            ),
            lsig_diagnostics=lsig_diagnostics,
            ltf_only_hard_bytes=(ltf_only_hard_bytes
                                 if getattr(self, "_pilot_comparison_diagnostics", True)
                                 else None),
            pilot_phase_shadow_hard_bytes=pilot_phase_shadow_hard_bytes,
            pilot_phase_strengths=pilot_phase_strengths,
            pilot_phase_confidences=pilot_phase_confidences,
            pilot_residual_target_norms=pilot_residual_target_norms,
            pilot_optimizer_learning=pilot_optimizer_learning,
            active_bong_weight_delta=(
                self._waveform_weight_delta(waveform, n_bpsc)
                if waveform is not None else self.adaptation_weight_delta
            ),
            bong_sgd_pre_slicer_rms_delta_per_symbol=(
                bong_sgd_pre_slicer_rms_delta_per_symbol
            ),
            bong_sgd_pre_slicer_max_delta_per_symbol=(
                bong_sgd_pre_slicer_max_delta_per_symbol
            ),
            bong_sgd_hard_bit_disagreements_per_symbol=(
                bong_sgd_hard_bit_disagreements_per_symbol
            ),
            bong_sgd_hard_bits_compared_per_symbol=(
                bong_sgd_hard_bits_compared_per_symbol
            ),
            ltf_packet_local_16qam=(n_bpsc == 4),
            ltf_inverse_residual_strength=(
                float(self._ltf_bong_16qam.last_residual_strength)
                if n_bpsc == 4 and self._ltf_bong_mode != "lean" else None
            ),
            ltf_inverse_residual_proposed_strength=(
                float(self._ltf_bong_16qam.last_residual_proposed_strength)
                if n_bpsc == 4 and self._ltf_bong_mode != "lean" else None
            ),
            ltf_inverse_residual_accepted=(
                bool(self._ltf_bong_16qam.last_residual_accepted)
                if n_bpsc == 4 and self._ltf_bong_mode != "lean" else None
            ),
            ltf_inverse_base_validation_loss=(
                float(self._ltf_bong_16qam.last_base_validation_loss)
                if n_bpsc == 4 and self._ltf_bong_mode != "lean" else None
            ),
            ltf_inverse_candidate_validation_loss=(
                float(self._ltf_bong_16qam.last_candidate_validation_loss)
                if n_bpsc == 4 and self._ltf_bong_mode != "lean" else None
            ),
            ltf_inverse_validation_loss=(
                float(self._ltf_bong_16qam.last_validation_loss)
                if n_bpsc == 4 and self._ltf_bong_mode != "lean" else None
            ),
            degraded_ls_hard_bytes=degraded_ls_bytes,
            channel_overlay_active=overlay_active,
            inference_model_update_index=inference_model_update_index,
            inference_training_packet_id=inference_training_packet_id,
            pilot_lane_learning_ms=pilot_bong_learning_ms,
            pilot_lane_inference_ms=pilot_bong_inference_ms,
            pilot_lane_successful_updates=self._pilot_bong.successful_update_count,
        )

    def _ema_update(self, prev: Optional[float], new: float) -> float:
        if prev is None:
            return new
        return self._ema_alpha * new + (1.0 - self._ema_alpha) * prev

    def accept_parallel_pilot_result(
        self, parallel, channel_symbols_64: List[np.ndarray],
        packet_id: int, truth_symbols: Optional[List[complex]] = None,
    ) -> AiResult:
        """Join independently updated pilot lanes without changing their bits."""
        from dataclasses import replace

        bong, sgd = parallel.bong, parallel.sgd
        if bong is None or sgd is None:
            raise RuntimeError(f"Pilot lane returned no result for packet {packet_id}")
        if bong.active_bong_weight_delta is not None:
            self._parallel_bong_weight_delta = copy.deepcopy(bong.active_bong_weight_delta)
            self._parallel_bong_weight_generation = getattr(self, "_model_generation", 0)
        if (bong.encoding, bong.frame_bytes, bong.n_data_symbols) != (
            sgd.encoding, sgd.frame_bytes, sgd.n_data_symbols,
        ):
            raise RuntimeError(f"Pilot lane layout mismatch for packet {packet_id}")
        n_data = bong.n_data_symbols
        n_bpsc = bong.n_bpsc
        if (parallel.bong_equalized_52.shape != (n_data, 2, 52)
                or parallel.sgd_equalized_52.shape != (n_data, 2, 52)):
            raise RuntimeError(f"Pilot lane IQ shape mismatch for packet {packet_id}")
        bong_iq = (parallel.bong_equalized_52[:, 0]
                   + 1j * parallel.bong_equalized_52[:, 1])
        sgd_iq = (parallel.sgd_equalized_52[:, 0]
                  + 1j * parallel.sgd_equalized_52[:, 1])
        delta = np.abs(bong_iq - sgd_iq)
        bong_bits = np.asarray(bong.ai_hard_bytes, dtype=np.uint8)
        sgd_bits = np.asarray(sgd.ai_hard_bytes, dtype=np.uint8)
        if bong_bits.size != n_data * 48 or sgd_bits.size != bong_bits.size:
            raise RuntimeError(f"Pilot lane decision count mismatch for packet {packet_id}")
        mask = (1 << n_bpsc) - 1
        bit_counts = np.asarray([i.bit_count() for i in range(256)], dtype=np.uint8)
        disagreements = bit_counts[(bong_bits ^ sgd_bits) & mask].reshape(
            n_data, 48,
        ).sum(axis=1).tolist()
        learning = dict(bong.pilot_optimizer_learning or {})
        learning.update({
            "sgd_" + key[5:]: value
            for key, value in (sgd.pilot_optimizer_learning or {}).items()
            if key.startswith("bong_")
        })
        result = replace(
            bong,
            original_cnn_hard_bytes=sgd.ai_hard_bytes,
            original_cnn_soft_bits=sgd.ai_soft_bits,
            cnn_comparison_mode="pilot_sgd",
            sgd_lsig_identity=sgd.bong_lsig_identity,
            sgd_lsig_valid=sgd.bong_lsig_valid,
            lsig_diagnostics=(
                {**(bong.lsig_diagnostics or {}),
                 "sgd": (sgd.lsig_diagnostics or {}).get("bong"),
                 **({"sgd_waveform_data": sgd.lsig_diagnostics["waveform_data"]}
                    if sgd.lsig_diagnostics and "waveform_data" in sgd.lsig_diagnostics else {}),
                 **({"sgd_post_overlay_header_iq": sgd.lsig_diagnostics["post_overlay_header_iq"]}
                    if sgd.lsig_diagnostics and "post_overlay_header_iq" in sgd.lsig_diagnostics else {})}
                if bong.lsig_diagnostics or sgd.lsig_diagnostics else None
            ),
            pilot_optimizer_learning=learning,
            bong_sgd_pre_slicer_rms_delta_per_symbol=np.sqrt(
                np.mean(delta * delta, axis=1),
            ).tolist(),
            bong_sgd_pre_slicer_max_delta_per_symbol=np.max(delta, axis=1).tolist(),
            bong_sgd_hard_bit_disagreements_per_symbol=disagreements,
            bong_sgd_hard_bits_compared_per_symbol=[48 * n_bpsc] * n_data,
        )
        self._record_optimizer_comparison_timing(
            bong_learning_ms=float(bong.pilot_lane_learning_ms or 0.0),
            bong_inference_ms=float(bong.pilot_lane_inference_ms or 0.0),
            cnn_learning_ms=float(sgd.pilot_lane_learning_ms or 0.0),
            cnn_inference_ms=float(sgd.pilot_lane_inference_ms or 0.0),
            bong_symbol_count=n_data + 1,
            cnn_symbol_count=n_data + 1,
        )
        with self._timing_lock:
            self._last_inference_ms = result.inference_ms
            self._avg_inference_ms = self._ema_update(
                self._avg_inference_ms, result.inference_ms,
            )
            self._inference_samples.append(result.inference_ms)
            per_frame = result.inference_ms / max(1, n_data)
            self._last_inference_per_frame_ms = per_frame
            self._avg_inference_per_frame_ms = self._ema_update(
                self._avg_inference_per_frame_ms, per_frame,
            )
        self._record_pilot_training_timing(result.training_ms, n_data)
        self._pilot_bong.successful_update_count = int(
            bong.pilot_lane_successful_updates or 0,
        )
        self._packets_processed += 1
        self._last_data_modulation = _N_BPSC_TO_MOD_NAME.get(n_bpsc, "BPSK")
        equalized = [row.copy() for row in parallel.bong_equalized_52]
        self._update_constellation_heatmap(
            equalized, self._last_data_modulation, n_bpsc,
            truth_symbols=truth_symbols,
        )
        self._constellation_buffer[packet_id] = {
            "raw_symbols": [row.copy() for row in channel_symbols_64],
            # Reconstruct the display-only LS view when it is requested.
            "corrected_symbols": None,
            "ai_eq": equalized,
            "n_bpsc": n_bpsc,
        }
        while len(self._constellation_buffer) > self._constellation_buffer_max:
            self._constellation_buffer.popitem(last=False)
        return result

    def reset(self) -> None:
        """Reload checkpoint — for session restart or recorded mode replay."""
        with self._model_publish_lock:
            load_checkpoint(self._checkpoint_path, self._model)
            for name, model in self._models_by_modulation.items():
                load_checkpoint(self._checkpoint_paths_by_mod[name], model)
            load_checkpoint(self._checkpoint_path, self._original_model)
            for name, model in self._original_models_by_modulation.items():
                load_checkpoint(self._checkpoint_paths_by_mod[name], model)
            self._freeze_original_cnn_posteriors()
            self._training_updates_published = 0
            self._training_updates_rejected = 0
            self._last_training_rejection_reason = None
            self._last_published_training_packet_by_modulation.clear()
            self._last_published_update_by_modulation.clear()
            self._pending_adaptations.clear()
            self._adaptation_cooldown_by_modulation.clear()
            self._adaptation_gate_generation += 1
            self._training_gate_evaluations = 0
            self._adaptation_gate_context_snr_db = None
            self._adaptation_gate_context_scan_id = None
            self._initial_model = copy.deepcopy(self._model)
            self._initial_models_by_modulation = {
                name: copy.deepcopy(model)
                for name, model in self._models_by_modulation.items()
            }
            self._published_model_history_by_modulation = {
                name: deque([(None, 0, model)], maxlen=128)
                for name, model in self._models_by_modulation.items()
            }
            self._weight_heatmap_snapshot = None
            self._model_generation += 1
        with self._constellation_heatmap_lock:
            self._constellation_heatmap_frames.clear()
            self._constellation_heatmap_modulation = None
            self._constellation_heatmap_color_mode = None
            self._constellation_heatmap_snapshot = None
            self._constellation_heatmap_frame_index = 0
            self._constellation_heatmap_last_publish_frame = 0
            self._constellation_heatmap_last_publish_perf = None
        with self._timing_lock:
            self._last_training_ms = None
            self._last_inference_ms = None
            self._avg_training_ms = None
            self._avg_inference_ms = None
            self._last_training_per_frame_ms = None
            self._last_inference_per_frame_ms = None
            self._avg_training_per_frame_ms = None
            self._avg_inference_per_frame_ms = None
            self._inference_samples.clear()
            self._training_samples.clear()
            self._training_loss_series.clear()
            self._standalone_bong_loss_index = 0
            self._adaptation_gate_series.clear()
            self._training_stage_last_ms.clear()
            self._training_stage_ema_ms.clear()
            for key in self._optimizer_timing:
                self._optimizer_timing[key] = None
        self._packets_processed = 0

        if self._waveform_receiver is not None:
            self._waveform_receiver.reset()
        for bits, network in getattr(self, "_waveform_receivers", {}).items():
            if bits != 4:
                network.reset()
        self._pilot_bong.reset()
        self._pilot_sgd.reset()
        self._ltf_bong.reset()
        self._ltf_bong_qpsk.reset()
        self._ltf_bong_16qam.reset()
        self._ltf_sgd.reset()
        self._ltf_sgd_qpsk.reset()
        self._ltf_sgd_16qam.reset()

        self._constellation_buffer.clear()
        # Preserve overlay settings across reset (user may keep sliders)
        log.info("AiBridge reset: checkpoint reloaded")

    @property
    def last_training_ms(self) -> Optional[float]:
        return self._last_training_ms

    @property
    def training_updates_published(self) -> int:
        return self._training_updates_published

    @property
    def successful_bong_adaptations(self) -> int:
        """Count accepted synchronous LTF and pilot BONG parameter steps."""

        qpsk_updates = getattr(
            getattr(self, "_ltf_bong_qpsk", None),
            "successful_update_count",
            0,
        )
        return int(
            self._ltf_bong.successful_update_count
            + qpsk_updates
            + self._ltf_bong_16qam.successful_update_count
            + self._pilot_bong.successful_update_count
        )

    @property
    def training_updates_rejected(self) -> int:
        return self._training_updates_rejected

    @property
    def training_gate_evaluations(self) -> int:
        return self._training_gate_evaluations

    def report_decode_outcome(
        self,
        update_index: int,
        bong_success: bool,
        ls_success: bool,
        cnn_success: bool,
    ) -> bool:
        """Causally roll back a harmful latest update using decoder CRC truth."""
        if bong_success or not (ls_success or cnn_success) or update_index <= 0:
            return False
        rolled_back = False
        modulation = None
        with self._model_publish_lock:
            for name, current_index in self._last_published_update_by_modulation.items():
                if int(current_index) == int(update_index):
                    modulation = name
                    break
            if modulation is None:
                return False
            history = self._published_model_history_by_modulation.get(modulation)
            if history is None or len(history) < 2:
                return False
            latest = history[-1]
            if int(latest[1]) != int(update_index):
                return False
            history.pop()
            previous_packet_id, previous_update_index, previous_model = history[-1]
            if modulation in self._models_by_modulation:
                self._models_by_modulation[modulation] = previous_model
            else:
                self._model = previous_model
            self._last_published_update_by_modulation[modulation] = int(
                previous_update_index
            )
            if previous_packet_id is None:
                self._last_published_training_packet_by_modulation.pop(
                    modulation, None
                )
            else:
                self._last_published_training_packet_by_modulation[modulation] = int(
                    previous_packet_id
                )
            self._pending_adaptations.pop(modulation, None)
            self._adaptation_cooldown_by_modulation[modulation] = (
                _ADAPTATION_CRC_COOLDOWN_PACKETS
            )
            self._adaptation_gate_generation += 1
            rolled_back = True
        if rolled_back:
            self._record_training_rejection(
                f"crc_rollback:{modulation}:update_{int(update_index)}"
            )
            log.warning(
                "Rolled back BONG %s update %d: BONG CRC failed while a "
                "baseline passed; cooldown=%d packets",
                modulation,
                int(update_index),
                _ADAPTATION_CRC_COOLDOWN_PACKETS,
            )
        return rolled_back

    @property
    def training_stage_timing(self) -> Dict[str, Dict[str, float]]:
        """Return last and EMA wall-clock milliseconds for each training stage."""
        with self._timing_lock:
            return {
                "last_ms": dict(self._training_stage_last_ms),
                "ema_ms": dict(self._training_stage_ema_ms),
            }

    @property
    def training_loss_series(self) -> List[Tuple[int, float, float, float, str]]:
        """Return published CNN, adapted BONG, and LS-reference LTF losses."""
        with self._timing_lock:
            return list(self._training_loss_series)

    @property
    def adaptation_gate_series(self) -> List[Dict[str, Any]]:
        """Return structured causal gate decisions for run diagnostics."""
        with self._timing_lock:
            return copy.deepcopy(list(self._adaptation_gate_series))

    @property
    def adaptation_gate_config(self) -> Dict[str, Any]:
        return {
            "minimum_relative_improvement": (
                _ADAPTATION_MIN_RELATIVE_IMPROVEMENT
            ),
            "required_confirmations": _ADAPTATION_REQUIRED_CONFIRMATIONS,
            "minimum_relative_improvement_by_modulation": {
                modulation: _adaptation_min_relative_improvement(modulation)
                for modulation in ("BPSK", "QPSK", "16QAM")
            },
            "minimum_ltf_snr_proxy_db": _ADAPTATION_MIN_LTF_SNR_DB,
            "maximum_relative_parameter_step": (
                _ADAPTATION_MAX_RELATIVE_PARAMETER_STEP
            ),
            "crc_cooldown_packets": _ADAPTATION_CRC_COOLDOWN_PACKETS,
        }

    @property
    def adaptation_weight_delta(self) -> Dict[str, Dict[str, float]]:
        """Measure live legacy and standalone-BONG weights from checkpoints."""
        cached = getattr(self, "_parallel_bong_weight_delta", None)
        if (cached is not None and getattr(self, "_parallel_bong_weight_generation", -1)
                == getattr(self, "_model_generation", 0)):
            return copy.deepcopy(cached)
        if getattr(self, "_data_receiver_profile", "legacy") == "six_tap_waveform":
            modulation = str(getattr(self, "_last_data_modulation", "BPSK")).upper()
            bits = {"BPSK": 1, "QPSK": 2, "16QAM": 4, "64QAM": 6}.get(modulation, 1)
            receiver = getattr(self, "_waveform_receivers", {}).get(bits)
            return self._waveform_weight_delta(receiver, bits) if receiver is not None else {}
        if (str(getattr(self, "_last_data_modulation", "")).upper() == "16QAM"
                and getattr(self, "_waveform_receiver", None) is not None):
            return self._waveform_weight_delta(self._waveform_receiver, 4)

        with self._model_publish_lock:
            if self._models_by_modulation:
                pairs = {
                    name: (model, self._original_models_by_modulation[name])
                    for name, model in self._models_by_modulation.items()
                }
            else:
                pairs = {"default": (self._model, self._original_model)}

            result: Dict[str, Dict[str, float]] = {}
            for name, (adapted, original) in pairs.items():
                delta = adapted.mu - original.mu
                original_norm = max(float(np.linalg.norm(original.mu)), 1e-12)
                result[name] = {
                    "relative_l2": float(np.linalg.norm(delta)) / original_norm,
                    "absolute_l2": float(np.linalg.norm(delta)),
                    "max_abs": float(np.max(np.abs(delta))),
                }

            # The active receiver uses the standalone LTF CNN followed by the
            # pilot-residual CNN. These synchronous models do not modify the
            # legacy BayesianOnlineModel above, so include their concatenated
            # displacement explicitly for the GUI's bottom status indicator.
            modulation = str(getattr(
                self, "_last_data_modulation", "",
            ) or "").upper()
            ltf_model = (
                self._ltf_bong_16qam
                if modulation == "16QAM"
                else getattr(self, "_ltf_bong_qpsk", self._ltf_bong)
                if modulation == "QPSK"
                else self._ltf_bong
            )
            adapted_parts = (
                np.asarray(ltf_model._pack(), dtype=np.float64),
                np.asarray(self._pilot_bong._pack(), dtype=np.float64),
            )
            original_parts = (
                np.asarray(ltf_model._initial, dtype=np.float64),
                np.asarray(self._pilot_bong._initial, dtype=np.float64),
            )
            standalone_delta = np.concatenate(tuple(
                adapted - original
                for adapted, original in zip(adapted_parts, original_parts)
            ))
            standalone_original = np.concatenate(original_parts)
            absolute_l2 = float(np.linalg.norm(standalone_delta))
            result[f"standalone_bong_{modulation.lower() or 'unknown'}"] = {
                "relative_l2": absolute_l2 / max(
                    float(np.linalg.norm(standalone_original)), 1e-12,
                ),
                "absolute_l2": absolute_l2,
                "max_abs": float(np.max(np.abs(standalone_delta))),
            }
            return result

    @staticmethod
    def _waveform_weight_delta(receiver, bits: int) -> Dict[str, Dict[str, float]]:
        """Absolute displacement of the four complex means from their zero prior.

        A relative change is undefined for a zero-mean prior. No legacy CNN
        state or covariance is included in this display-only diagnostic.
        """
        theta = np.asarray(receiver.heads["bong"].theta)
        label = {1: "bpsk", 2: "qpsk", 4: "16qam"}.get(bits, str(bits))
        return {f"waveform_bong_{label}": {
            "absolute_l2": float(np.linalg.norm(theta)),
            "max_abs": float(np.max(np.abs(theta))),
            "complex_coefficients": int(theta.size),
        }}



    @staticmethod
    def _ideal_constellation(n_bpsc: int) -> np.ndarray:
        """Return normalized ideal I/Q points for the active modulation."""
        if n_bpsc == 1:
            return np.asarray(((-1.0, 0.0), (1.0, 0.0)), dtype=np.float64)
        if n_bpsc == 2:
            levels = (-_QPSK_UNIT, _QPSK_UNIT)
        elif n_bpsc == 4:
            levels = tuple(float(value) for value in _QAM16_LEVELS)
        elif n_bpsc == 6:
            levels = tuple(np.arange(-7, 8, 2) / np.sqrt(42.0))
        else:
            return np.empty((0, 2), dtype=np.float64)
        return np.asarray(
            [(real, imag) for imag in levels for real in levels],
            dtype=np.float64,
        )

    def _update_constellation_heatmap(
        self,
        equalized_frames: List[np.ndarray],
        modulation: str,
        n_bpsc: int,
        truth_symbols: Optional[List[complex]] = None,
    ) -> None:
        """Publish BONG-equalized IQ colored by exact transmitted symbols."""
        packet_points = []
        for frame in equalized_frames:
            frame = np.asarray(frame, dtype=np.float64)
            if frame.shape != (2, 52):
                continue
            packet_points.append(np.column_stack((
                frame[0, data_idx_52], frame[1, data_idx_52]
            )))
        if not packet_points:
            return

        packet_cloud = np.concatenate(packet_points, axis=0)
        ideal = self._ideal_constellation(n_bpsc)
        if ideal.size == 0:
            return
        observed_distances = np.sum(
            (packet_cloud[:, None, :] - ideal[None, :, :]) ** 2, axis=2
        )
        observed_classes = np.argmin(observed_distances, axis=1)

        truth_array = np.asarray(
            [] if truth_symbols is None else truth_symbols,
            dtype=np.complex128,
        ).ravel()
        if truth_array.size == packet_cloud.shape[0]:
            truth_points = np.column_stack((truth_array.real, truth_array.imag))
            truth_distances = np.sum(
                (truth_points[:, None, :] - ideal[None, :, :]) ** 2, axis=2
            )
            point_classes = np.argmin(truth_distances, axis=1)
            error_mask = observed_classes != point_classes
            color_mode = "transmitted_truth"
        else:
            point_classes = observed_classes
            error_mask = np.zeros(packet_cloud.shape[0], dtype=bool)
            color_mode = "observed_decision_fallback"

        now = time.perf_counter()
        with self._constellation_heatmap_lock:
            previous_color_mode = getattr(
                self, "_constellation_heatmap_color_mode", None
            )
            if (
                modulation != self._constellation_heatmap_modulation
                or (
                    previous_color_mode is not None
                    and color_mode != previous_color_mode
                )
            ):
                self._constellation_heatmap_frames.clear()
                self._constellation_heatmap_modulation = modulation
                self._constellation_heatmap_frame_index = 0
                self._constellation_heatmap_last_publish_frame = 0
                self._constellation_heatmap_last_publish_perf = None
            self._constellation_heatmap_color_mode = color_mode
            self._constellation_heatmap_frame_index += 1
            frame_index = self._constellation_heatmap_frame_index
            # Keep coordinates, TX labels and error flags in one deque entry;
            # different cyclic TX packets therefore cannot borrow labels from
            # one another, and rolling-window trimming stays index-aligned.
            self._constellation_heatmap_frames.append((
                packet_cloud, point_classes, observed_classes, error_mask,
            ))
            if (
                self._constellation_heatmap_last_publish_perf is not None
                and now - self._constellation_heatmap_last_publish_perf < 1.0
            ):
                return

            entries = tuple(self._constellation_heatmap_frames)
            cloud = np.concatenate([entry[0] for entry in entries], axis=0)
            display_classes = np.concatenate(
                [entry[1] for entry in entries], axis=0
            )
            rolling_observed_classes = np.concatenate(
                [entry[2] for entry in entries], axis=0
            )
            rolling_error_mask = np.concatenate(
                [entry[3] for entry in entries], axis=0
            )
            if cloud.shape[0] > 4000:
                cloud = cloud[-4000:]
                display_classes = display_classes[-4000:]
                rolling_observed_classes = rolling_observed_classes[-4000:]
                rolling_error_mask = rolling_error_mask[-4000:]
            self._constellation_heatmap_snapshot = {
                "frame_index": int(frame_index),
                "update_index": int(self._training_updates_published),
                "modulation": modulation,
                "n_bpsc": int(n_bpsc),
                "source": "bong_equalized_iq",
                "color_mode": color_mode,
                "published_monotonic_s": float(now),
                "points": cloud.tolist(),
                "point_classes": display_classes.tolist(),
                "observed_classes": rolling_observed_classes.tolist(),
                "error_mask": rolling_error_mask.tolist(),
                "error_count": int(np.count_nonzero(rolling_error_mask)),
                "ideal_points": ideal.tolist(),
            }
            self._constellation_heatmap_last_publish_frame = frame_index
            self._constellation_heatmap_last_publish_perf = now

    @property
    def constellation_heatmap(self) -> Optional[Dict[str, Any]]:
        """Return the latest once-per-second rolling constellation snapshot."""
        with self._constellation_heatmap_lock:
            return copy.deepcopy(self._constellation_heatmap_snapshot)

    @property
    def last_training_rejection_reason(self) -> Optional[str]:
        return self._last_training_rejection_reason

    @property
    def model_generation(self) -> int:
        return self._model_generation

    @property
    def last_inference_ms(self) -> Optional[float]:
        return self._last_inference_ms

    @property
    def avg_training_ms(self) -> Optional[float]:
        return self._avg_training_ms

    @property
    def avg_inference_ms(self) -> Optional[float]:
        return self._avg_inference_ms

    @property
    def last_training_per_frame_ms(self) -> Optional[float]:
        return self._last_training_per_frame_ms

    @property
    def last_inference_per_frame_ms(self) -> Optional[float]:
        return self._last_inference_per_frame_ms

    @property
    def avg_training_per_frame_ms(self) -> Optional[float]:
        return self._avg_training_per_frame_ms

    @property
    def avg_inference_per_frame_ms(self) -> Optional[float]:
        return self._avg_inference_per_frame_ms

    @property
    def cnn_comparison_mode(self) -> str:

        return "pilot_sgd" if self._cnn_pilot_sgd_enabled else "frozen_full"

    @property
    def cnn_comparison_label(self) -> str:

        return (
            "CNN-SGD"
        )

    @property
    def optimizer_timing(self) -> Dict[str, Optional[float]]:
        with self._timing_lock:
            return dict(self._optimizer_timing)

    @property
    def packets_processed(self) -> int:
        return self._packets_processed

    def qam16_fallback_snapshot(self) -> Dict[str, Any]:
        """Report that LS-assisted 16QAM decision gating is disabled."""
        return {
            "mode": "disabled",
            "total": 0,
            "packets": 0,
            "by_bit": [0, 0, 0, 0],
            "top_locations": [],
        }

    _MIN_SAMPLES_FOR_PERCENTILES = 20

    def timing_percentiles(self) -> Dict[str, Any]:
        """
        Return timing percentiles for QA metrics (HG-06, QM-09, QM-10).

        Returns dict with inference and training percentiles.
        Percentile fields are None when sample count < 20 to avoid
        misleading statistics on small buffers.
        """
        with self._timing_lock:
            inference_samples = list(self._inference_samples)
            training_samples = list(self._training_samples)
        result: Dict[str, Any] = {
            "inference_count": len(inference_samples),
            "training_count": len(training_samples),
            "inference_p50": None,
            "inference_p95": None,
            "inference_p99": None,
            "inference_max": None,
            "training_p50": None,
            "training_p95": None,
            "training_p99": None,
            "training_max": None,
        }
        if len(inference_samples) >= self._MIN_SAMPLES_FOR_PERCENTILES:
            arr = np.array(inference_samples)
            result["inference_p50"] = round(float(np.percentile(arr, 50)), 3)
            result["inference_p95"] = round(float(np.percentile(arr, 95)), 3)
            result["inference_p99"] = round(float(np.percentile(arr, 99)), 3)
            result["inference_max"] = round(float(arr.max()), 3)
        if len(training_samples) >= self._MIN_SAMPLES_FOR_PERCENTILES:
            arr = np.array(training_samples)
            result["training_p50"] = round(float(np.percentile(arr, 50)), 3)
            result["training_p95"] = round(float(np.percentile(arr, 95)), 3)
            result["training_p99"] = round(float(np.percentile(arr, 99)), 3)
            result["training_max"] = round(float(arr.max()), 3)
        return result

    def get_constellation_data_for_packet(
        self, packet_id: int, n_frames: int = 6,
        frame_indices: Optional[List[int]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Return constellation data for a specific buffered packet_id."""
        entry = self._constellation_buffer.get(packet_id)
        if entry is None:
            return None
        result = self._build_constellation_dict(
            entry["raw_symbols"], entry["corrected_symbols"],
            entry["ai_eq"], entry["n_bpsc"], n_frames, frame_indices,
        )
        if result is not None:
            result["packet_id"] = packet_id
        return result

    def get_constellation_data(self, n_frames: int = 6) -> Optional[Dict[str, Any]]:
        """Return constellation data for the most recent packet (button capture).

        Uses the ring buffer's newest entry to avoid stale/inconsistent data.
        """
        if not self._constellation_buffer:
            return None
        # OrderedDict: last item is the most recent packet
        last_pid, entry = next(reversed(self._constellation_buffer.items()))
        result = self._build_constellation_dict(
            entry["raw_symbols"], entry["corrected_symbols"],
            entry["ai_eq"], entry["n_bpsc"], n_frames,
        )
        if result is not None:
            result["packet_id"] = last_pid
        return result

    def _build_constellation_dict(
        self,
        raw_syms: List[np.ndarray],
        corrected_syms: Optional[List[np.ndarray]],
        ai_eq_list: List[np.ndarray],
        n_bpsc: int,
        n_frames: int,
        frame_indices: Optional[List[int]] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Build constellation data dict from buffered packet arrays.

        If `frame_indices` is supplied, those specific DATA frames (0-based indices
        into the DATA-symbol stream) are returned in the given order; `n_frames`
        is ignored.  Indices outside the available range are dropped.

        Returns dict with 4 DATA views plus the packet-LTF BONG views:
          - ltf_input: collapsed post-Y/H packet LTF over 52 active tones
          - ltf_avg: legacy compatibility alias containing the same LTF data
          - ltf_ref: ideal active-tone LTF reference
          - ltf_training_target: ideal modulation centers used by online BONG
          - ltf_expanded: packet-dependent diagnostic cloud expanded to all
            compatible points in the DATA modulation constellation
          - ltf_expanded_ideal: ideal centers for the expanded cloud
          - raw: post-overlay noisy FFT, 48 data subcarriers as complex
          - preeq: shared Y/H output, 48 data subcarriers
          - ai_eq: after AI CNN equalizer, 48 data subcarriers (I + jQ)
          - ls_eq: after classical LS equalization, 48 data subcarriers
          - n_bpsc: bits per subcarrier for ideal constellation reference
          - frame_indices: list of DATA-frame indices (0-based) actually returned
        """
        # DATA symbols start at index 3 in raw_syms; ai_eq_list is already
        # data-only and therefore index 0 = first DATA frame.
        n_available_raw = max(0, len(raw_syms) - 3)
        n_available_ai = len(ai_eq_list)
        n_available = min(n_available_raw, n_available_ai)

        if frame_indices is None:
            selected = list(range(min(n_frames, n_available)))
        else:
            selected = [i for i in frame_indices if 0 <= i < n_available]

        if not selected:
            return None

        raw_data = [raw_syms[3 + i] for i in selected]
        if corrected_syms is None:
            corrected_syms, _ = ls_baseline.preprocess_packet_for_receivers(
                raw_syms, _LTF_TARGET_RMS, _LTF_MIN_RMS,
            )
        corrected_src = corrected_syms if corrected_syms else raw_syms
        corrected_data = [corrected_src[3 + i] for i in selected]
        ai_eq_data = [ai_eq_list[i] for i in selected]

        n = len(raw_data)

        # LS channel estimate from the raw LTF pair
        ltf_avg = (raw_syms[0] + raw_syms[1]) / 2.0
        H_est = np.ones(64, dtype=np.complex128)
        for k in range(64):
            if abs(_LTF_REF_64[k]) > 0.01:
                H_est[k] = ltf_avg[k] / _LTF_REF_64[k]

        # Extract 48 data subcarrier indices (excluding 4 pilots)
        from ai.common.data_io import seq_mask as _seq_mask
        data_sc = np.where(_seq_mask)[0]  # 52 subcarrier indices into 64
        data_only = data_sc[data_idx_52]  # 48 data subcarrier indices into 64
        ltf_active = np.where(np.abs(_LTF_REF_64) > 0.01)[0]
        ltf_input = (
                        0.5 * (
                            np.asarray(corrected_src[0])
                            + np.asarray(corrected_src[1])
                        )
                    )[ltf_active]
        shaped_ltf, ltf_training_target = (
                        self._prepare_packet_ltf_training_frame(corrected_src, n_bpsc)
                    )
        ltf_expanded = shaped_ltf[ltf_active]
        ltf_expanded_ideal_iq = _build_constellation(
                        n_bpsc if n_bpsc in (1, 2, 4, 6) else 1
                    )
        ltf_expanded_ideal = (
                        ltf_expanded_ideal_iq[:, 0]
                        + 1j * ltf_expanded_ideal_iq[:, 1]
                    )
        ltf_reference = _LTF_REF_64[ltf_active]

        result = {
            "n_bpsc": n_bpsc,
            "n_frames": n,
            "equalizer_architecture": getattr(
                self, "_equalizer_architecture", "legacy"),
            "frame_indices": list(selected),
            "ltf_input": ltf_input.copy(),
            "ltf_avg": ltf_input.copy(),
            "ltf_ref": ltf_reference.copy(),
            "ltf_training_target": ltf_training_target[ltf_active].copy(),
            "ltf_expanded": ltf_expanded,
            "ltf_expanded_ideal": ltf_expanded_ideal,
            "raw": [],
            "preeq": [],
            "ai_eq": [],
            "ls_eq": [],
        }

        for i in range(n):
            result["raw"].append(raw_data[i][data_only].copy())
            result["preeq"].append(corrected_data[i][data_only].copy())

            z = ai_eq_data[i]  # [2, 52]
            result["ai_eq"].append((z[0, data_idx_52] + 1j * z[1, data_idx_52]).copy())

            ls = raw_data[i].copy()
            for k in range(64):
                if abs(H_est[k]) > 0.01:
                    ls[k] = ls[k] / H_est[k]
            result["ls_eq"].append(ls[data_only].copy())

        return result
