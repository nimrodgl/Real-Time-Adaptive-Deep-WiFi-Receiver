"""
Configuration schema and defaults for all modules.
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple, Dict, Any
from pathlib import Path


INDOOR_CHANNEL_PROFILES = (
    "residential_los", "small_office_nlos", "typical_office_nlos",
)


@dataclass
class GenerationConfig:
    """Configuration for dataset generation."""
    output_dir: Optional[Path] = None
    tag: Optional[str] = None
    num_frames: int = 1000
    packet_size: int = 10
    # "fixed_per_packet" | "continuous" | "gui_overlay"
    # gui_overlay: matches the runtime indoor TDL/two-tap + AWGN + CFO chain.
    channel_mode: str = "fixed_per_packet"
    alpha: float = 0.99  # AR(1) coefficient for frame-to-frame evolution
    alpha_packet: Optional[float] = 0.8  # AR(1) coefficient for packet-to-packet evolution
    L: int = 6  # Number of channel taps
    pdp_decay: float = 1.5  # Power delay profile decay factor
    h_strength: float = 1.0  # Channel strength [0,1]
    initial_phase: Optional[float] = None  # Initial channel phase rotation in radians (None = use default initialization)
    rotation_deg_per_packet: Optional[float] = None  # Deterministic phase rotation per packet in degrees (None = use AR(1) mixing)
    snr_db: float = 20.0  # Signal-to-noise ratio in dB
    cfo_normalized: float = 0.0  # Normalized residual CFO (ε in Δf units). 0 = no CFO.
    modulation: int = 1  # Modulation enum 0-5: {0,1}→BPSK, {2,3}→QPSK, {4,5}→16-QAM
    seed: Optional[int] = 42
    wifi_style_packets: bool = False  # If True, first 2 frames per packet are LTF (BPSK, known sequence); rest are DATA with config.modulation

    # ---- gui_overlay channel mode parameters ------------------------------
    # Per-packet sampling distributions for the GUI-aligned training curriculum.
    # All default to None so existing scenarios are unaffected; the data
    # generator's gui_overlay branch falls back to built-in curriculum defaults
    # when these are None.
    gui_alpha_pct_choices: Optional[Tuple[int, ...]] = None
    gui_tau_choices: Optional[Tuple[int, ...]] = None
    gui_cfo_range: Optional[Tuple[float, float]] = None
    gui_snr_range: Optional[Tuple[float, float]] = None
    gui_cfo_zero_prob: float = 0.4  # Mixture: fraction of packets with cfo=0
    gui_severe_corner_prob: float = 0.2  # Bias toward high-alpha + high-cfo + low-SNR corner
    gui_low_snr_prob: float = 0.0
    gui_low_snr_range: Optional[Tuple[float, float]] = None
    gui_severe_alpha_pct_choices: Optional[Tuple[int, ...]] = None
    gui_severe_cfo_range: Optional[Tuple[float, float]] = None
    gui_severe_snr_range: Optional[Tuple[float, float]] = None
    # Fraction of packets that are fully clean (alpha_pct=0, cfo=0). Applied
    # BEFORE the severe-corner draw, so a clean packet bypasses both severe
    # and the alpha/cfo mixtures. Used by the v5 curriculum experiment to
    # reintroduce clean-channel decision boundaries that the v4 curriculum
    # had eroded (16QAM gui_clean ~6% BER vs LS 0%).
    gui_p_clean: float = 0.0
    # Optional deployment-aligned scenario mixture. Each packet cycles through
    # these exact alpha/tau/theta/CFO cases while SNR is sampled separately
    # from gui_snr_range. This avoids independently combining impairment
    # fields into channels that are absent from the runtime evidence gate.
    gui_scenario_choices: Optional[Tuple[Dict[str, Any], ...]] = None
    # Fixed-parameter override for benchmark scenarios. When set, every packet
    # uses these exact values instead of curriculum sampling. Keys: alpha_pct,
    # tau, theta, cfo, snr_db. Use this to materialize deterministic gui_*
    # benchmark datasets.
    gui_fixed: Optional[Dict[str, Any]] = None
    gui_indoor_profile_choices: Optional[Tuple[str, ...]] = None
    gui_indoor_probability: float = 0.0
    gui_channel_seed_choices: Optional[Tuple[int, ...]] = None
    gui_channel_hold_packets: int = 3
    # Waveform-domain TDL plus nonlinear residual. Use with gui_fixed or a
    # scenario choice to reproduce a deployed emulator configuration.
    gui_waveform_emulator_enabled: bool = False
    gui_nonlinear_evm_pct: float = 0.0
    gui_nonlinear_ampm_deg: float = 0.0
    gui_nonlinear_memory_depth: int = 0

    def __post_init__(self):
        """Validate configuration."""
        if self.channel_mode not in ["fixed_per_packet", "continuous", "gui_overlay"]:
            raise ValueError(
                f"channel_mode must be 'fixed_per_packet', 'continuous', or "
                f"'gui_overlay', got {self.channel_mode}"
            )
        if not (0.0 <= self.alpha <= 1.0):
            raise ValueError(f"alpha must be in [0,1], got {self.alpha}")
        if self.alpha_packet is not None and not (0.0 <= self.alpha_packet <= 1.0):
            raise ValueError(f"alpha_packet must be in [0,1], got {self.alpha_packet}")
        if self.modulation not in range(6):
            raise ValueError(f"modulation must be in [0,5], got {self.modulation}")
        if not (0.0 <= self.h_strength <= 1.0):
            raise ValueError(f"h_strength must be in [0,1], got {self.h_strength}")
        if not (0.0 <= self.cfo_normalized <= 0.5):
            raise ValueError(f"cfo_normalized must be in [0, 0.5], got {self.cfo_normalized}")
        if not (0.0 <= self.gui_cfo_zero_prob <= 1.0):
            raise ValueError(
                f"gui_cfo_zero_prob must be in [0,1], got {self.gui_cfo_zero_prob}"
            )
        if not (0.0 <= self.gui_severe_corner_prob <= 1.0):
            raise ValueError(
                f"gui_severe_corner_prob must be in [0,1], got {self.gui_severe_corner_prob}"
            )
        if not (0.0 <= self.gui_low_snr_prob <= 1.0):
            raise ValueError(
                f"gui_low_snr_prob must be in [0,1], got {self.gui_low_snr_prob}"
            )
        if not (0.0 <= self.gui_p_clean <= 1.0):
            raise ValueError(
                f"gui_p_clean must be in [0,1], got {self.gui_p_clean}"
            )
        if not (0.0 <= self.gui_indoor_probability <= 1.0):
            raise ValueError(
                "gui_indoor_probability must be in [0,1], got "
                f"{self.gui_indoor_probability}"
            )
        if self.gui_channel_hold_packets < 1:
            raise ValueError("gui_channel_hold_packets must be at least 1")
        if not (0.0 <= self.gui_nonlinear_evm_pct <= 50.0):
            raise ValueError("gui_nonlinear_evm_pct must be in [0, 50]")
        if not (0 <= self.gui_nonlinear_memory_depth <= 4):
            raise ValueError("gui_nonlinear_memory_depth must be in [0, 4]")
        if self.gui_indoor_profile_choices is not None:
            unknown = set(self.gui_indoor_profile_choices).difference(
                INDOOR_CHANNEL_PROFILES
            )
            if unknown:
                raise ValueError(
                    "unknown gui indoor profiles: " + ", ".join(sorted(unknown))
                )
        if self.gui_scenario_choices is not None:
            if not self.gui_scenario_choices:
                raise ValueError("gui_scenario_choices must not be empty")
            required = {"alpha_pct", "tau", "theta", "cfo"}
            for scenario in self.gui_scenario_choices:
                missing = required.difference(scenario)
                if missing:
                    raise ValueError(
                        "gui_scenario_choices entries are missing: "
                        + ", ".join(sorted(missing))
                    )
        for name, value in (
            ("gui_cfo_range", self.gui_cfo_range),
            ("gui_snr_range", self.gui_snr_range),
            ("gui_low_snr_range", self.gui_low_snr_range),
            ("gui_severe_cfo_range", self.gui_severe_cfo_range),
            ("gui_severe_snr_range", self.gui_severe_snr_range),
        ):
            if value is not None and value[0] > value[1]:
                raise ValueError(f"{name} minimum must not exceed maximum, got {value}")


SUPPORTED_MODULATIONS = {1: 2, 2: 4, 4: 16}  # bits_per_symbol -> M


@dataclass
class ModelConfig:
    """Configuration for model architecture."""
    architecture_id: str = "bayesian_equalizer_symbol_logits_1d"
    in_dim: int = 2  # I/Q channels
    hidden_channels: Tuple[int, ...] = (16, 32)
    kernel_size: int = 3
    bits_per_symbol: int = 1  # Default modulation for inference (switchable at runtime)
    prior_sigma: float = 1.0

    def __post_init__(self):
        """Validate configuration."""
        if self.architecture_id != "bayesian_equalizer_symbol_logits_1d":
            raise ValueError(f"Unsupported architecture_id: {self.architecture_id}")
        if self.bits_per_symbol not in SUPPORTED_MODULATIONS:
            raise ValueError(f"bits_per_symbol must be one of {list(SUPPORTED_MODULATIONS.keys())}, got {self.bits_per_symbol}")


@dataclass
class TrainingConfig:
    """Configuration for offline training."""
    epochs: int = 300
    batch_size: int = 150
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    beta: float = 1  # KL coefficient
    iq_loss_weight: float = 0.0
    train_fraction: float = 0.7
    val_fraction: float = 0.15
    seed: int = 42
    early_stopping_patience: Optional[int] = None
    early_stopping_min_delta: float = 1e-5
    checkpoint_metric: str = "val_loss"
    # Phase-2 (sigma training): after phase-1 converges with deterministic=True,
    # freeze priors and fine-tune with deterministic=False for this many epochs.
    sigma_epochs: int = 100
    sigma_lr: Optional[float] = None  # learning rate for phase-2 (default: same as lr)
    dlr_rank: int = 10  # DLR rank for Phase 2 sigma training (0 = diagonal-only, backward compat)

    def __post_init__(self):
        """Validate configuration."""
        if not (0.0 < self.train_fraction < 1.0):
            raise ValueError(f"train_fraction must be in (0,1), got {self.train_fraction}")
        if not (0.0 < self.val_fraction < 1.0):
            raise ValueError(f"val_fraction must be in (0,1), got {self.val_fraction}")
        if self.train_fraction + self.val_fraction > 1.0:
            raise ValueError(f"train_fraction + val_fraction must be <= 1.0, got {self.train_fraction + self.val_fraction}")
        if self.early_stopping_patience is not None and self.early_stopping_patience <= 0:
            raise ValueError(
                "early_stopping_patience must be positive or None, got "
                f"{self.early_stopping_patience}"
            )
        if self.early_stopping_min_delta < 0.0:
            raise ValueError(
                "early_stopping_min_delta must be non-negative, got "
                f"{self.early_stopping_min_delta}"
            )
        if self.checkpoint_metric not in {"val_loss", "val_ber"}:
            raise ValueError(
                "checkpoint_metric must be 'val_loss' or 'val_ber', got "
                f"{self.checkpoint_metric}"
            )
        if self.beta < 0.0:
            raise ValueError(f"beta must be non-negative, got {self.beta}")
        if self.iq_loss_weight < 0.0:
            raise ValueError(
                f"iq_loss_weight must be non-negative, got {self.iq_loss_weight}"
            )


@dataclass
class ExportConfig:
    """Configuration for checkpoint export."""
    output_dir: Path = field(default_factory=lambda: Path("checkpoints"))
    export_format: str = "npz"
    export_tag: Optional[str] = None
    save_training_meta: bool = True

    def __post_init__(self):
        """Validate configuration."""
        if self.export_format != "npz":
            raise ValueError(f"export_format must be 'npz', got {self.export_format}")


@dataclass
class BONGConfig:
    """Configuration for BONG updates."""
    alpha: float = 0.9  # Prediction step mixing coefficient (single-run fallback)
    # Diagonal observation noise variance R = R_scale * I_D in **demapper logit / LLR space**.
    # Lower R = trust observations more = faster adaptation.
    R_scale: float = 4.0  # Single-run fallback
    # Fallback per-modulation values for offline/non-GUI use.
    #
    # The live GUI path does NOT consume these directly. Each model folder
    # under ``ai/models/<key>/model_config.json`` carries its own
    # ``modulation_profiles`` block (tuned per-checkpoint via the GUI-overlay
    # sweep, then materialized by
    # ``ai/scripts/register_gui_overlay_model.py --bong-config``).
    # ``ai/common/model_store.py`` loads those profiles and the backend
    # passes them to ``AiBridge.from_model_entry``. These dataclass defaults
    # are only used when a model_config.json omits bong entries, and when
    # ``BONGConfig()`` is instantiated directly by sweeps, tests, or offline
    # runners.
    #
    # Historical note: these numbers were tuned on baseline_20260329
    # (DLR checkpoint, rotating benchmark) and remain a reasonable
    # starting point for fresh checkpoints that have not yet been swept.
    alpha_per_mod: Dict[str, float] = field(default_factory=lambda: {
        "BPSK": 0.8, "QPSK": 0.999, "16QAM": 0.8,
    })
    r_scale_per_mod: Dict[str, float] = field(default_factory=lambda: {
        "BPSK": 2.0, "QPSK": 8.0, "16QAM": 32.0,
    })
    # Epsilon used in bits_to_targets: bits {0,1} → log((b+eps)/(1-b+eps)).
    # 1e-3 gives targets ±6.9 which matches the offline model's LLR output
    # scale (~±6–9). 1e-6 gives ±13.82 which causes 2x innovation overshoot.
    target_eps: float = 1e-3
    stabilization_jitter: float = 1e-6
    dlr_rank: int = 10  # Low-rank factor dimension R for DLR precision (0 = pure diagonal)

    def __post_init__(self):
        """Validate configuration."""
        if not (0.0 <= self.alpha <= 1.0):
            raise ValueError(f"alpha must be in [0,1], got {self.alpha}")
        if self.dlr_rank < 0:
            raise ValueError(f"dlr_rank must be >= 0, got {self.dlr_rank}")


# Offline tensors retain both FFT repetitions from one packet LTF field.
LTF_FRAMES_PER_PACKET = 2


@dataclass
class PacketConfig:
    """Packet learning with two tensors from one LTF field plus N DATA."""
    test_frames_per_packet: int = 5  # DATA tensors; packet includes both LTF repetitions
    num_packets: Optional[int] = None  # None = use all available frames

    def __post_init__(self):
        """Validate configuration."""
        if self.test_frames_per_packet < 0:
            raise ValueError(f"test_frames_per_packet must be >= 0, got {self.test_frames_per_packet}")




@dataclass
class RunConfig:
    """Configuration for continual learning experiment."""
    run_id: str
    save_dir: Path = field(default_factory=lambda: Path("runs"))
    dataset_paths: Dict[str, Path] = field(default_factory=dict)  # {"samples": Path, "labels": Path}
    initial_checkpoint_path: Path = field(default_factory=Path)
    architecture_id: str = "bayesian_equalizer_symbol_logits_1d"
    packet_config: PacketConfig = field(default_factory=PacketConfig)
    bong_config: BONGConfig = field(default_factory=BONGConfig)
    snapshot_interval_packets: int = 20
    topk_params: int = 10
    topk_rule: str = "largest_var"  # "largest_var" or "largest_dmu"
    enable_timing: bool = False
    nominal_cpu_hz: Optional[float] = None
    decision_zone_grid_res: int = 50  # Grid resolution for decision zone plots
    num_decision_zones: int = 5  # Number of decision zone plots to create (evenly spaced across packets)
    bits_per_symbol_override: Optional[int] = None  # Override checkpoint's bits_per_symbol for multi-mod CL

    def __post_init__(self):
        """Validate configuration."""
        if self.topk_rule not in ["largest_var", "largest_dmu"]:
            raise ValueError(f"topk_rule must be 'largest_var' or 'largest_dmu', got {self.topk_rule}")
        if self.num_decision_zones < 0:
            raise ValueError(f"num_decision_zones must be >= 0, got {self.num_decision_zones}")
        if self.bits_per_symbol_override is not None and self.bits_per_symbol_override not in SUPPORTED_MODULATIONS:
            raise ValueError(f"bits_per_symbol_override must be one of {list(SUPPORTED_MODULATIONS.keys())}, got {self.bits_per_symbol_override}")
