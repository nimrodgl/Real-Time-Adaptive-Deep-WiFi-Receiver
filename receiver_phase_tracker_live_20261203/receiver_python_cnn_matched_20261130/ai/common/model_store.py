"""Model store â€” single source of truth for AI model discovery and loading.

Replaces the previous ``ai/models/registry.json`` indirection.  Each model
lives in its own self-contained folder:

    ai/models/<model_key>/
        model_config.json          <- human-readable spec (this file reads it)
        checkpoints/
            live.npz               <- weights-only: theta_mu_flat,
                                      theta_log_prec_flat, theta_W_flat,
                                      checkpoint_version
        README.md                  <- optional developer notes

Both the GUI model picker and the backend AI bridge consume this module.
No central registry file exists; adding a model means adding a folder.

See ``docs/ARCHITECTURE.md`` for the live receiver contract.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

# Default scan root, relative to repo root.
_DEFAULT_MODELS_ROOT = Path("ai/models")

# Schema keys that every model_config.json must provide.
_REQUIRED_TOP = (
    "key",
    "label",
    "architecture_id",
    "live_checkpoint",
    "architecture",
    "supported_modulations",
    "modulation_profiles",
)
_REQUIRED_PROFILE_KEYS = ("bits_per_symbol", "bong")
_REQUIRED_BONG_KEYS = ("alpha", "r_scale")


class ModelStoreError(RuntimeError):
    """Raised when a model folder is malformed, missing, or inconsistent."""


@dataclass
class ModulationProfile:
    """Runtime config for one modulation (BPSK, QPSK, 16QAM, ...).

    Fields are exactly those the backend needs to instantiate / drive the
    BONG online model when a packet of this modulation arrives.
    """
    name: str                  # "BPSK", "QPSK", "16QAM", ...
    bits_per_symbol: int       # 1, 2, 4, ...
    alpha: float               # BONG prediction-step mixing coefficient
    r_scale: float             # BONG observation-noise scale
    checkpoint: Optional[Path] = None
    extra: Dict[str, Any] = field(default_factory=dict)  # target_eps, dlr_rank, ...


@dataclass
class ModelEntry:
    """One discovered model folder, validated and resolved."""
    key: str                                      # folder name / unique id
    label: str                                    # human-readable display
    architecture_id: str                          # online_model architecture name
    model_dir: Path                               # ai/models/<key>/
    config_path: Path                             # <model_dir>/model_config.json
    live_checkpoint: Path                         # absolute path to live.npz
    architecture: Dict[str, Any]                  # modulation-invariant hparams
    supported_modulations: List[str]              # e.g. ["BPSK", "QPSK", "16QAM"]
    modulation_profiles: Dict[str, ModulationProfile]
    provenance: Dict[str, Any]                    # training_hparams, dataset, timestamp
    raw: Dict[str, Any]                           # full parsed JSON for advanced use

    @property
    def available(self) -> bool:
        """True iff the fallback and all declared family checkpoints exist."""
        return self.live_checkpoint.is_file() and all(
            profile.checkpoint is None or profile.checkpoint.is_file()
            for profile in self.modulation_profiles.values()
        )

    @property
    def uses_split_checkpoints(self) -> bool:
        """Whether this model deploys independently gated weight families."""
        return any(
            profile.checkpoint is not None
            for profile in self.modulation_profiles.values()
        )

    @property
    def deployed_modulations(self) -> List[str]:
        """Return modulation families that are safe to expose in the GUI.

        Legacy models intentionally share ``live.npz`` across every declared
        modulation. Once any explicit family checkpoint is configured, the
        model is in split-checkpoint mode and only explicit, existing family
        files count as deployed. This keeps a failed family training run from
        silently falling back to stale shared weights.
        """
        if not self.uses_split_checkpoints:
            return list(self.supported_modulations)
        return [
            name
            for name in self.supported_modulations
            if self.modulation_profiles[name].checkpoint is not None
            and self.modulation_profiles[name].checkpoint.is_file()
        ]

    def resolve_profile(self, modulation: str) -> ModulationProfile:
        """Return the profile for the given modulation name (fail-loud).

        Args:
            modulation: "BPSK", "QPSK", "16QAM", ...

        Raises:
            ModelStoreError if the modulation is not supported by this model.
        """
        prof = self.modulation_profiles.get(modulation)
        if prof is None:
            raise ModelStoreError(
                f"Model '{self.key}' does not support modulation '{modulation}'. "
                f"Supported: {sorted(self.modulation_profiles)}"
            )
        return prof

    def checkpoint_for_modulation(self, modulation: str) -> Path:
        """Resolve a modulation-specific checkpoint or the legacy live file."""
        profile = self.resolve_profile(modulation)
        return profile.checkpoint or self.live_checkpoint

    def legacy_model_hparams(self) -> Dict[str, Any]:
        """Flattened ``model_hparams`` dict matching the old registry format.

        Exists so the online ``BayesianOnlineModel`` â€” which still expects
        ``bits_per_symbol`` at construction â€” can be instantiated with a
        sensible default (the first supported modulation's bps).  Per-packet
        inference then mutates ``model.bits_per_symbol`` based on the
        L_SIG-decoded encoding, so the default only matters at load time
        (it sizes the Jacobian buffers).
        """
        if not self.supported_modulations:
            raise ModelStoreError(
                f"Model '{self.key}' declares no supported_modulations"
            )
        default_mod = self.supported_modulations[0]
        default_bps = self.modulation_profiles[default_mod].bits_per_symbol
        return {
            **self.architecture,
            "bits_per_symbol": default_bps,
        }



# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def _parse_profile(
    name: str, data: Dict[str, Any], model_dir: Path
) -> ModulationProfile:
    if not isinstance(data, dict):
        raise ModelStoreError(f"Profile '{name}' must be a JSON object")
    for key in _REQUIRED_PROFILE_KEYS:
        if key not in data:
            raise ModelStoreError(
                f"Profile '{name}' missing required field '{key}'"
            )
    bong = data["bong"]
    if not isinstance(bong, dict):
        raise ModelStoreError(f"Profile '{name}'.bong must be a JSON object")
    for key in _REQUIRED_BONG_KEYS:
        if key not in bong:
            raise ModelStoreError(
                f"Profile '{name}'.bong missing required field '{key}'"
            )
    # Stash any non-alpha/r_scale bong fields into extra (target_eps, dlr_rank, ...)
    extra: Dict[str, Any] = {
        k: v for k, v in bong.items() if k not in _REQUIRED_BONG_KEYS
    }
    # Also stash any non-required top-level profile fields (rare but permitted)
    for k, v in data.items():
        if k not in (*_REQUIRED_PROFILE_KEYS, "checkpoint"):
            extra[k] = v
    checkpoint = data.get("checkpoint")
    checkpoint_path = None
    if checkpoint is not None:
        checkpoint_path = Path(checkpoint)
        if not checkpoint_path.is_absolute():
            checkpoint_path = (model_dir / checkpoint_path).resolve()
    return ModulationProfile(
        name=name,
        bits_per_symbol=int(data["bits_per_symbol"]),
        alpha=float(bong["alpha"]),
        r_scale=float(bong["r_scale"]),
        checkpoint=checkpoint_path,
        extra=extra,
    )


def load_model_config(
    model_dir: Path,
    models_root: Optional[Path] = None,
) -> ModelEntry:
    """Parse a single model folder's ``model_config.json`` and validate it.

    Args:
        model_dir: Path to the model folder (``ai/models/<key>/``).  May be
            absolute or relative to ``models_root``.
        models_root: Optional base for resolving relative ``model_dir``.

    Returns:
        A fully-populated, validated ``ModelEntry``.

    Raises:
        ModelStoreError if the config is missing, malformed, or the
            checkpoint path does not exist.
    """
    if models_root is not None and not model_dir.is_absolute():
        model_dir = models_root / model_dir
    model_dir = model_dir.resolve()

    config_path = model_dir / "model_config.json"
    if not config_path.is_file():
        raise ModelStoreError(
            f"model_config.json not found in {model_dir}"
        )
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ModelStoreError(
            f"Failed to parse {config_path}: {exc}"
        ) from exc

    for key in _REQUIRED_TOP:
        if key not in raw:
            raise ModelStoreError(
                f"{config_path}: missing required top-level field '{key}'"
            )

    # Resolve live_checkpoint relative to the model folder.
    live_rel = Path(raw["live_checkpoint"])
    live_abs = (model_dir / live_rel).resolve() if not live_rel.is_absolute() else live_rel

    # Validate supported_modulations / modulation_profiles consistency.
    supported = list(raw["supported_modulations"])
    if not supported:
        raise ModelStoreError(
            f"{config_path}: supported_modulations must be non-empty"
        )
    raw_profiles = raw["modulation_profiles"]
    if not isinstance(raw_profiles, dict):
        raise ModelStoreError(
            f"{config_path}: modulation_profiles must be a JSON object"
        )
    for mod in supported:
        if mod not in raw_profiles:
            raise ModelStoreError(
                f"{config_path}: supported_modulations lists '{mod}' but "
                f"modulation_profiles has no entry for it"
            )
    profiles = {
        name: _parse_profile(name, raw_profiles[name], model_dir) for name in supported
    }

    architecture = dict(raw["architecture"])
    provenance = dict(raw.get("provenance", {}))

    entry = ModelEntry(
        key=str(raw["key"]),
        label=str(raw["label"]),
        architecture_id=str(raw["architecture_id"]),
        model_dir=model_dir,
        config_path=config_path,
        live_checkpoint=live_abs,
        architecture=architecture,
        supported_modulations=supported,
        modulation_profiles=profiles,
        provenance=provenance,
        raw=raw,
    )

    # Sanity: the folder name should match the declared key.  This is a
    # soft check â€” we warn via ModelStoreError only if the mismatch would
    # break discovery (the folder name is what's shown in the GUI dropdown).
    if entry.key != model_dir.name:
        raise ModelStoreError(
            f"{config_path}: key='{entry.key}' but folder is named "
            f"'{model_dir.name}' â€” folder name is the canonical model id"
        )

    return entry


def discover_models(
    models_root: Path = _DEFAULT_MODELS_ROOT,
    require_available: bool = False,
) -> List[ModelEntry]:
    """Scan ``models_root`` for model folders and return all valid entries.

    Args:
        models_root: Base directory to scan (default: ``ai/models``).
        require_available: If True, filter out entries whose live checkpoint
            does not exist on disk.  If False (default), include them with
            ``entry.available = False`` so the GUI can grey them out.

    Returns:
        List of ``ModelEntry`` sorted by key.  Malformed folders are
        skipped and logged, not raised â€” a single broken folder must not
        prevent discovery of the others.
    """
    import logging
    log = logging.getLogger(__name__)

    root = Path(models_root)
    if not root.is_dir():
        return []

    entries: List[ModelEntry] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        if not (child / "model_config.json").is_file():
            # Folder without a config â€” likely a work-in-progress or stray
            # directory.  Skip silently.
            continue
        try:
            entry = load_model_config(child)
        except ModelStoreError as exc:
            log.warning("Skipping malformed model folder %s: %s", child, exc)
            continue
        if require_available and not entry.available:
            log.warning(
                "Skipping model '%s' â€” live checkpoint missing at %s",
                entry.key, entry.live_checkpoint,
            )
            continue
        entries.append(entry)
    return entries


def get_model(
    key: str,
    models_root: Path = _DEFAULT_MODELS_ROOT,
) -> ModelEntry:
    """Load a single model by key (fail-loud).

    Args:
        key: Model folder name (e.g. ``"bong_baseline"``).

    Raises:
        ModelStoreError if the folder does not exist, the config is
            malformed, or the live checkpoint is missing.
    """
    model_dir = Path(models_root) / key
    if not model_dir.is_dir():
        raise ModelStoreError(
            f"Model '{key}' not found: {model_dir} does not exist"
        )
    entry = load_model_config(model_dir)
    if not entry.available:
        raise ModelStoreError(
            f"Model '{key}' live checkpoint missing at {entry.live_checkpoint}"
        )
    return entry
