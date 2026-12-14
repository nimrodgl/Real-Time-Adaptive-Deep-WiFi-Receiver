# SPDX-License-Identifier: MIT
"""Hot-reloadable waveform channel emulator adapted from the original project channel model.

It applies the selected TDL and nonlinear residual before LTF synchronization
and FFT.  No SDR gain, PA, DAC, or ADC setting is modified.
"""

import json
import os
import time

import numpy as np

from ai.common import gui_channel
from ai.common.data_io import data_idx_52, seq_mask
from ai.common.nonlinear_channel import (
    add_narrowband_interference,
    calibrate_memory_polynomial,
    memory_polynomial,
)


class WaveformChannelEmulator:
    def __init__(
        self,
        config_path: str,
        candidate_samples: int = 0,
        ppdu_offset_samples: int = 0,
        ppdu_samples: int = 0,
    ):
        self._path = config_path
        self._candidate_samples = max(0, int(candidate_samples))
        self._ppdu_offset_samples = max(0, int(ppdu_offset_samples))
        self._ppdu_samples = max(0, int(ppdu_samples))
        self._pending_config = None
        self._mtime = 0.0
        self._last_check = 0.0
        self._active = False
        self._waveform_enabled = False
        self._h = np.array([1.0], dtype=np.complex64)
        self._fir_state = np.empty(0, dtype=np.complex64)
        self._nl_state = np.empty(0, dtype=np.complex64)
        self._nl_calibration = None
        self._config_revision = 0
        self._loaded_timestamp_s = time.time()
        self._status_path = self._path.replace(".json", ".status.json")
        self._calibration_log_path = self._path.replace(
            ".json", ".calibration.jsonl"
        )
        self._packet_active = False
        self._packet_index = 0
        self._packet_stf_timestamp_s = None
        self._packet_stf_perf_s = None
        self._packet_input_energy = 0.0
        self._packet_output_energy = 0.0
        self._packet_error_energy = 0.0
        self._packet_sample_count = 0
        self._candidate_input_peak = 0.0
        self._candidate_output_peak = 0.0
        self._candidate_input_energy = 0.0
        self._candidate_output_energy = 0.0
        self._candidate_error_energy = 0.0
        self._candidate_sample_count = 0
        self._calibration_window_samples = 0
        self._calibration_window_evm_pct = None
        self._latest_evm_telemetry = None
        self._evm_pct = 0.0
        self._ampm_deg = 0.0
        self._memory_depth = 0
        self._interference_sir_db = None
        self._interference_tone_offset_subcarriers = 7.25
        self._interference_sample_index = 0
        self._interference_phase_rad = 0.0
        self._target_snr_db = None
        self._noise_snr_db = None
        self._profile = "off"
        self._seed = 80211
        self._fading_mode = "static"
        self._coherence_packets = 1
        self._channel_evolution_alpha = gui_channel.DEFAULT_CHANNEL_EVOLUTION_ALPHA
        self._fading_state = None
        self._load_if_changed(force=True)

    def _status_payload(self) -> dict:
        response_64 = np.fft.fft(
            np.asarray(self.__dict__.get("_h", [1.0]), dtype=np.complex128),
            64,
        )
        response_48 = response_64[seq_mask][data_idx_52]
        return {
            "config_revision_ns": self._config_revision,
            "loaded_timestamp_s": self._loaded_timestamp_s,
            "active": self._active,
            "channel_profile": self._profile,
            "environment_channel": (self._fading_state.metadata()
                if hasattr(self._fading_state, 'metadata') else None),
            "channel_seed": self._seed,
            "waveform_emulator_enabled": self._waveform_enabled,
            "nonlinear_evm_pct": self._evm_pct,
            "nonlinear_ampm_deg": self._ampm_deg,
            "nonlinear_memory_depth": self._memory_depth,
            "interference_sir_db": self.__dict__.get("_interference_sir_db"),
            "interference_tone_offset_subcarriers": (
                self.__dict__.get("_interference_tone_offset_subcarriers", 7.25)
            ),
            "target_snr_db": self._target_snr_db,
            "noise_snr_db": self._noise_snr_db,
            "fading_mode": self._fading_mode,
            "coherence_packets": self._coherence_packets,
            "channel_response_db_48": (
                20.0 * np.log10(np.maximum(np.abs(response_48), 1e-10))
            ).tolist(),
            "channel_response_packet_index": self._packet_index,
            "channel_response_source": "waveform_emulator",
            "channel_evolution_alpha": self.__dict__.get(
                "_channel_evolution_alpha",
                gui_channel.DEFAULT_CHANNEL_EVOLUTION_ALPHA,
            ),
            "latest_packet_evm": self.__dict__.get(
                "_latest_evm_telemetry"
            ),
        }

    def _write_status(self, *, publish_revision_ack: bool = False) -> None:
        status_path = self.__dict__.get("_status_path")
        if status_path is None:
            status_path = self.__dict__["_path"].replace(
                ".json", ".status.json"
            )
        payload = self._status_payload()
        revision = int(self._config_revision)
        # The controller polls the canonical status file frequently.  On
        # Windows that reader can briefly prevent os.replace() from deleting
        # the old destination.  A revision-specific acknowledgement has no
        # existing destination, so publishing it cannot collide with a reader
        # of the canonical telemetry file.
        if publish_revision_ack:
            ack_path = f"{status_path}.{revision}.ack.json"
            ack_temp_path = f"{ack_path}.{time.time_ns()}.tmp"
            try:
                with open(ack_temp_path, "w", encoding="utf-8") as handle:
                    json.dump(payload, handle, indent=2)
                os.replace(ack_temp_path, ack_path)
            finally:
                if os.path.exists(ack_temp_path):
                    try:
                        os.remove(ack_temp_path)
                    except OSError:
                        pass

        temp_path = f"{status_path}.{revision}.{time.time_ns()}.tmp"
        try:
            with open(temp_path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2)
            for _attempt in range(4):
                try:
                    os.replace(temp_path, status_path)
                    return
                except PermissionError:
                    if _attempt == 3:
                        if publish_revision_ack:
                            # The immutable revision acknowledgement is the
                            # synchronization contract.  Canonical status is
                            # best-effort telemetry and may be locked by a
                            # concurrent Windows reader.
                            return
                        raise
                    time.sleep(0.01)
        finally:
            if os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except OSError:
                    pass

    def _load_if_changed(self, force: bool = False) -> None:
        if not self._path or not os.path.isfile(self._path):
            return
        try:
            mtime = os.path.getmtime(self._path)
            if not force and mtime <= self._mtime:
                return
            # Explicitly close the config before any status publication. This
            # minimizes the Windows sharing window for the backend's atomic
            # replacement of the next channel revision.
            with open(self._path, encoding="utf-8") as handle:
                cfg = json.load(handle)
            # Scheduler calls can end halfway through DATA. Never replace the
            # FIR/nonlinear calibration inside that packet: its remaining tail
            # must use the same revision and reference RMS as its LTF.
            if not force:
                self._pending_config = (cfg, mtime)
                return
            self._finish_packet()
            config_revision = int(cfg.get("config_revision_ns", 0))
            profile = str(cfg.get("channel_profile", "off"))
            alpha = int(cfg.get("alpha_pct", 0))
            waveform = bool(cfg.get("waveform_emulator_enabled", False))
            self._waveform_enabled = waveform
            self._config_revision = config_revision
            self._loaded_timestamp_s = time.time()
            self._evm_pct = max(0.0, float(cfg.get("nonlinear_evm_pct", 0.0)))
            self._ampm_deg = float(cfg.get("nonlinear_ampm_deg", 0.0))
            self._memory_depth = max(0, min(4, int(cfg.get("nonlinear_memory_depth", 0))))
            interference_sir = cfg.get("interference_sir_db")
            self._interference_sir_db = (
                None if interference_sir is None else float(interference_sir)
            )
            self._interference_tone_offset_subcarriers = float(cfg.get(
                "interference_tone_offset_subcarriers", 7.25,
            ))
            self._target_snr_db = cfg.get("target_snr_db")
            self._noise_snr_db = cfg.get("noise_snr_db")
            self._cfo = float(cfg.get("cfo",0.) or 0.)
            seed = int(cfg.get("channel_seed", 80211))
            self._profile, self._seed = profile, seed
            self._fading_mode = str(cfg.get("fading_mode", "static"))
            # Runtime channels evolve once per packet; legacy hold values in
            # old configuration files are intentionally ignored.
            self._coherence_packets = 1
            self._channel_evolution_alpha = float(cfg.get(
                "channel_evolution_alpha",
                gui_channel.DEFAULT_CHANNEL_EVOLUTION_ALPHA,
            ))
            if profile != "off":
                if profile in gui_channel.ENV_PROFILES:
                    key=(profile,seed,self._fading_mode)
                    if getattr(self,'_environment_key',None)!=key or not isinstance(self._fading_state,gui_channel.EnvironmentState):
                        self._fading_state=gui_channel.EnvironmentState(profile,seed,
                            speed_kmh=0 if self._fading_mode=='static' else None)
                        self._environment_key=key
                    h=self._fading_state.current_response()
                elif self._fading_mode == "block_rayleigh":
                    self._fading_state, _ = gui_channel.build_indoor_block_fading_state(
                        profile, seed, self._coherence_packets,
                        evolution_alpha=self._channel_evolution_alpha,
                    )
                    h = self._fading_state.current_response()
                else:
                    self._fading_state = None
                    h, _ = gui_channel.build_indoor_channel_H(profile, seed)
            elif alpha > 0:
                h, _ = gui_channel.build_overlay_H(alpha, int(cfg.get("tau", 4)), rng=np.random.default_rng(seed))
            else:
                h = np.ones(64, dtype=np.complex64)
            # New profiles have a physical fractional-delay FIR whose full
            # support must be retained. Legacy profiles keep their old adapter.
            self._h = (self._fading_state.fir.astype(np.complex64)
                if hasattr(self._fading_state, 'fir') else np.fft.ifft(h).astype(np.complex64)[:16])
            self._fir_state = np.zeros(max(0, self._h.size - 1), dtype=np.complex64)
            self._nl_state = np.zeros(self._memory_depth, dtype=np.complex64)
            self._nl_calibration = None
            self._interference_sample_index = 0
            self._interference_phase_rad = 2.0 * np.pi * float(
                np.random.default_rng([seed, 0, 0x1F3]).random()
            )
            self._packet_active = False
            self._packet_index = 0
            self._packet_stf_timestamp_s = None
            self._packet_stf_perf_s = None
            self._packet_input_energy = 0.0
            self._packet_output_energy = 0.0
            self._packet_error_energy = 0.0
            self._packet_sample_count = 0
            self._candidate_input_peak = 0.0
            self._candidate_output_peak = 0.0
            self._candidate_input_energy = 0.0
            self._candidate_output_energy = 0.0
            self._candidate_error_energy = 0.0
            self._candidate_sample_count = 0
            self._calibration_window_samples = 0
            self._calibration_window_evm_pct = None
            self._latest_evm_telemetry = None
            self._active = waveform and (
                profile != "off" or alpha > 0 or self._evm_pct > 0.0
                or abs(self._ampm_deg) > 0.0
                or self._interference_sir_db is not None
            )
            self._write_status(publish_revision_ack=True)
            self._mtime = mtime
            self._pending_config = None
            print("[WAVEFORM-CHANNEL] active=%s profile=%s nonlinear_evm=%.2f%% memory=%d" %
                  (self._active, profile, self._evm_pct, self._memory_depth), flush=True)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print("[WAVEFORM-CHANNEL] config load failed: %s" % exc, flush=True)

    def _finish_packet(self) -> None:
        """Persist measured EVM for the completed forwarded packet span."""
        if (
            not self.__dict__.get("_packet_active", False)
            or self.__dict__.get("_packet_sample_count", 0) <= 0
        ):
            return
        input_energy = max(self._packet_input_energy, 1e-24)
        ppdu_evm_pct = 100.0 * np.sqrt(
            self._packet_error_energy / input_energy
        )
        ppdu_output_rms_ratio = np.sqrt(
            self._packet_output_energy / input_energy
        )
        candidate_input_energy = max(self._candidate_input_energy, 1e-24)
        candidate_evm_pct = 100.0 * np.sqrt(
            self._candidate_error_energy / candidate_input_energy
        )
        candidate_output_rms_ratio = np.sqrt(
            self._candidate_output_energy / candidate_input_energy
        )
        calibration = self._nl_calibration
        completed_timestamp_s = time.time()
        telemetry = {
            # Keep timestamp_s as the packet-start join key for compatibility.
            # Completion time is separate so this record cannot be joined to
            # the following packet by accident.
            "timestamp_s": (
                self._packet_stf_timestamp_s
                if self._packet_stf_timestamp_s is not None
                else completed_timestamp_s
            ),
            "stf_timestamp_s": self._packet_stf_timestamp_s,
            "stf_perf_s": self._packet_stf_perf_s,
            "completed_timestamp_s": completed_timestamp_s,
            "config_revision_ns": self._config_revision,
            "packet_index": self._packet_index,
            "channel_profile": self._profile,
            "channel_seed": self._seed,
            "requested_evm_pct": self._evm_pct,
            "ampm_deg": self._ampm_deg,
            "memory_depth": self._memory_depth,
            "interference_sir_db": self.__dict__.get("_interference_sir_db"),
            "interference_tone_offset_subcarriers": (
                self.__dict__.get("_interference_tone_offset_subcarriers", 7.25)
            ),
            "target_snr_db": self._target_snr_db,
            "noise_snr_db": self._noise_snr_db,
            "calibration_window_samples": self._calibration_window_samples,
            "calibration_window_measured_evm_pct": (
                self._calibration_window_evm_pct
            ),
            "ppdu_offset_samples": self._ppdu_offset_samples,
            "ppdu_samples_expected": self._ppdu_samples,
            "ppdu_samples_measured": self._packet_sample_count,
            "ppdu_measured_evm_pct": float(ppdu_evm_pct),
            "ppdu_output_rms_ratio": float(ppdu_output_rms_ratio),
            "ppdu_complete": self._packet_sample_count == self._ppdu_samples,
            "candidate_input_peak": self.__dict__.get("_candidate_input_peak"),
            "candidate_output_peak": self.__dict__.get("_candidate_output_peak"),
            "candidate_span_samples": self._candidate_sample_count,
            "candidate_span_measured_evm_pct": float(candidate_evm_pct),
            "candidate_span_output_rms_ratio": float(
                candidate_output_rms_ratio
            ),
            "reference_rms": (
                None if calibration is None else calibration.reference_rms
            ),
            "error_scale": (
                None if calibration is None else calibration.error_scale
            ),
            "output_gain": (
                None if calibration is None else calibration.output_gain
            ),
        }
        self._latest_evm_telemetry = telemetry
        try:
            with open(self._calibration_log_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(telemetry, separators=(",", ":")) + "\n")
            self._write_status()
        except OSError as exc:
            print(
                "[WAVEFORM-CHANNEL] EVM telemetry write failed: %s" % exc,
                flush=True,
            )
        self._packet_active = False

    def _advance_packet(self):
        """Advance only on accepted packet-start tags, never per symbol."""
        if self._fading_state is None:
            return
        h = self._fading_state.response_for_next_packet()
        self._h = (self._fading_state.fir.astype(np.complex64)
            if hasattr(self._fading_state, 'fir') else np.fft.ifft(h).astype(np.complex64)[:16])

    def _start_packet(self, stf_timestamp_s=None, stf_perf_s=None):
        """Start a new physical packet and its fixed nonlinear calibration."""
        self._finish_packet()
        if hasattr(self._fading_state, 'set_timestamp'):
            self._fading_state.set_timestamp(stf_timestamp_s)
        self._advance_packet()
        # The candidate gate removes the long inter-packet gap. Physical FIR
        # and nonlinear memory have decayed before the next wifi_start tag.
        self._fir_state = np.zeros(max(0, self._h.size - 1), dtype=np.complex64)
        self._nl_state = np.zeros(self._memory_depth, dtype=np.complex64)
        self._nl_calibration = None
        self._interference_sample_index = 0
        self._interference_phase_rad = 2.0 * np.pi * float(
            np.random.default_rng([
                self._seed, self._packet_index, 0x1F3,
            ]).random()
        )
        self._packet_index += 1
        self._packet_active = True
        self._packet_stf_timestamp_s = (
            None if stf_timestamp_s is None else float(stf_timestamp_s)
        )
        self._packet_stf_perf_s = (
            None if stf_perf_s is None else float(stf_perf_s)
        )
        self._packet_input_energy = 0.0
        self._packet_output_energy = 0.0
        self._packet_error_energy = 0.0
        self._packet_sample_count = 0
        self._candidate_input_peak = 0.0
        self._candidate_output_peak = 0.0
        self._candidate_input_energy = 0.0
        self._candidate_output_energy = 0.0
        self._candidate_error_energy = 0.0
        self._candidate_sample_count = 0
        self._calibration_window_samples = 0
        self._calibration_window_evm_pct = None
        # Publish the exact FIR response now applied to this tagged Wi-Fi
        # packet. The GUI consumes this state instead of advancing a separate
        # backend fading trajectory that can desynchronize on rejected frames.
        try:
            self._write_status()
        except OSError as exc:
            print(
                "[WAVEFORM-CHANNEL] response telemetry write failed: %s" % exc,
                flush=True,
            )

    def stop(self):
        self._finish_packet()
        return True

    def process_candidate(self, samples, *, ppdu_start, ppdu_samples, wall_s=None, perf_s=None):
        self._load_if_changed()
        if self._pending_config is not None:
            self._load_if_changed(force=True)
        self._ppdu_offset_samples=int(ppdu_start)
        self._ppdu_samples=int(ppdu_samples)
        self._start_packet(wall_s,perf_s)
        out=np.empty_like(samples)
        self._process_segment(np.asarray(samples),out)
        self._finish_packet()
        self._packet_active=False
        return out

    def _process_segment(self, source, destination) -> None:
        """Process samples under the channel response active for this segment."""
        if (not self.__dict__.get("_active", True)
                or not self.__dict__.get("_packet_active", False)):
            destination[:] = source
            return
        full = np.concatenate((self._fir_state, source))
        linear = np.convolve(full, self._h, mode="valid")[:len(source)]
        if self._h.size > 1:
            self._fir_state = full[-(self._h.size - 1):]
        # A wifi_start tag may fall near a packet receiver work-block boundary.
        # Locate the PPDU relative to the entire tagged candidate, not the
        # beginning of this scheduler chunk. Otherwise the first short chunk
        # can calibrate on an empty/zero window and disable EVM for the packet.
        segment_offset = self._candidate_sample_count if self._packet_active else 0
        ppdu_start = max(0, min(
            len(linear), self._ppdu_offset_samples - segment_offset,
        ))
        ppdu_end = (
            self._ppdu_offset_samples + self._ppdu_samples
            if self._ppdu_samples > 0 else segment_offset + len(linear)
        )
        ppdu_stop = max(ppdu_start, min(len(linear), ppdu_end - segment_offset))
        calibration_samples = linear[ppdu_start:ppdu_stop]
        calibrated_now = (
            self._nl_calibration is None
            and calibration_samples.size > 0
            and float(np.mean(np.abs(calibration_samples) ** 2)) > 1e-20
        )
        if calibrated_now:
            calibration_state = linear[
                max(0, ppdu_start - self._memory_depth):ppdu_start
            ]
            self._nl_calibration = calibrate_memory_polynomial(
                calibration_samples,
                evm_pct=self._evm_pct,
                ampm_deg=self._ampm_deg,
                memory_depth=self._memory_depth,
                state=calibration_state,
            )
        distorted, self._nl_state, _evm = memory_polynomial(
            linear,
            evm_pct=0.0 if self._nl_calibration is None else self._evm_pct,
            ampm_deg=self._ampm_deg,
            memory_depth=self._memory_depth,
            state=self._nl_state,
            calibration=self._nl_calibration,
        )
        if self._nl_calibration is not None:
            distorted = add_narrowband_interference(
                distorted,
                self._interference_sir_db,
                self._interference_tone_offset_subcarriers,
                start_sample=self._interference_sample_index,
                reference_rms=self._nl_calibration.reference_rms,
                initial_phase_rad=self._interference_phase_rad,
            )
        self._interference_sample_index += len(distorted)
        if calibrated_now and calibration_samples.size:
            calibrated_output = distorted[ppdu_start:ppdu_stop]
            window_error = calibrated_output - calibration_samples
            window_energy = float(np.sum(np.abs(calibration_samples) ** 2))
            self._calibration_window_samples = int(calibration_samples.size)
            self._calibration_window_evm_pct = 100.0 * float(np.sqrt(
                np.sum(np.abs(window_error) ** 2) / max(window_energy, 1e-24)
            ))
        if self._packet_active:
            self._candidate_input_peak = max(self.__dict__.get("_candidate_input_peak", 0.), float(np.max(abs(source), initial=0.)))
            self._candidate_output_peak = max(self.__dict__.get("_candidate_output_peak", 0.), float(np.max(abs(distorted), initial=0.)))
            ppdu_input = linear[ppdu_start:ppdu_stop]
            ppdu_output = distorted[ppdu_start:ppdu_stop]
            self._packet_input_energy += float(np.sum(np.abs(ppdu_input) ** 2))
            self._packet_output_energy += float(np.sum(np.abs(ppdu_output) ** 2))
            self._packet_error_energy += float(np.sum(
                np.abs(ppdu_output - ppdu_input) ** 2
            ))
            self._packet_sample_count += int(ppdu_input.size)
            self._candidate_input_energy += float(np.sum(np.abs(linear) ** 2))
            self._candidate_output_energy += float(np.sum(np.abs(distorted) ** 2))
            self._candidate_error_energy += float(np.sum(
                np.abs(distorted - linear) ** 2
            ))
            self._candidate_sample_count += int(linear.size)
        destination[:] = distorted
