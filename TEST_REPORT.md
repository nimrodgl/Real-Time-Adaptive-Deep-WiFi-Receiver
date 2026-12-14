# GUI launch commands verified

`run_gui.cmd --check` constructed and rendered the dashboard without RF.
A clean backend subprocess retained the campaign stage policy, optimized workers,
phase tracker and 8% channel setting. Full offline verification was repeated.
`run_sweep.cmd --dry-run` planned all 20 acquisitions with GUI enabled by default.
No live RF was started for these launcher checks.

# Trimmed-candidate fresh installation passed

The code/results ZIP was extracted to a new folder and installed with its own install.cmd.
The renamed Real-Time-Adaptive-Deep-WiFi-Receiver folder was tested on Windows 11 Pro x64.
This used a new isolated Python environment on the existing host, not a new Windows installation.
All 28 pinned dependencies, pip check, the real check_deployment.cmd launcher, numerical and
worker checks, GUI construction, all 120 saved thresholds, figure regeneration and the
20-case dry-run plan passed. No RF was started. See VALIDATION.json.
GUI launch integration was added and checked separately after this installation test.

## Original complete-bundle and unchanged-runtime evidence

# Code/results candidate

This export omits publication assets and their validation.
The original complete bundle installation and hardware checks below are historical evidence;
separate candidate-specific checks are reported in the local review summary.

# Release validation

The actual ZIP was extracted to a new folder containing spaces. Its own
`install.cmd` created a new CPython 3.14 x64 virtual environment with
`include-system-site-packages = false`. Dependencies were downloaded and
installed, rather than borrowed from the development environment.

Passed:

- Installation of all 28 pinned runtime distributions; `pip check` reports
  no broken requirements.
- All five Numba/reference numerical kernel tests, including the two-channel
  PSK and four-channel QAM feature paths and convolutional decoding.
- Generated 512-byte packets with 8% emulated nonlinear EVM in BPSK, QPSK,
  16-QAM and 64-QAM: LS, SGD and BONG recover exact PSDUs with valid CRCs.
- Real spawned BONG/SGD workers match serial soft outputs. Stage, header,
  update-count and optimizer receipts are checked. Incorrect decoder receipts
  are rejected.
- Construction and rendering of the dashboard, without starting a receiver.
- All 120 saved per-seed threshold values match recomputation. BER and BLER
  figures are regenerated successfully from the supplied measurements.
- The dry-run plan contains the expected 20 cases, seeds 98821..98825 and
  the 8% EVM campaign settings. These are planned cases, not new RF acquisitions.
- Bundled ARM source/binary hashes, local libiio 0.x ABI symbols, and the
  required live CPU allocation.
- Separately, read-only SSH and libiio context open/close succeeded against
  the connected ARM SDR. No receiver was active and no RF was started.

A first fresh installation exposed a Windows native-extension path-length
failure. The ZIP now extracts to the `Real-Time-Adaptive-Deep-WiFi-Receiver` folder, installation rejects
an excessively long destination before downloading packages, and the complete
installer/launcher check passed after that correction.

## Limits

The software decoding path and installation are validated end to end. The
20-case physical SDR sweep has not been rerun for this release.

## Successful current-cable deployment retest

After the loopback cable was connected, all four live deployment cases passed
from the same fresh isolated installation. Each used one high-SNR, 100-packet
point, the original paper mode/rate settings and seed 98821 at 2.412 GHz,
with 8% host-emulated nonlinear EVM.

| Mode | Requested packets/s | Observed packets/s | LS valid CRC | SGD valid CRC | BONG valid CRC |
|---|---:|---:|---:|---:|---:|
| BPSK 1/2 | 6 | 6.000 | 100/100 | 100/100 | 100/100 |
| QPSK 1/2 | 12 | 12.002 | 100/100 | 100/100 | 100/100 |
| 16-QAM 1/2 | 10 | 10.000 | 99/100 | 100/100 | 100/100 |
| 64-QAM 2/3 | 20 | 20.002 | 99/100 | 100/100 | 100/100 |

All four cases passed RF-slot/FEC, sustained-rate, transport, update-count,
phase-tracker and packet-end-stage audits. No ARM overruns, UDP/transport
corruption, missing fragments, queue drops or network discard/error deltas
were recorded. The 400 scored RF slots are separate from warmup, isolation
and calibration traffic.

A further 16-QAM run with the real monitoring GUI rendered offscreen passed
the same rate audit. The dashboard processed 35 snapshot callbacks, saved its
final screenshot, and closed normally. Receiver shutdown was confirmed and
the TX LO was powered down after testing.

Machine-readable results, per-case measurements/audits, and the live GUI
screenshot are in `results/deployment_loopback_20261214/`. This validates
deployment, not the complete five-seed SNR sweep or the paper's numerical gains.

## Earlier disconnected-loopback attempt

The live paper deployment check was attempted on the current cable setup,
using the freshly installed environment, 2.412 GHz, BPSK 1/2, a 512-byte
PSDU, 6 packets/s, TX attenuation 20 dB and manual RX gain 30 dB.

It did not pass: the first acquisition stopped with
`waveform_channel_ack_failed`, before a valid measurement point. ARM
telemetry recorded 112 LTF passes, zero L-SIG passes and zero delivered
packet candidates, with no reported transport corruption or ARM overruns.
Transmitter and receiver shutdown completed.

The exact digital transmitter waveform independently decodes to the expected
BPSK/512-byte header and a CRC-valid 512-byte PSDU. Two bounded direct-IQ
captures on RX channel 0 (four million samples each) decoded other 110/576-byte
Wi-Fi packets but no expected 512-byte BPSK packet. This also occurred with
the paper transmitter off. It does not identify the physical fault by itself;
the current TX-to-RX signal route must be established before claiming a live
deployment pass. The remaining modulation cases were not run after that
prerequisite failed. This hardware result must not be reported as a passed RF
reproduction merely because offline checks pass.

68 unreachable function definitions were removed. Installation and validation
helpers are short, but the inherited scientific engine still contains long
methods. They are disclosed in FUNCTION_AUDIT.json; a complete refactor of
those methods is not claimed. Applicable upstream licenses are retained.
