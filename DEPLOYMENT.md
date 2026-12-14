# Receiver: advanced deployment and protocol details

Reproduce the five-seed, four-modulation experiment documented in
`results/reference/protocol.json`.
Start with README.md for installation and operation.

The three independent branches process the same packet: LS-MMSE, CNN-SGD,
and CNN-BONG. The retained scientific implementation, model checkpoints,
packet-end stage, emulated channel, and campaign settings are unchanged.
The host runs the adaptation; the SDR ARM runs acquisition and L-SIG gating.

## Required deployment

- Windows 11 x64 and CPython 3.14 x64; use the pinned `requirements-tested.txt`.
- At least **seven independent physical CPU cores** for the existing live
  comparison scheduler. CPU topology and affinity are checked; the measured
  rates are not promised on another processor.
- A compatible Pluto/Pluto+ Zynq SDR with SSH and the libiio 0.x ABI used by
  the bundled ARM executable. Firmware differences may require rebuilding it.
- External host **libiio 0.x**, including its dependencies. No custom receiver
  kernel DLLs or host compiler are needed: Numba is the default backend.
- The paper uses **cable loopback with suitable external RF attenuation**,
  not OTA reception. The original external attenuator value was not recorded;
  establish and record a non-clipping setup on the new deployment. Do not
  connect TX directly to RX without appropriate attenuation. Channel fading,
  nonlinear distortion, and AWGN are applied digitally on the host.

Install libiio separately using its vendor distribution. The package does
not install drivers or modify network/firewall settings.

For a new radio computer:

1. Install the [Analog Devices Pluto Windows drivers](https://wiki.analog.com/university/tools/pluto/drivers/windows)
   if Windows does not recognize the USB Ethernet interface.
2. Download `Windows.zip` from the official
   [libiio v0.26 release](https://github.com/analogdevicesinc/libiio/releases/tag/v0.26).
   Extract the whole archive. Keep the dependent DLLs beside libiio.dll;
   this release was checked with `Windows-VS-2022-x64/libiio.dll`.
3. Use the radio's actual IPv4 address. Configure the PC's SDR Ethernet
   interface on the same subnet, using a different address. The examples below
   are the original deployment's addresses, not mandatory factory defaults.
4. Set LIBIIO_DLL to the full path of the extracted 64-bit libiio.dll, then
   run check_deployment.cmd. A newer incompatible native API must not be
   substituted merely because pip dependencies installed successfully.

Offline verification may use two workers on fewer cores for correctness only.
The live experiment still enforces its independent-core CPU plan.

## 1. Install and verify without RF

Start with the Windows 11 from-scratch installation in README.md.
Extract the ZIP to `C:\Real-Time-Adaptive-Deep-WiFi-Receiver`,
open PowerShell in that folder, then:

```powershell
py -3.14 --version                  # CPython 3.14 x64
.\install.cmd
.\verify.cmd
.\rebuild_figures.cmd
```

Verification checks file hashes and syntax, recomputes every saved per-seed
threshold, verifies ARM source/binary hashes, checks Numba/reference kernels,
decodes synthetic 8%-EVM packets in all four modes, compares real spawned
workers with serial outputs, checks decoder audit rejection, and imports GUI
widgets. It does not connect to a radio or transmit. First use includes Numba
compilation time. Figures are written to `generated/figures/`.

## 2. Configure the new radio/network

Set these in the PowerShell session before starting a command (replace all
example addresses, interface name, DLL path, and credentials):

```powershell
$env:PLUTO_HOST = '192.168.3.10'                  # radio address
$env:EDGE_RX_PC_HOST = '192.168.3.50'            # host SDR-link address
$env:PLUTO_NETWORK_INTERFACE_ALIAS = 'Ethernet 4'
$env:LIBIIO_DLL = 'C:\path\to\libiio.dll'
$env:PLUTO_USER = 'root'
$env:PLUTO_PASSWORD = 'your-radio-password'
.\check_deployment.cmd
```

The destination must be reachable from the SDR. Permit UDP reception on
52001 and control on 52002 on the SDR interface. The environment defaults to
those ports; `EDGE_RX_DATA_PORT` / `EDGE_RX_CONTROL_PORT` can override them.
`check_deployment.cmd` additionally loads the local libiio ABI and checks
CPU placement, but still creates no radio context and starts no RF. It does
not prove network reachability or RF performance.

Avoid carrying unrelated `WIFI_*` experiment overrides into this session.
The paper configuration is installed by the campaign. Do not put credentials
in source or publish `configs/local_radio.json`.

## 3. Inspect and run the paper test

```powershell
.\run_sweep.cmd --dry-run
.\run_sweep.cmd --check
.\run_sweep.cmd --output 'D:\receiver-results\my-first-run'
# Or run the same acquisition without the monitoring GUI:
.\run_sweep.cmd --no-gui --output 'D:\receiver-results\my-first-run'
```

Only the acquisition command starts RF. It deploys the checked ARM daemon
over SSH automatically. Do not share the SDR with another active application.
Use one of the acquisition commands, not both at the same time.

Fixed protocol:

| Setting | Value |
|---|---|
| Carrier/sample rate | 2.412 GHz / 20 MS/s |
| Seeds | 98821, 98822, 98823, 98824, 98825 |
| Modes | BPSK 1/2, QPSK 1/2, 16-QAM 1/2, 64-QAM 2/3 |
| PSDU | 512 bytes |
| Offered rates | 6, 12, 10, 20 packets/s, respectively |
| Packets per SNR point | 100 selected packets |
| Starting SNR | 22, 25, 30, 38 dB, respectively |
| Channel | TGn-B, block Rayleigh; physical-time evolution, 1.2 km/h |
| Nonlinear residual | requested 8% EVM, 0.5-degree AM/PM, memory 2 |
| TX/RX settings | TX -20 dB / manual RX +30 dB |
| Primary / secondary BLER targets | 10% / 5% |

The full run performs 20 acquisitions. It descends SNR until the defined
BLER endpoint and audits rate, transport, headers, updates, and stage receipts.
Keep the resulting protocol, logs, evidence, and source signature with the
experiment. Repeating the same command resumes completed acquisitions;
changed sources/settings require a new output directory. A STOP file blocks
resumption until the operator intentionally removes it. Ctrl+C requests
shutdown and preserves completed results.

Reports are generated during acquisition. To regenerate your own completed
campaign's report without RF:

```powershell
.\run_sweep.cmd --report-only --output 'D:\receiver-results\my-first-run'
```

Do not use the frozen `results/` folder as acquisition output. It contains
aggregates, not the original raw run tree; use `rebuild_figures.cmd` for it.

## ARM source and rebuild

The receiver lives under
`receiver_phase_tracker_live_20261203/receiver_python_cnn_matched_20261130/`.
Inside it, `edge_rx/arm/` contains C source/headers and a Makefile;
`release/arm/pluto/` contains the prebuilt binary and source hashes.

```powershell
.\check_arm.cmd
```

If rebuilding, use a compatible `arm-linux-gnueabihf` cross compiler and Pluto
sysroot containing libiio, then, from that receiver directory:

```text
python tools/build_host_iq.py --cc arm-linux-gnueabihf-gcc --sysroot /path/to/pluto/sysroot
```

This refreshes the ARM build manifest. It changes the package hashes too;
retain the original archive and record a new manifest for your modified build
rather than expecting the original integrity check to accept modified files.

## What is retained, and why

- Receiver, TX/RX, GUI, channel emulation, metrics, and their transitive imports.
- Frozen model checkpoints and runtime configurations.
- One paper campaign and only its required policy/refinement dependencies.
- ARM build/deployment tools, no-RF verification, and report/figure generation.
- Frozen measurements, thresholds, protocol and result plots/tables.
- Project license, pinned dependencies, provenance, and per-file hashes.

Historical experiments, sniffer, LaTeX generators,
duplicate paper versions, optional receiver DLLs/compiler helpers, caches,
and raw captures are omitted. Some shared modules contain unused optional
methods; they are retained when required by imports or shared receiver APIs,
rather than rewriting the scientific receiver to remove individual methods.

This code/results export excludes the thesis, manuscripts and presentation.
FUNCTION_AUDIT.json lists
removed unreachable definitions and remaining long methods.

## Limits and portability fixes

The original raw captures are not included. Offline checks regenerate the
saved thresholds and plots but do not independently re-measure RF results.
A new physical deployment should reproduce the procedure; exact numeric
results and original timing are not guaranteed. Frozen timing tables describe
the historical measured backend, not the newer Numba backend.

The minimal export fixes the live decoder audit's stale native-backend name,
the generated report's historical 5% EVM description, and removes an unused
offline-variant inventory dependency. Numba/NumPy replace optional DLL loaders;
the NumPy reference also supports the two-channel PSK CNN. These changes and
all source hashes are documented in `PROVENANCE.json`. Statistical analysis,
learning rules, pilot-only adaptation, and measured reference values are not
changed. `WIFI_KERNEL_BACKEND=numpy` selects the slower reference fallback.

Project code is MIT; see `THIRD_PARTY_NOTICES.md` for upstream dependency information.
