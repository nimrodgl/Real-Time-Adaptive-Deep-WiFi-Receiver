# Real-Time-Adaptive-Deep-WiFi-Receiver

Code and measured results for a PlutoSDR receiver comparing **LS-MMSE,
CNN-SGD and CNN-BONG** on the same packets.

[Download the complete code and results ZIP](https://github.com/nimrodgl/Real-Time-Adaptive-Deep-WiFi-Receiver/archive/refs/heads/main.zip).

![Current receiver dashboard replaying the saved 16-QAM cable test](results/deployment_loopback_20261214/dashboard_16qam_replay.png)

The current implementation displays saved data from the completed 16-QAM
loopback test: 512-byte packets, 10 packets/s, seed 98821. The radio is stopped.
[Image source record](results/deployment_loopback_20261214/dashboard_16qam_replay.json).

## Install from scratch on Windows 11

Start with **Windows 11 x64**, internet access and a web browser. No existing
Python, Git, receiver software or development environment is assumed.

1. Download and install **Python Install Manager** from
   [python.org](https://www.python.org/downloads/windows/). Close the terminal
   if one is open, then open **Windows PowerShell** from Start.
2. Install the tested Python runtime and check that it is 64-bit:

```powershell
py install 3.14.3
py -3.14 --version
py -3.14 -c "import struct; print(struct.calcsize('P') * 8)"
```

The last two commands should print `Python 3.14.3` and `64`. Python's
[Windows installation guide](https://docs.python.org/3.14/using/windows.html)
explains the install manager. If `py` is not recognized, finish the manager
installation and reopen PowerShell.

3. Download the ZIP. In File Explorer, right-click it and choose
   **Extract All**. Place its `Real-Time-Adaptive-Deep-WiFi-Receiver` folder
   directly under `C:\`, or another short writable location. The example
   below assumes `install.cmd` is at
   `C:\Real-Time-Adaptive-Deep-WiFi-Receiver\install.cmd`.
4. Open PowerShell and run:

```powershell
Set-Location 'C:\Real-Time-Adaptive-Deep-WiFi-Receiver'
.\install.cmd
.\verify.cmd
```

Installation needs internet access and creates a private `.venv` with the
28 pinned packages in `requirements-tested.txt`. It does not use global
Python packages. Keep the extracted project path under 120 characters.
Git, GNU Radio, a C/C++ compiler, radio drivers and libiio are not needed
for these offline commands. You do not need to activate the virtual
environment or change PowerShell's execution policy; use the `.cmd` files.

These commands need no radio. Verification checks numerical kernels,
four modulation modes, LS/SGD/BONG payload recovery, spawned workers, GUI
construction, file integrity and all 120 saved thresholds. The first run
includes Numba compilation.

### Optional: regenerate figures

The saved BER/BLER plots are already included. Rebuilding them is optional
and is not required for installation, verification or receiving packets.
Use this command only to redraw the plots from the supplied measurements:

```powershell
.\rebuild_figures.cmd
```

New plot files appear in `generated/figures/`.

## Included results

- [Five-seed reference results](results/reference/): measurements,
  protocol, thresholds, BER/BLER plots, tables and historical timing.
- [Cable deployment test](results/deployment_loopback_20261214/summary.json):
  one high-SNR point of 100 scored packets in each of four modes, plus
  rate, stage, update and transport audits.
- [Validation report](TEST_REPORT.md): what was checked and its limits.

The connected-cable deployment test sustained 6, 12, 10 and 20 packets/s
for BPSK, QPSK, 16-QAM and 64-QAM respectively. Across 400 scored packets,
BONG and SGD each passed all 400 CRCs; LS passed 398. No transport loss or
queue drops were observed. This checks deployment; it does not establish
BONG superiority or replace the complete five-seed SNR sweep.

## Run a new cable experiment

Use a Pluto/Pluto+ SDR with the documented cable loopback and suitable
external attenuation. Live acquisition needs seven independent physical
CPU cores, compatible radio firmware, SSH, networking and external libiio.
Host kernel processing uses Numba, with a NumPy reference fallback.

### Windows drivers and radio library

| Connection or task | What to install |
|---|---|
| Offline verification and saved plots | No SDR driver or libiio required |
| Pluto connected through USB | Analog Devices **PlutoSDR-M2k USB Drivers**, using `PlutoSDR-M2k-USB-Drivers.exe` from the [official releases](https://github.com/analogdevicesinc/plutosdr-m2k-drivers-win/releases) |
| Pluto+ connected through a physical Ethernet port | The Windows driver for the PC's Ethernet/USB-Ethernet adapter, supplied by Windows or the adapter manufacturer; the Pluto USB driver is for the USB connection |
| Live acquisition with either network connection | External **64-bit libiio v0.26** from the [official release](https://github.com/analogdevicesinc/libiio/releases/tag/v0.26); this is a runtime library, not a Windows device driver |

For USB, install the ADI driver package before plugging in the SDR. It
provides the USB Ethernet/RNDIS, serial and IIO USB interfaces, as described
in [ADI's Windows driver guide](https://developer.analog.com/docs/system-level/tools/pluto-m2k/drivers/#windows-drivers).
Check Device Manager for the network adapter and any missing-driver warning.

For libiio, extract the whole `Windows.zip`, keeping dependent DLLs together,
and set `LIBIIO_DLL` to the full path of
`Windows-VS-2022-x64\libiio.dll`. This receiver uses the libiio 0.x API.
Configure the PC/SDR IP addresses and required UDP access before acquisition.
The Python installer does not install device drivers or configure networking.

### ARM code included

The SDR's ARM processor runs the C acquisition daemon: it reads physical IQ,
detects packet candidates, decodes/gates L-SIG and sends accepted IQ over UDP.
The Windows host performs the emulated channel, DATA processing, FEC and
the LS/CNN-SGD/CNN-BONG comparison; the CNN adaptation is on the host.

The receiver directory is
`receiver_phase_tracker_live_20261203/receiver_python_cnn_matched_20261130/`.
Inside it:

| ARM component | Location |
|---|---|
| C source, headers and Makefile | `edge_rx/arm/` |
| Prebuilt ARM executable | `release/arm/pluto/edge_rx_daemon` |
| Source/binary checksums | `release/arm/pluto/host_iq_build.json` |
| SSH deployment/control helper | `tools/edge_rx_pluto.py` |
| Optional cross-build helper | `tools/build_host_iq.py` |

Run `.\check_arm.cmd` from the project folder to verify the included source
and binary without contacting the SDR. During a live run, the receiver
uploads and starts the bundled executable over SSH on the SDR. It runs on
the SDR's Linux system, not on Windows. The normal deployment needs no ARM
compiler on the Windows PC. Rebuilding for changed firmware requires a
compatible `arm-linux-gnueabihf` toolchain and Pluto sysroot with libiio;
see [DEPLOYMENT.md](DEPLOYMENT.md#arm-source-and-rebuild).

Follow [DEPLOYMENT.md](DEPLOYMENT.md), then run:

```powershell
.\check_deployment.cmd
.\run_sweep.cmd --dry-run
```

### Open the receiver GUI

From the project folder, run:

```powershell
.\run_gui.cmd
```

This opens the interactive receiver dashboard. Press **START** to begin
acquisition after the SDR/network setup is complete; press **STOP** to end
the session. The launcher selects the packaged receiver configuration for
the GUI, its backend subprocess and spawned CNN workers.

### Run the full sweep with the GUI displayed

```powershell
.\run_sweep.cmd --output 'D:\receiver-results\five-seed'
```

This starts the five-seed experiment and automatically displays its
monitoring GUI. No extra GUI command or `--show-gui` option is needed.
The dashboard follows the active acquisition; results are saved to the
output folder. Use a writable output drive that exists on your computer.

For a shorter four-mode live deployment check, run:

```powershell
.\deployment_test.cmd --output 'D:\receiver-results\deployment'
```

The deployment check starts RF without a monitoring GUI. Add `--no-gui`
to the full sweep only when you want to disable its GUI. Reusing an output
folder resumes completed acquisitions; use a new folder after changing code
or settings. Drivers, firmware and network/firewall settings are installed
or configured separately.

## Find the code

| Task | File or folder |
|---|---|
| Install and verify | `install.py`, `verify.py`, `checks/` |
| Rebuild saved-result plots | `reproduce_results.py`, `figures.py` |
| Run the experiment | `experiments/residual_bong_sdr_20261204/run.py` |
| Open the interactive dashboard | `run_gui.cmd`, `run_gui.py` |
| Check live deployment | `deployment_test.py` |
| Receiver, GUI, PHY, ARM acquisition | `receiver_phase_tracker_live_20261203/receiver_python_cnn_matched_20261130/` |
| Shared CPU and worker support | `receiver_phase_tracker_live_20261203/experiments/` |

There is no top-level miscellaneous `tools/` directory. Runtime helpers
under the receiver's `tools/` package remain because acquisition, ARM
deployment and verification call them. Required model checkpoints are included.
Raw IQ captures, virtual environments, caches and publication generators are excluded.

`MANIFEST.json` verifies shipped files; `PROVENANCE.json` records this trimmed
export. `FUNCTION_AUDIT.json` documents removed unreachable functions and the
remaining long inherited engine methods. The numerical implementation and
saved measurement values are unchanged; this does not claim every inherited
function has been rewritten.

## Troubleshooting and licensing

If installation fails, confirm Python 3.14 x64, internet access and a short
extraction path. If libiio is missing, offline verification still works;
follow DEPLOYMENT.md before live acquisition. Stop other radio sessions
before starting a new test.

Project code retains the repository's [MIT license](LICENSE). Dependencies
are installed separately; no wheels, Qt distribution or libiio DLL is bundled.
The copied dependency-license directory is omitted. See the brief
[dependency notice](THIRD_PARTY_NOTICES.md) for applicable upstream terms.
