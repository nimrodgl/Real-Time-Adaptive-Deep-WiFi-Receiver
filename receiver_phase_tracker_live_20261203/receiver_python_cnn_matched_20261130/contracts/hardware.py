"""
Hardware endpoint constants — single source of truth for the PlutoSDR address.

Set the PLUTO_HOST environment variable when running on a different network.
The default is "192.168.3.10" over the USB Ethernet adapter. The PC-side
adapter name and edge-receiver destination are configurable through the
PLUTO_NETWORK_INTERFACE_ALIAS and EDGE_RX_PC_HOST environment variables.

All code that talks to the PlutoSDR imports from this module:
  - GUI pre-flight ping          (gui/widgets/status_cards.py)
  - Backend iiod SSH restart     (backend/controller.py)
  - TX launcher combined config  (tx/launcher.py)
  - TX/RX standalone entrypoints (tx/__main__.py, rx/__main__.py)
"""

# Bare hostname — used for ping (ICMP) and SSH.
import os


PLUTO_HOST = os.environ.get("PLUTO_HOST", "192.168.3.10")

# IIO URI — used by native libiio fmcomms2_{source,sink}_fc32 constructors.
PLUTO_URI = f"ip:{PLUTO_HOST}"

# Windows interface carrying the Pluto link on this workstation.  The active
# Realtek USB FE adapter is a 100 Mb/s Fast Ethernet device.
PLUTO_NETWORK_INTERFACE_ALIAS = os.environ.get(
    "PLUTO_NETWORK_INTERFACE_ALIAS", "Ethernet 4"
)
PLUTO_NETWORK_LINK_SPEED_MBPS = int(
    os.environ.get("PLUTO_NETWORK_LINK_SPEED_MBPS", "100")
)

# ARM-side candidate capture supplies the host receiver.
PLUTO_RX_TRANSPORT = os.environ.get("PLUTO_RX_TRANSPORT", "edge_udp").strip().lower()
EDGE_RX_BIND_HOST = os.environ.get("EDGE_RX_BIND_HOST", "0.0.0.0")
EDGE_RX_PC_HOST = os.environ.get("EDGE_RX_PC_HOST", "192.168.3.50")
EDGE_RX_DATA_PORT = int(os.environ.get("EDGE_RX_DATA_PORT", "52001"))
EDGE_RX_CONTROL_PORT = int(os.environ.get("EDGE_RX_CONTROL_PORT", "52002"))
EDGE_RX_GUARD_SAMPLES = int(os.environ.get("EDGE_RX_GUARD_SAMPLES", "1024"))

# PlutoSDR AD9363 manual-gain operating limits used by this repo.
# TX is represented in the app as a negative "gain" value, but the radio
# itself accepts positive attenuation in dB.
PLUTO_TX_ATTENUATION_MIN_DB = 0.0
PLUTO_TX_ATTENUATION_MAX_DB = 89.75
PLUTO_TX_ATTENUATION_STEP_DB = 0.25
PLUTO_RX_GAIN_MIN_DB = -10.0
PLUTO_RX_GAIN_MAX_DB = 73.0
PLUTO_RX_GAIN_STEP_DB = 1.0
