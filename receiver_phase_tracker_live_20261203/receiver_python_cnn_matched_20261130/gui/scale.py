"""
GUI scaling — role-based font sizes in pt units.

Points are a physical unit (1 pt = 1/72 inch), so font sizes come out at a
consistent physical height across monitors with different DPIs, provided the
OS's display-scaling setting is reasonable. An optional ui_scale multiplier
clamps the whole UI down on short screens so the layout still fits.

Usage in a stylesheet:

    from gui.scale import fs
    label.setStyleSheet(f"{fs('title')}; font-weight: bold; color: #212529;")

Roles, by decreasing visible prominence:

    hero      — START / STOP buttons, biggest values
    value     — primary metric values (SNR, BER, coverage, frames)
    value_sm  — secondary metric values
    title     — card titles ("PlutoSDR+ Status", "Modulation", ...)
    body      — slider labels, body text, buttons
    label     — group headers (SYSTEM, CHANNEL, ...)
    caption   — hints, units, sub-captions
"""

from PyQt5.QtGui import QGuiApplication

# Per-role point size. Rough physical height at 100% OS scaling:
#   1 pt ≈ 0.353 mm  →  13 pt ≈ 4.6 mm, 8 pt ≈ 2.8 mm
# Tuned to approximately match the pre-refactor pixel sizes while still
# giving the demo screen a clear visual hierarchy (hero > value > title > ...).
_ROLE_PT = {
    "hero":     13,
    "value":    11,
    "value_sm": 10,
    "title":     9,
    "body":      8,
    "label":     7,
    "caption":   7,
}

_ui_scale = 1.0
_REFERENCE_WIDTH = 1600
_REFERENCE_HEIGHT = 900
_MIN_UI_SCALE = 0.75
_MAX_UI_SCALE = 1.15


def init_ui_scale() -> None:
    """Compute ui_scale from the primary screen. Call once after QApplication exists.

    The base sizes in _ROLE_PT are tuned for a typical 1080p desktop. On
    smaller screens we clamp the scale down a touch so the whole layout
    still fits without scrolling.
    """
    screen = QGuiApplication.primaryScreen()
    if screen is None:
        set_ui_scale_for_size(_REFERENCE_WIDTH, _REFERENCE_HEIGHT)
        return
    avail = screen.availableGeometry()
    set_ui_scale_for_size(avail.width(), avail.height())


def set_ui_scale_for_size(width: int, height: int) -> bool:
    """Update ui_scale from the current window/screen size.

    Returns True when the effective scale changed enough to warrant a
    stylesheet/layout refresh.
    """
    global _ui_scale
    width = max(int(width or 0), 1)
    height = max(int(height or 0), 1)
    width_scale = width / _REFERENCE_WIDTH
    height_scale = height / _REFERENCE_HEIGHT
    next_scale = max(
        _MIN_UI_SCALE,
        min(_MAX_UI_SCALE, min(width_scale, height_scale)),
    )
    next_scale = round(next_scale, 2)
    changed = abs(next_scale - _ui_scale) >= 0.02
    _ui_scale = next_scale
    return changed


def pt(role: str) -> int:
    """Scaled integer point size for a role (min 6 pt)."""
    return max(6, int(round(_ROLE_PT[role] * _ui_scale)))


def fs(role: str) -> str:
    """CSS fragment 'font-size: Xpt' for a role."""
    return f"font-size: {pt(role)}pt"


def ui_scale() -> float:
    return _ui_scale
