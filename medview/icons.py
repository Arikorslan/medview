"""Small inline SVG icons for the MedView UI.

Icons are simple line icons rendered as QIcon from SVG bytes.
No external asset files required.
"""
from __future__ import annotations

from PySide6.QtCore import QByteArray
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtGui import QPainter

_ICON_COLOR = "#dfe6ef"  # default: light for dark theme


def set_theme(theme: str) -> None:
    """Set icon color for the active theme ('dark' or 'light')."""
    global _ICON_COLOR
    if str(theme).lower() == "light":
        # Darker color for good contrast on light backgrounds.
        _ICON_COLOR = "#1f2d3d"
    else:
        _ICON_COLOR = "#dfe6ef"


def get_theme() -> str:
    return "light" if _ICON_COLOR == "#1f2d3d" else "dark"


def _icon(svg: str, color: str | None = None) -> QIcon:
    # A restrained Slicer-inspired accent palette; explicit colors still win.
    # SVG-based mapping is deterministic and remains legible in both themes.
    import zlib
    dark_palette = ('#75bfff', '#f3b967', '#81d3ae', '#c3a8f3', '#f38f8f', '#73cbd5')
    light_palette = ('#1267a8', '#9b5708', '#177452', '#6947a2', '#aa3f43', '#126d79')
    palette = light_palette if get_theme() == 'light' else dark_palette
    c = color or palette[zlib.crc32(svg.encode('utf-8')) % len(palette)]
    svg = svg.replace("stroke='currentColor'", f"stroke='{c}'")
    svg = svg.replace('stroke="currentColor"', f'stroke="{c}"')
    svg = svg.replace("fill='currentColor'", f"fill='{c}'")
    svg = svg.replace('fill="currentColor"', f'fill="{c}"')
    data = QByteArray(svg.encode("utf-8"))
    renderer = QSvgRenderer(data)
    pix = QPixmap(32, 32)
    pix.fill("transparent")
    painter = QPainter(pix)
    renderer.render(painter)
    painter.end()
    return QIcon(pix)


def _svg(body: str, size: int = 24) -> str:
    return (
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{size}' height='{size}' viewBox='0 0 24 24' "
        f"fill='none' stroke='currentColor' stroke-width='1.2' stroke-linecap='round' stroke-linejoin='round'>"
        f"{body}</svg>"
    )


def icon_open_file() -> QIcon:
    return _icon(_svg("<path d='M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z'/><path d='M14 2v6h6M12 18v-6M9 15l3 3 3-3'/>"))


def icon_open_folder() -> QIcon:
    return _icon(_svg("<path d='M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z'/>"))


def icon_wl() -> QIcon:
    return _icon(_svg("<circle cx='12' cy='12' r='7'/><path d='M12 5v14'/><path d='M12 5a7 7 0 0 0 0 14z' fill='currentColor' stroke='none' opacity='0.7'/>"))


def icon_pan() -> QIcon:
    return _icon(_svg("<path d='M12 2v20M2 12h20'/><path d='M8 6l4-4 4 4M8 18l4 4 4-4M6 8l-4 4 4 4M18 8l4 4-4 4'/>"))


def icon_zoom() -> QIcon:
    return _icon(_svg("<circle cx='10.5' cy='10.5' r='5.5'/><path d='M15.5 15.5 21 21M8 10.5h5M10.5 8v5'/>"))


def icon_zoom_in() -> QIcon:
    return _icon(_svg("<circle cx='10.5' cy='10.5' r='5.5'/><path d='M15.5 15.5 21 21M8 10.5h5M10.5 8v5'/>"))


def icon_zoom_out() -> QIcon:
    return _icon(_svg("<circle cx='10.5' cy='10.5' r='5.5'/><path d='M15.5 15.5 21 21M8 10.5h5'/>"))


def icon_fit() -> QIcon:
    return _icon(_svg("<path d='M8 3H4a1 1 0 0 0-1 1v4M16 3h4a1 1 0 0 1 1 1v4M8 21H4a1 1 0 0 1-1-1v-4M16 21h4a1 1 0 0 0 1-1v-4'/><rect x='8' y='8' width='8' height='8' rx='1'/>"))


def icon_reset() -> QIcon:
    return _icon(_svg("<path d='M3 12a9 9 0 1 0 3-6.7'/><path d='M3 4v5h5'/>"))


def icon_invert() -> QIcon:
    return _icon(_svg("<circle cx='12' cy='12' r='8'/><path d='M12 4a8 8 0 0 0 0 16z' fill='currentColor' stroke='none' opacity='0.75'/>"))


def icon_length() -> QIcon:
    return _icon(_svg("<path d='M3 7h18M3 17h18M6 7v4M10 7v6M14 7v4M18 7v6'/><path d='M6 15l-2 2 2 2M18 15l2 2-2 2'/>"))


def icon_angle() -> QIcon:
    return _icon(_svg("<path d='M6 18 18 6M6 18h12M6 18V6'/><path d='M10 18a4 4 0 0 0-4-4'/>"))


def icon_rect_roi() -> QIcon:
    return _icon(_svg("<rect x='4' y='5' width='16' height='14' rx='1.5'/><path d='M8 9h3v3M16 15h-3v-3'/>"))


def icon_ellipse_roi() -> QIcon:
    return _icon(_svg("<ellipse cx='12' cy='12' rx='8' ry='5.5'/><path d='M9 12h6M12 9v6'/>"))


def icon_cine_play() -> QIcon:
    return _icon(_svg("<circle cx='12' cy='12' r='8'/><path d='M10 8l6 4-6 4z' fill='currentColor' stroke='none'/>"))


def icon_cine_pause() -> QIcon:
    return _icon(_svg("<circle cx='12' cy='12' r='8'/><path d='M9 8v8M15 8v8'/>"))


def icon_mpr() -> QIcon:
    return _icon(_svg("<rect x='3' y='3' width='8' height='8' rx='1'/><rect x='13' y='3' width='8' height='8' rx='1'/><rect x='3' y='13' width='8' height='8' rx='1'/><rect x='13' y='13' width='8' height='8' rx='1'/>"))


def icon_export() -> QIcon:
    return _icon(_svg("<path d='M12 3v12M8 11l4 4 4-4'/><path d='M4 17v2h16v-2'/>"))


def icon_rotate_cw() -> QIcon:
    return _icon(_svg("<path d='M21 12a9 9 0 1 1-2.64-6.36'/><path d='M21 3v6h-6'/>"))


def icon_rotate_ccw() -> QIcon:
    return _icon(_svg("<path d='M3 12a9 9 0 1 0 2.64-6.36'/><path d='M3 3v6h6'/>"))


def icon_flip_h() -> QIcon:
    return _icon(_svg("<path d='M12 3v18'/><path d='M8 7 3 12l5 5z' fill='currentColor' stroke='none' opacity='0.75'/><path d='M16 7l5 5-5 5z'/>"))


def icon_flip_v() -> QIcon:
    return _icon(_svg("<path d='M3 12h18'/><path d='M7 8l5-5 5 5z' fill='currentColor' stroke='none' opacity='0.75'/><path d='M7 16l5 5 5-5z'/>"))


def icon_delete() -> QIcon:
    return _icon(_svg("<path d='M4 7h16M9 7V5h6v2M7 7l1 12h8l1-12'/><path d='M10 11v5M14 11v5'/>"))


def icon_info() -> QIcon:
    return _icon(_svg("<circle cx='12' cy='12' r='8'/><path d='M12 11v5'/><circle cx='12' cy='8' r='0.8' fill='currentColor' stroke='none'/>"))


def icon_brightness() -> QIcon:
    return _icon(_svg("<circle cx='12' cy='12' r='4'/><path d='M12 2v2.5M12 19.5V22M4.2 4.2l1.8 1.8M18 18l1.8 1.8M2 12h2.5M19.5 12H22M4.2 19.8 6 18M18 6l1.8-1.8'/>"))


def icon_metadata() -> QIcon:
    return _icon(_svg("<path d='M4 4h16v16H4z'/><path d='M8 8h8M8 12h8M8 16h5'/>"))


def icon_series() -> QIcon:
    return _icon(_svg("<rect x='3' y='3' width='7' height='7' rx='1'/><rect x='14' y='3' width='7' height='7' rx='1'/><rect x='3' y='14' width='7' height='7' rx='1'/><rect x='14' y='14' width='7' height='7' rx='1'/>"))


def icon_select() -> QIcon:
    return _icon(_svg("<path d='M5 3l10 8-5 1 3 6-2 1-3-6-3 3z' fill='currentColor' stroke='currentColor' stroke-width='1.2'/>"))

def icon_crosshair() -> QIcon:
    return _icon(_svg("<circle cx='12' cy='12' r='6'/><path d='M12 2v4M12 18v4M2 12h4M18 12h4'/><circle cx='12' cy='12' r='1' fill='currentColor' stroke='none'/>"))


def icon_link() -> QIcon:
    return _icon(_svg("<path d='M9.5 14.5 14.5 9.5M8 16H6a4 4 0 0 1 0-8h4M16 8h2a4 4 0 0 1 0 8h-4'/>"))


def icon_lock() -> QIcon:
    return _icon(_svg("<rect x='5' y='10' width='14' height='11' rx='2'/><path d='M8 10V7a4 4 0 1 1 8 0v3M12 14v3'/>"))


def icon_landmark() -> QIcon:
    return _icon(_svg("<path d='M12 21s7-6.1 7-12a7 7 0 1 0-14 0c0 5.9 7 12 7 12z'/><circle cx='12' cy='9' r='2.2'/><path d='M18 19h4M20 17v4'/>"))


def icon_settings() -> QIcon:
    # Simple gear icon
    return _icon(_svg(
        "<circle cx='12' cy='12' r='3'/>"
        "<path d='M19.4 15a1 1 0 0 0 .2 1.8l.1.1a2 2 0 0 1-2.8 2.8l-.1-.1a1 1 0 0 0-1.8.2 1 1 0 0 0-.2.6V21a2 2 0 0 1-4 0v-.1a1 1 0 0 0-1.8-.2 1 1 0 0 0-1.8-.2l-.1.1a2 2 0 0 1-2.8-2.8l.1-.1a1 1 0 0 0-.2-1.8 1 1 0 0 0-.6-.2H3a2 2 0 0 1 0-4h.1a1 1 0 0 0 .2-1.8 1 1 0 0 0-.2-1.8l-.1-.1a2 2 0 0 1 2.8-2.8l.1.1a1 1 0 0 0 1.8-.2 1 1 0 0 0 .2-.6V3a2 2 0 0 1 4 0v.1a1 1 0 0 0 1.8.2 1 1 0 0 0 1.8.2l.1-.1a2 2 0 0 1 2.8 2.8l-.1.1a1 1 0 0 0 .2 1.8 1 1 0 0 0 .6.2H21a2 2 0 0 1 0 4h-.1a1 1 0 0 0-.2 1.8z'/>"
    ))


def _chevron(path_body: str, color: str | None = None, size: int = 16) -> QIcon:
    """Render a crisp chevron at the requested pixel size (plus @2x)."""
    c = color or ('#1267a8' if get_theme() == 'light' else '#75bfff')
    svg = _svg(path_body, size=24).replace("stroke='currentColor'", f"stroke='{c}'")
    icon = QIcon()
    for scale in (1, 2):
        pix = QPixmap(size * scale, size * scale)
        pix.fill("transparent")
        painter = QPainter(pix)
        QSvgRenderer(QByteArray(svg.encode("utf-8"))).render(painter)
        painter.end()
        pix.setDevicePixelRatio(scale)
        icon.addPixmap(pix)
    return icon


def icon_chevron_left(color: str | None = None, size: int = 16) -> QIcon:
    return _chevron("<path d='M15 5l-7 7 7 7'/>", color, size)


def icon_chevron_right(color: str | None = None, size: int = 16) -> QIcon:
    return _chevron("<path d='M9 5l7 7-7 7'/>", color, size)


def icon_undo(color: str | None = None) -> QIcon:
    return _icon(_svg("<path d='M9 7 4 12l5 5M4 12h10a6 6 0 0 1 6 6'/>"), color)


def icon_redo(color: str | None = None) -> QIcon:
    return _icon(_svg("<path d='m15 7 5 5-5 5M20 12H10a6 6 0 0 0-6 6'/>"), color)


def icon_panel_left(color: str | None = None) -> QIcon:
    return _icon(_svg("<rect x='3' y='4' width='18' height='16' rx='2'/><path d='M9 4v16M6 8h1M6 12h1'/>"), color)


def icon_panel_right(color: str | None = None) -> QIcon:
    return _icon(_svg("<rect x='3' y='4' width='18' height='16' rx='2'/><path d='M15 4v16M17 8h1M17 12h1'/>"), color)


def icon_menu(color: str | None = None) -> QIcon:
    return _icon(_svg("<path d='M4 6h16M4 12h16M4 18h16'/>"), color)

