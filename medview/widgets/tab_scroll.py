"""Make QTabBar scroll arrows visible in both themes.

Qt's QTabBar creates internal QToolButtons for its left/right scroll arrows.
They are plain QToolButtons, so a generic ``QToolButton { ... }`` rule in an
ancestor stylesheet (MedView defines one in both themes) takes over their
painting and the default arrow glyph stops being drawn. This helper gives the
scroll buttons their own stylesheet plus a painted chevron icon so they stay
clearly visible in light and dark themes. It also re-applies the styling when
Qt creates or shows scroll buttons later.
"""
from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, QSize
from PySide6.QtWidgets import QTabBar, QToolButton, QWidget

from .. import icons as app_icons

_LIGHT = dict(arrow='#243242', background='#e3eaf2', hover='#d2e2f5', border='#b3c2d3')
_DARK = dict(arrow='#e8edf3', background='#3a404a', hover='#4b5563', border='#5f6b7c')

ICON_SIZE = QSize(12, 12)
MIN_WIDTH = 18
_THEME_PROP = '_medview_tab_theme'
_BTN_THEME_PROP = '_medview_arrow_theme'


def _palette(theme: str) -> dict:
    return _DARK if str(theme).lower() == 'dark' else _LIGHT


def _scroll_button_qss(theme: str) -> str:
    c = _palette(theme)
    return (
        'QToolButton {'
        f' background-color: {c["background"]};'
        f' border: 1px solid {c["border"]};'
        ' border-radius: 3px; padding: 1px; }'
        'QToolButton:hover {'
        f' background-color: {c["hover"]}; }}'
    )


def _decorate_bar(bar: QTabBar, theme: str) -> None:
    """Apply QSS/icons; skips work that would re-trigger layout events."""
    qss = _scroll_button_qss(theme)
    if bar.styleSheet() != qss:
        bar.setStyleSheet(qss)
    c = _palette(theme)
    for btn in bar.findChildren(QToolButton):
        name = btn.objectName()
        if name not in ('ScrollLeftButton', 'ScrollRightButton'):
            continue
        if btn.property(_BTN_THEME_PROP) != theme or btn.icon().isNull():
            icon = (app_icons.icon_chevron_left(c['arrow']) if name == 'ScrollLeftButton'
                    else app_icons.icon_chevron_right(c['arrow']))
            btn.setIcon(icon)
            btn.setProperty(_BTN_THEME_PROP, theme)
        if btn.iconSize() != ICON_SIZE:
            btn.setIconSize(ICON_SIZE)
        if btn.minimumWidth() != MIN_WIDTH:
            btn.setMinimumWidth(MIN_WIDTH)
        if btn.toolTip() != 'Scroll tabs':
            btn.setToolTip('Scroll tabs')


class _TabScrollRefresher(QObject):
    """Re-apply arrow icons when a tab bar shows or gains scroll buttons."""

    def eventFilter(self, watched, event):
        if event.type() in (QEvent.Type.Show, QEvent.Type.LayoutRequest,
                            QEvent.Type.ChildAdded, QEvent.Type.StyleChange):
            theme = watched.property(_THEME_PROP)
            if theme:
                _decorate_bar(watched, theme)
        return False


def _style_bar(bar: QTabBar, theme: str) -> None:
    bar.setProperty(_THEME_PROP, theme)
    refresher = getattr(bar, '_medview_scroll_refresher', None)
    if refresher is None:
        refresher = _TabScrollRefresher(bar)
        bar.installEventFilter(refresher)
        bar._medview_scroll_refresher = refresher
    _decorate_bar(bar, theme)


def style_tab_scroll_buttons(widget: QWidget, theme: str) -> None:
    """Style every QTabBar scroll button under ``widget`` for the theme."""
    bars = widget.findChildren(QTabBar)
    if isinstance(widget, QTabBar):
        bars.append(widget)
    for bar in bars:
        _style_bar(bar, theme)
