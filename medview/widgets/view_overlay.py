"""Non-intercepting labels inside image viewports."""
from PySide6.QtCore import QObject, QEvent, Qt
from PySide6.QtGui import QFontMetrics
from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget


def style_image_labels(view):
    # Plane titles are yellow; every other annotation is white. Text sits on
    # the image itself so the frame stays fused with no added panel chrome.
    view.image_label.setStyleSheet('background: #000; border: none;')
    view.title_label.setStyleSheet(
        'color: #ffea00; font-size: 12px; font-weight: 700; background: transparent;'
    )
    for name in ('hint_label', 'pos_label', 'info_label'):
        label = getattr(view, name, None)
        if label is not None:
            label.setStyleSheet('color: #ffffff; font-size: 11px; background: transparent;')


def _current_text(label):
    """Current source text, tracking programmatic setText between relayouts."""
    text = label.text()
    cached = getattr(label, '_elide_source', None)
    cached_shown = getattr(label, '_elide_shown', None)
    if cached is not None and text == cached_shown:
        return cached
    label._elide_source = text
    return text


def _elide(label, width):
    """Shorten a label visually without changing the widget's minimum size."""
    full = _current_text(label)
    if not full:
        label._elide_shown = ''
        label.setToolTip('')
        return
    metrics = QFontMetrics(label.font())
    shown = metrics.elidedText(full, Qt.TextElideMode.ElideRight, max(10, int(width)))
    label.setText(shown)
    label._elide_source = full
    label._elide_shown = shown
    label.setToolTip(full if shown != full else '')


class ImageOverlay(QObject):
    """Positions annotations over the image and optionally a usable slice slider."""
    def __init__(self, view, has_slider=False):
        super().__init__(view)
        self.view = view
        image = view.image_label
        self.overlay = QWidget(image)
        self.overlay.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.overlay.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.overlay.setStyleSheet('background: transparent; border: none;')
        outer = QVBoxLayout(self.overlay)
        self._margin = 6
        outer.setContentsMargins(self._margin, 5, self._margin, 30 if has_slider else 5)
        outer.setSpacing(3)
        top = QHBoxLayout()
        top.setSpacing(5)
        top.addWidget(view.title_label, 0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        top.addStretch(1)
        top.addWidget(view.hint_label, 0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)
        outer.addLayout(top)
        if hasattr(view, 'pos_label'):
            outer.addWidget(view.pos_label, 0, Qt.AlignmentFlag.AlignRight)
        outer.addStretch(1)
        outer.addWidget(view.info_label, 0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom)
        self.slider = view.slider if has_slider else None
        if self.slider:
            self.slider.setParent(image)
            self.slider.setToolTip('Drag to change slice')
            self.slider.show()
        image.installEventFilter(self)
        style_image_labels(view)
        self._place()

    def _place(self):
        image = self.view.image_label
        self.overlay.setGeometry(image.rect())
        self.overlay.raise_()
        inner = max(1, image.width() - 2 * self._margin)
        title_w = self.view.title_label.sizeHint().width()
        _elide(self.view.hint_label, inner - title_w - 5)
        for name in ('pos_label', 'info_label'):
            label = getattr(self.view, name, None)
            if label is not None:
                _elide(label, inner)
        if self.slider:
            self.slider.setGeometry(8, max(0, image.height() - 25), max(1, image.width() - 16), 20)
            self.slider.raise_()

    def eventFilter(self, watched, event):
        if watched is self.view.image_label and event.type() in (QEvent.Type.Resize, QEvent.Type.Show):
            self._place()
        return False
