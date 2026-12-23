"""Resizable image-view arrangements shared by MPR and segmentation."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QSplitter, QSplitterHandle, QVBoxLayout, QWidget


class _ThinHandle(QSplitterHandle):
    """Handle that paints only a 1 px white line, keeping the rest transparent."""
    def paintEvent(self, event):
        painter = QPainter(self)
        # Clear to the dark viewport colour so no panel gutter shows through.
        painter.fillRect(self.rect(), QColor(0, 0, 0))
        r = self.rect()
        if self.orientation() == Qt.Orientation.Horizontal:
            x = max(0, (r.width() - 1) // 2)
            painter.fillRect(x, 0, 1, r.height(), QColor(255, 255, 255))
        else:
            y = max(0, (r.height() - 1) // 2)
            painter.fillRect(0, y, r.width(), 1, QColor(255, 255, 255))
        painter.end()


class _ThinSplitter(QSplitter):
    def createHandle(self):
        return _ThinHandle(self.orientation(), self)


class ResizableViews(QWidget):
    """Rows of viewports with independently draggable row and column dividers."""

    def __init__(self, rows: list[list[QWidget]], parent=None):
        super().__init__(parent)
        self._views = [v for row in rows for v in row]
        self._saved_sizes = None
        self._maximized = None
        self._divider_tooltips_enabled = True
        self._divider_tooltip_text = "Drag the divider to resize the views"
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.vertical = self._splitter(Qt.Orientation.Vertical)
        self.rows = []
        for views in rows:
            row = self._splitter(Qt.Orientation.Horizontal)
            for view in views:
                row.addWidget(view)
            row.setSizes([1] * len(views))
            self.rows.append(row)
            self.vertical.addWidget(row)
        self.vertical.setSizes([1] * len(rows))
        layout.addWidget(self.vertical)

    def replace_view(self, old_view: QWidget, new_view: QWidget) -> bool:
        """Replace one viewport without rebuilding its draggable grid."""
        for row in self.rows:
            for index in range(row.count()):
                if row.widget(index) is old_view:
                    row.replaceWidget(index, new_view)
                    try:
                        view_index = self._views.index(old_view)
                        self._views[view_index] = new_view
                    except ValueError:
                        pass
                    if self._maximized is old_view:
                        self._maximized = new_view
                    old_view.setParent(None)
                    new_view.show()
                    return True
        return False

    @staticmethod
    def _splitter(orientation):
        splitter = _ThinSplitter(orientation)
        splitter.setChildrenCollapsible(False)
        # A 1 px white line inside a slightly wider grab area.
        splitter.setHandleWidth(5)
        splitter.setStyleSheet('QSplitter { background: #000; } QSplitter::handle { background: transparent; }')
        splitter.setToolTip('Drag the divider to resize the views')
        return splitter

    def set_divider_tooltips_enabled(self, enabled: bool) -> None:
        """Toggle instructional divider tips to avoid competing with hover labels."""
        self._divider_tooltips_enabled = bool(enabled)
        text = self._divider_tooltip_text if self._divider_tooltips_enabled else ""
        for splitter in (self.vertical, *self.rows):
            splitter.setToolTip(text)
            for index in range(1, splitter.count()):
                handle = splitter.handle(index)
                if handle is not None:
                    handle.setToolTip(text)

    def toggle_maximize(self, view: QWidget) -> bool:
        """Show only view, or restore the exact previous divider proportions."""
        if view not in self._views:
            raise ValueError('View does not belong to this layout')
        if self._maximized is view:
            self._maximized = None
            for row in self.rows:
                for index in range(row.count()):
                    row.widget(index).show()
                row.show()
            if self._saved_sizes:
                vertical, rows = self._saved_sizes
                self.vertical.setSizes(vertical)
                for row, sizes in zip(self.rows, rows, strict=False):
                    row.setSizes(sizes)
            self._saved_sizes = None
            return False
        if self._maximized is None:
            self._saved_sizes = (self.vertical.sizes(), [row.sizes() for row in self.rows])
        self._maximized = view
        for row in self.rows:
            contains_view = any(row.widget(i) is view for i in range(row.count()))
            for index in range(row.count()):
                row.widget(index).setVisible(row.widget(index) is view)
            row.setVisible(contains_view)
        return True
