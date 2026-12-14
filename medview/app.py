"""Application bootstrap."""
from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QFont, QIcon

from .main_window import MainWindow


def _resource_path(name: str) -> Path:
    """Return path to a bundled resource (works in dev and Nuitka onefile/standalone)."""
    here = Path(__file__).resolve().parent
    return here / "resources" / name


def create_app(argv: list[str] | None = None) -> QApplication:
    argv = argv if argv is not None else sys.argv
    app = QApplication(argv)
    app.setApplicationName("MedView")
    app.setOrganizationName("MedView")
    app.setApplicationDisplayName("MedView DICOM Viewer")

    # App icon
    icon_path = _resource_path("app_icon.png")
    if icon_path.exists():
        app.setWindowIcon(QIcon(str(icon_path)))

    # Prefer a clean default font
    font = QFont()
    font.setPointSize(10)
    app.setFont(font)

    return app


def main(argv: list[str] | None = None) -> int:
    app = create_app(argv)
    window = MainWindow()
    window.show()

    # If a path was passed on the command line, open it.
    args = (argv if argv is not None else sys.argv)[1:]
    if args:
        paths = [Path(a) for a in args if Path(a).exists()]
        if paths:
            window.load_paths(paths)
    else:
        # Load the bundled sample for a nice first-run experience.
        sample = Path(__file__).resolve().parent.parent / "sample_data" / "CT-MONO2-16-brain.dcm"
        if sample.exists():
            window.load_paths([sample])

    return app.exec()
