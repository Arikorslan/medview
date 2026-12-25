"""Application bootstrap."""
from __future__ import annotations

import logging
import sys
import threading
import time
from pathlib import Path

from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QFont, QIcon

from .diagnostics import setup_logging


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


def _create_splash():
    """Best-effort creation of the animated splash; returns None on failure."""
    try:
        from . import __version__
        from .splash import SplashScreen
        icon = _resource_path("app_icon_256.png")
        # The main window starts in the light theme, so the splash matches it.
        splash = SplashScreen(icon if icon.exists() else None, __version__, theme="light")
        splash.show()
        QApplication.processEvents()
        return splash
    except Exception:
        logging.getLogger('medview').exception('Splash screen unavailable')
        return None


def _import_main_window(state: dict) -> None:
    """Import the heavy UI modules on a worker thread; results land in state."""
    try:
        from .main_window import MainWindow as _MainWindow
        state['cls'] = _MainWindow
    except Exception as exc:  # pragma: no cover - reported on the GUI thread
        state['error'] = exc
    finally:
        state['done'] = True


def main(argv: list[str] | None = None) -> int:
    log = logging.getLogger('medview')
    setup_logging()
    app = create_app(argv)

    splash = _create_splash()
    if splash is not None:
        splash.set_progress(0.06, 'Loading interface')

    # The UI modules are large (~1.5 s to import). Import them on a worker
    # thread while the splash keeps animating on the GUI thread.
    state: dict = {'done': False, 'cls': None, 'error': None}
    importer = threading.Thread(target=_import_main_window, args=(state,),
                                name='medview-ui-import', daemon=True)
    importer.start()

    started = time.monotonic()
    min_visible = 0.9  # seconds: avoid a one-frame flash on fast machines
    if splash is not None:
        while not state['done'] or (time.monotonic() - started) < min_visible:
            app.processEvents()
            elapsed = time.monotonic() - started
            # Keep the bar short of 100% until the window is really ready.
            value = min(0.66, 0.06 + 0.60 * min(1.0, elapsed / 3.0))
            if value < 0.22:
                message = 'Loading interface'
            elif value < 0.42:
                message = 'Building workspace'
            else:
                message = 'Preparing tools'
            splash.set_progress(value, message)
            time.sleep(0.012)
        importer.join(timeout=2.0)
        splash.set_progress(0.78, 'Opening viewer')
        app.processEvents()
    else:
        importer.join()

    if state['error'] is not None:
        log.exception('Failed to start MedView', exc_info=state['error'])
        raise state['error']
    # Reclaim archive temp dirs abandoned by an earlier (crashed/killed) run.
    # Archives extracted in THIS session are removed on exit; this only sweeps
    # what no live session owns.
    try:
        from .series_model import sweep_stale_archive_dirs
        reclaimed = sweep_stale_archive_dirs()
        if reclaimed:
            log.info('Reclaimed %d stale archive temp dir(s)', reclaimed)
    except Exception:
        pass

    MainWindow = state['cls']
    window = MainWindow()
    if splash is not None:
        splash.set_progress(0.94, 'Ready')
        app.processEvents()
    window.show()
    if splash is not None:
        splash.finish()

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

    result = app.exec()
    # Wait for (or detach from) any background threads before Python exits;
    # destroying a live QThread aborts the process with a Qt warning.
    try:
        from .background import shutdown_all
        shutdown_all()
    except Exception:
        pass
    logging.getLogger('medview').info('Application session ended with exit code %s', result)
    logging.shutdown()
    return result
