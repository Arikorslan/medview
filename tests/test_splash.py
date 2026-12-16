"""Offscreen tests for the animated startup splash screen."""
import os
from pathlib import Path
import subprocess
import sys


def test_splash_renders_and_animates_offscreen(tmp_path):
    env = dict(os.environ, HOME=str(tmp_path), USERPROFILE=str(tmp_path),
               QT_QPA_PLATFORM='offscreen', PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    code = r'''
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QTimer
from medview.splash import SplashScreen
from medview import __version__

app = QApplication([])
s = SplashScreen('medview/resources/app_icon_256.png', __version__)
s.show()
app.processEvents()
assert s.isVisible()
assert s.width() == 660 and s.height() == 400

# Progress eases toward the target instead of jumping.
s.set_progress(0.6, 'Testing')
before = s.progress
for _ in range(60):
    app.processEvents()
    import time
    time.sleep(0.005)
assert 0.0 < s.progress < 0.6, s.progress  # eased, not instant
# Rendering must not fail (exercise the full paint path).
assert not s.grab().isNull()

# finish() closes the splash.
s.finish()
for _ in range(30):
    app.processEvents()
    time.sleep(0.01)
assert not s.isVisible(), 'splash did not close after finish()'
print('OK')
'''
    res = subprocess.run([sys.executable, '-c', code], env=env, cwd=str(Path(__file__).resolve().parents[1]),
                         capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, (res.stdout, res.stderr)
    assert 'Traceback' not in res.stderr


def test_boot_shows_splash_then_main_window(tmp_path):
    env = dict(os.environ, HOME=str(tmp_path), USERPROFILE=str(tmp_path),
               QT_QPA_PLATFORM='offscreen', PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    code = r'''
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
import medview.app as appmod

seen = {}
orig = appmod._create_splash


def spy():
    s = orig()
    seen['splash'] = s
    QTimer.singleShot(3200, lambda: QApplication.instance() and QApplication.instance().quit())
    return s


appmod._create_splash = spy
rc = appmod.main(['medview'])
assert rc == 0
assert seen.get('splash') is not None
# The heavy UI module was imported lazily during boot (by the worker thread).
import sys
assert 'medview.main_window' in sys.modules
print('OK')
'''
    res = subprocess.run([sys.executable, '-c', code], env=env, cwd=str(Path(__file__).resolve().parents[1]),
                         capture_output=True, text=True, timeout=90)
    assert res.returncode == 0, (res.stdout, res.stderr)
    assert 'Traceback' not in res.stderr


def test_app_module_import_stays_light(tmp_path):
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    code = r'''
import sys
import medview.app
assert 'medview.main_window' not in sys.modules, 'main_window must import lazily so the splash appears first'
print('OK')
'''
    res = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True, timeout=40)
    assert res.returncode == 0, (res.stdout, res.stderr)


def test_splash_animates_axial_brain_ct_and_matches_app_themes(tmp_path):
    env = dict(os.environ, HOME=str(tmp_path), USERPROFILE=str(tmp_path),
               QT_QPA_PLATFORM='offscreen', PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    code = r'''
from PySide6.QtWidgets import QApplication
from medview.splash import SplashScreen, _THEMES
from medview import __version__

app = QApplication([])
s = SplashScreen('medview/resources/app_icon_256.png', __version__)
s.show()
app.processEvents()

# The cine animation is backed by the bundled axial brain CT atlas.
assert len(s._frames) >= 24, len(s._frames)
sizes = {(f.width(), f.height()) for f in s._frames}
assert len(sizes) == 1, sizes
side = next(iter(sizes))[0]
assert side > 100, side

# Frame content is a real CT slice (not an empty/blank frame).
def frame_stats(img):
    import numpy as np
    q = img.convertToFormat(img.Format.Format_Grayscale8)
    arr = np.frombuffer(q.constBits(), dtype=np.uint8)
    return int(arr.max()), float(arr.mean())
mn, mean = frame_stats(s._frames[0])
assert mn > 150, ('atlas frame looks blank', mn, mean)

# The animation sweeps through the slice stack (ping-pong).
seen = set()
for k in range(0, 400):
    s._phase = k * 0.05
    seen.add(s._slice_index())
assert len(seen) >= 16, len(seen)
assert min(seen) == 0 and max(seen) == len(s._frames) - 1, (min(seen), max(seen))

# Theme support: both app themes carry the main window's palette.
for name in ('light', 'dark'):
    assert name in _THEMES
    s.set_theme(name)
    assert s._theme_name == name
    app.processEvents()
    assert not s.grab().isNull()
# Light surface uses the app window colour, dark uses the dark surface.
s.set_theme('light')
assert s._theme['bg'].name().lower() == '#f5f7fa', s._theme['bg'].name()
s.set_theme('dark')
assert s._theme['bg'].name().lower() == '#2f333b', s._theme['bg'].name()
print('OK')
'''
    res = subprocess.run([sys.executable, '-c', code], env=env, cwd=str(Path(__file__).resolve().parents[1]),
                         capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, (res.stdout, res.stderr)
    assert 'OK' in res.stdout
