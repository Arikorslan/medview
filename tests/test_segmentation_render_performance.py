"""Ensure many-label slice and cursor optimizations preserve display output."""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def test_many_label_compositing_and_scaled_image_cache(tmp_path):
    script = r'''
import numpy as np
from types import SimpleNamespace
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication
from medview.widgets.segmentation_dialog import SegmentationDialog, _MaskSliceView

app = QApplication([])
class Harness:
    _compose_multi = SegmentationDialog._compose_multi
    _mask_contour = SegmentationDialog._mask_contour
    def _overlay_mode(self): return self.mode
class LegacyCount(dict):
    def __len__(self): return 0
rng=np.random.default_rng(18)
labels=rng.choice([0,0,0,1,5,9], size=(7,9,11)).astype(np.uint8)
mask=np.zeros_like(labels); mask[1:4,2:5,3:8]=1
segments={i:SimpleNamespace(visible=(i != 9),color='#d17a31',opacity=0.35) for i in range(1,50)}
h=Harness(); h._wc=40.; h._ww=400.; h._invert=False; h.mask=mask
h.seg_model=SimpleNamespace(labels=labels, active_label=5, segments=segments)
def data(q):
    return bytes(q.constBits())
for mode in ('Fill + Contour','Fill only','Contour only'):
 h.mode=mode
 for axis,index,shape in [('axial',2,(9,11)),('coronal',3,(7,11)),('sagittal',4,(7,9))]:
  base=rng.integers(-200,600,size=shape,dtype=np.int16)
  h.seg_model.segments=segments
  a=data(h._compose_multi(base,index,axis,0.8))
  h.seg_model.segments=LegacyCount(segments)
  b=data(h._compose_multi(base,index,axis,0.8))
  assert a==b, (mode,axis)
# Repeated cursor/pan repaints reuse the already resampled image.
v=_MaskSliceView('test',QColor('red')); v.resize(420,360); v.show(); app.processEvents()
img=QImage(100,80,QImage.Format.Format_RGB32); img.fill(QColor('gray'))
v.set_image(img,30,40)
orig=v._transformed_pixmap_and_crosshair; calls=[]
def wrapped(*a,**kw): calls.append(1); return orig(*a,**kw)
v._transformed_pixmap_and_crosshair=wrapped
v._update_scaled(); v._pan_x=10; v._update_scaled(); assert len(calls)==0
v._zoom_factor=1.5; v._update_scaled(); assert len(calls)==1
v._update_scaled(); assert len(calls)==1
v._view_rotation=90; v._update_scaled(); assert len(calls)==2
v.close()
'''
    env = os.environ.copy()
    env['QT_QPA_PLATFORM'] = 'offscreen'
    env['PYTHONPATH'] = os.pathsep.join([str(ROOT), str(ROOT / 'ai_service'), env.get('PYTHONPATH', '')])
    subprocess.run([sys.executable, '-c', script], cwd=ROOT, env=env, check=True, timeout=40)


def test_crosshair_drag_coalesces_expensive_refreshes():
    script = r'''
import time
import numpy as np
from PySide6.QtWidgets import QApplication
from medview.widgets.segmentation_dialog import SegmentationDialog
app=QApplication([])
d=SegmentationDialog([],standalone=False)
d.volume=np.zeros((10,20,30),dtype=np.float32)
for v in (d.axial,d.coronal,d.sagittal): v.slider.setRange(0,29)
d.axial.slider.setValue(4)
d.axial._image_size=(30,20)
d._record_freehand_point=lambda *args: False
d._maybe_brush=lambda *args: None
calls=[]
d._refresh_all=lambda *args,**kwargs: calls.append(d._seed)
for x in range(10): d._on_axial_pick(x,5)
assert d._seed == (4,5,9)
assert not calls
end=time.monotonic()+0.3
while time.monotonic()<end and not calls:
 app.processEvents();time.sleep(0.003)
assert calls==[(4,5,9)], calls
d.close();app.processEvents()
'''
    env = os.environ.copy()
    env['QT_QPA_PLATFORM'] = 'offscreen'
    env['PYTHONPATH'] = os.pathsep.join([str(ROOT), str(ROOT / 'ai_service'), env.get('PYTHONPATH', '')])
    subprocess.run([sys.executable, '-c', script], cwd=ROOT, env=env, check=True, timeout=40)
