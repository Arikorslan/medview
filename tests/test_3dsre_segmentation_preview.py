"""Experimental Three.js entry from the segmentation workspace."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def test_active_organ_snapshots_share_grid_and_reject_stale_selection(tmp_path):
    script = r'''
from types import SimpleNamespace
import numpy as np
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QApplication
from medview.mpr.volume_geometry import VolumeGeometry
from medview.segmentation_model import SegmentDef, SegmentationModel
from medview.widgets.segmentation_dialog import SegmentationDialog
import medview.widgets.threejs_view as module

app = QApplication([])
created = []
class View(QObject):
    removeRequested = Signal(str)
    def __init__(self): super().__init__(); self.calls = []; self.removed = []; self.labelmap_calls = []
    def add_organ_mask(self, mask, grid, **kw): self.calls.append((mask, grid, kw))
    def add_organ_labelmap(self, labels, grid, segments, **kw): self.labelmap_calls.append((labels, grid, segments, kw))
    def remove_organ(self, organ_id): self.removed.append(organ_id)
class Status:
    def showMessage(self, message): self.message = message
class Window(QObject):
    def __init__(self, parent=None, *, mesh_options=None):
        super().__init__(parent)
        self.view = View(); self.opts = mesh_options; self.status = Status()
        self.stopped = False; self.closed = False; created.append(self)
    def show(self): pass
    def raise_(self): pass
    def activateWindow(self): pass
    def statusBar(self): return self.status
    def shutdown_background(self): self.stopped = True
    def close(self): self.closed = True
module.ThreeJSOrganWindow = Window

d = SegmentationDialog([], standalone=False)
shape=(8,9,10)
d._prepared_volume=SimpleNamespace(geometry=VolumeGeometry(shape=shape))
d.seg_model=SegmentationModel(shape)
d.seg_model.segments={1:SegmentDef(1,'Spleen',color='#aa1122'),
                      5:SegmentDef(5,'Liver',color='#993322')}
d.seg_model.active_label=1
d.mask=np.zeros(shape,dtype=np.uint8);d.mask[1:4,2:5,3:6]=1
pending=[]
d._snapshot_arrays_for_export=lambda arrays, callback, **kw: pending.append((arrays,callback))
d.btn_threejs_segment.click()
assert len(pending)==1 and not created
arrays, done=pending.pop()
snapshot=np.array(arrays['mask'],copy=True)
done({'mask':snapshot})
assert len(created)==1
first=created[0]
assert first.opts.preserve_volume is False and first.opts.target_face_count is None
assert first.opts.smoothing_iterations == 22 and first.opts.detail_protection is True
assert first.opts.reject_topology_regression is True
assert first.view.calls[0][2]['name']=='Spleen'
assert first.view.calls[0][2]['organ_id']=='segment-1'
assert first.view.calls[0][1].shape_zyx == shape
assert first.view.calls[0][0] is snapshot
assert 'not synchronized' in first.status.message

d.seg_model.active_label=5
d.mask=np.zeros(shape,dtype=np.uint8);d.mask[3:6,4:7,5:8]=1
d.btn_threejs_segment.click()
a,done=pending.pop();done({'mask':np.array(a['mask'],copy=True)})
assert len(created)==1 and len(first.view.calls)==2
assert first.view.calls[1][2]['organ_id']=='segment-5'
first.view.removeRequested.emit('segment-5')
assert first.view.removed == ['segment-5']
# An in-flight selection change cannot install stale geometry/mask.
d.btn_threejs_segment.click(); a,done=pending.pop()
d.seg_model.active_label=1
import medview.widgets.segmentation_dialog as seg_module
warnings=[]
seg_module.notifications.warning=lambda *args: warnings.append(args)
done({'mask':np.array(a['mask'],copy=True)})
assert len(first.view.calls)==2 and warnings
# The explicit all-segments action snapshots the complete labelmap and sends
# every defined segment to the Three.js batch loader, not only active_label.
d.seg_model.labels[1:4,2:5,3:6]=1
d.seg_model.labels[4:7,5:8,6:9]=5
d.btn_threejs_all_segments.click()
arrays,done=pending.pop(); label_snapshot=np.array(arrays['labels'],copy=True)
done({'labels':label_snapshot})
assert len(first.view.labelmap_calls)==1
loaded_labels, loaded_grid, specs, provenance=first.view.labelmap_calls[0]
assert loaded_labels is label_snapshot and not loaded_labels.flags.writeable
assert loaded_grid.shape_zyx == shape
assert [s['label_value'] for s in specs]==[1,5]
assert [s['name'] for s in specs]==['Spleen','Liver']
assert 'multi-label snapshot' in provenance['input_metadata']['source']
# Explicit shutdown leaves VTK and other 3D paths alone.
d.shutdown_background()
assert first.stopped and first.closed
assert d._threejs_segment_window is None
d.close(); app.processEvents()
print('OK')
'''
    env = dict(os.environ, HOME=str(tmp_path), USERPROFILE=str(tmp_path),
               QT_QPA_PLATFORM='offscreen', QTWEBENGINE_DISABLE_SANDBOX='1',
               PYTHONPATH=str(ROOT))
    result = subprocess.run([sys.executable, '-c', script], env=env, cwd=ROOT,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr[-5000:]
    assert 'OK' in result.stdout
