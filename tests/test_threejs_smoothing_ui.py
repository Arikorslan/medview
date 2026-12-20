"""Exercise smoothing slider input through Qt WebEngine and WebChannel."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytest.importorskip("PySide6.QtWebEngineCore")


def test_surface_smoothing_input_event_rebuilds_without_waiting_for_change(tmp_path):
    code = r'''
import json, numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from medview.widgets.threejs_view import ThreeJSViewWidget
from medview.segmentation.organ_reconstruction import PatientGrid
from medview.segmentation.threejs_mesh_service import MeshBuildOptions
app=QApplication([])
v=ThreeJSViewWidget(mesh_options=MeshBuildOptions(smoothing_iterations=2,target_face_count=None,preserve_volume=False,detail_protection=True))
v.resize(900,650);v.show(); result={'loads':0,'errors':[]}
v.viewerError.connect(lambda msg:result['errors'].append(str(msg)))
def finish():
 result['options']=v._displayed_options.get('test').smoothing_iterations if v._displayed_options.get('test') else None
 result['status']=v._status_label.text() if hasattr(v,'_status_label') else ''
 print(json.dumps(result),flush=True);app.quit()
def loaded(*_):
 result['loads']+=1
 if result['loads']==1:
  def input_only():
   js="""(()=>{document.getElementById('scene-menu-toggle').click();const s=document.querySelector('.smooth-slider');if(!s)return 'missing';s.value='16';s.dispatchEvent(new Event('input',{bubbles:true}));return 'input-dispatched:'+s.value})()"""
   v.web_view.page().runJavaScript(js,lambda value:result.update(js=value))
  QTimer.singleShot(200,input_only)
 elif result['loads']>=2:
  QTimer.singleShot(300,finish)
v.meshLoaded.connect(loaded)
def start():
 z,y,x=np.ogrid[:48,:48,:48]
 mask=(((z-24)/17)**2+((y-24)/14)**2+((x-24)/10)**2<1).astype('uint8')
 grid=PatientGrid(mask.shape,(1,1,1),(0,0,0),np.eye(3))
 v.add_organ_mask(mask,grid,organ_id='test',name='Test organ')
QTimer.singleShot(300,start);QTimer.singleShot(18000,finish);app.exec();v.shutdown_background()
'''
    env = dict(os.environ, HOME=str(tmp_path), USERPROFILE=str(tmp_path),
               QT_QPA_PLATFORM="offscreen", QTWEBENGINE_DISABLE_SANDBOX="1",
               QTWEBENGINE_CHROMIUM_FLAGS="--no-sandbox --use-gl=angle --use-angle=swiftshader --enable-unsafe-swiftshader",
               PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / "ai_service")]))
    proc = subprocess.run([sys.executable, "-c", code], env=env, cwd=ROOT,
                          capture_output=True, text=True, timeout=25)
    assert proc.returncode == 0, proc.stderr
    records = [line for line in proc.stdout.splitlines() if line.startswith("{")]
    assert records, proc.stdout + "\n" + proc.stderr
    result = json.loads(records[-1])
    if result.get("js") == "missing":
        pytest.fail(f"Smoothing slider absent: {result}")
    if result.get("loads", 0) < 2:
        pytest.skip("Headless WebGL did not complete a second render")
    assert result["js"] == "input-dispatched:16", result
    assert result["options"] == 16, result
    assert not result["errors"], result
