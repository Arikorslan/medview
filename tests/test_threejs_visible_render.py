"""End-to-end QtWebEngine GLB display; software WebGL is sufficient for CI."""
import json, os, subprocess, sys
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[1]
pytest.importorskip('PySide6.QtWebEngineCore')


def test_synthetic_surface_is_visible_and_camera_preset_changes_view(tmp_path):
    code=r'''
import json, numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from medview.widgets.threejs_view import ThreeJSViewWidget
from medview.segmentation.organ_reconstruction import PatientGrid
from medview.segmentation.threejs_mesh_service import MeshBuildOptions
app=QApplication([]);v=ThreeJSViewWidget(mesh_options=MeshBuildOptions(smoothing_iterations=2,target_face_count=None,preserve_volume=False));v.resize(900,650);v.show()
result={'loaded':False,'webgl':None,'error':None}
original=None
v.rendererStatus.connect(lambda s: result.update(webgl=json.loads(s).get('webgl')))
v.viewerError.connect(lambda s:result.update(error=s))
def finish():
 print(json.dumps(result),flush=True);app.quit()
def loaded(*args):
 result['loaded']=True
 def capture():
  global original
  image=v.web_view.grab().toImage()
  original=[image.pixelColor(x,y).rgb() for y in range(150,550,10) for x in range(320,850,10)]
  result['red_pixels']=sum(1 for y in range(150,550,10) for x in range(320,850,10)
      if (lambda c:c.red()>120 and c.red()>c.green()*1.12 and c.red()>c.blue()*1.4)(image.pixelColor(x,y)))
  v.web_view.page().runJavaScript("""(()=>{const c=document.querySelector('canvas');c.setPointerCapture=()=>{};c.releasePointerCapture=()=>{};const ev=(type,x,y)=>new PointerEvent(type,{pointerId:1,pointerType:'mouse',button:0,buttons:type==='pointerup'?0:1,clientX:x,clientY:y,bubbles:true});c.dispatchEvent(ev('pointerdown',500,300));document.dispatchEvent(ev('pointermove',590,340));document.dispatchEvent(ev('pointerup',590,340));})()""")
  QTimer.singleShot(800,after)
 def after():
  image=v.web_view.grab().toImage()
  changed=[image.pixelColor(x,y).rgb() for y in range(150,550,10) for x in range(320,850,10)]
  result['changed_pixels']=sum(a!=b for a,b in zip(original,changed))
  v.web_view.page().runJavaScript("""(()=>{const d=document.getElementById('scene-controls'),b=document.getElementById('scene-menu-toggle'),v=document.getElementById('viewport');const r={count:document.getElementById('organ-count').textContent,emptyHidden:document.getElementById('empty-state').hidden,resources:performance.getEntriesByType('resource').map(x=>x.name.split('/').pop()),initialHidden:d.hidden,initialExpanded:b.getAttribute('aria-expanded'),viewportWidth:v.getBoundingClientRect().width,bodyWidth:document.body.clientWidth};b.click();r.open=!d.hidden;r.expanded=b.getAttribute('aria-expanded');r.hasOrgan=!!d.querySelector('.organ-card');r.hasOpacity=!!d.querySelector('.opacity-control input');r.hasProjection=!!d.querySelector('#camera-projection');document.dispatchEvent(new KeyboardEvent('keydown',{key:'Escape',bubbles:true}));r.escaped=d.hidden&&b.getAttribute('aria-expanded')==='false';b.click();document.getElementById('scene-menu-close').click();r.closeButton=d.hidden;return JSON.stringify(r)})()""",lambda text:(result.update(ui=json.loads(text)),finish()))
 QTimer.singleShot(1000,capture)
v.meshLoaded.connect(loaded)
def start():
 z,y,x=np.ogrid[:40,:40,:40];mask=(((z-20)/12)**2+((y-20)/15)**2+((x-20)/10)**2<1).astype('uint8')
 grid=PatientGrid(mask.shape,(1,1,1),(0,0,0),np.eye(3))
 v.add_organ_mask(mask,grid,organ_id='test',name='Test organ',color='#e87946',opacity=1)
QTimer.singleShot(500,start);QTimer.singleShot(18000,finish);app.exec();v.shutdown_background()
'''
    env=dict(os.environ,HOME=str(tmp_path),USERPROFILE=str(tmp_path),QT_QPA_PLATFORM='offscreen',
             QTWEBENGINE_DISABLE_SANDBOX='1',QTWEBENGINE_CHROMIUM_FLAGS='--no-sandbox --use-gl=angle --use-angle=swiftshader --enable-unsafe-swiftshader',
             PYTHONPATH=os.pathsep.join([str(ROOT),str(ROOT/'ai_service')]))
    p=subprocess.run([sys.executable,'-c',code],env=env,cwd=ROOT,capture_output=True,text=True,timeout=28)
    assert p.returncode==0,p.stderr
    lines=[line for line in p.stdout.splitlines() if line.startswith('{')]
    assert lines,p.stdout+'\n'+p.stderr
    result=json.loads(lines[-1])
    if result['webgl'] is False:
        pytest.skip('Headless environment cannot create WebGL')
    assert result['webgl'] is True, result
    assert result['loaded'] and not result['error'],result
    assert result['red_pixels']>100,result
    assert result['changed_pixels']>100,result
    assert result['ui']['count']=='1' and result['ui']['emptyHidden'] is True,result
    assert result['ui']['initialHidden'] and result['ui']['initialExpanded']=='false',result
    assert result['ui']['viewportWidth'] >= result['ui']['bodyWidth']-1,result
    assert result['ui']['open'] and result['ui']['expanded']=='true' and result['ui']['hasOrgan'] and result['ui']['hasOpacity'] and result['ui']['hasProjection'],result
    assert result['ui']['escaped'] and result['ui']['closeButton'],result
    assert 'viewer.bundle.js' in result['ui']['resources'],result
    assert 'viewer.js' not in result['ui']['resources'] and 'three.module.js' not in result['ui']['resources'],result


def test_icon_strokes_are_thin():
    from medview.icons import _svg
    assert "stroke-width='1.2'" in _svg("<path d='M1 1L2 2'/>")
