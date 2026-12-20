"""Source-grid overlay, patient-space pick and transactional Three.js workspace."""
import json,os,subprocess,sys
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[1]


def test_four_view_snapshot_and_patient_pick(tmp_path):
    pytest.importorskip('PySide6.QtWebEngineCore')
    code=r'''
import json,numpy as np
from types import SimpleNamespace
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QTimer
from medview.mpr.volume_geometry import VolumeGeometry
from medview.widgets.threejs_workspace import ThreeJSWorkspace
app=QApplication([])
shape=(28,30,32);volume=np.full(shape,40,np.float32)
g=VolumeGeometry(shape=shape,origin=np.array([-20.,40.,-50.]),row_dir=np.array([0.,1.,0.]),col_dir=np.array([-1.,0.,0.]),slice_dir=np.array([.1,0.,1.])/np.sqrt(1.01),spacing_col=.8,spacing_row=1.2,spacing_slice=1.8*np.sqrt(1.01))
prepared=SimpleNamespace(volume=volume,geometry=g,images=[SimpleNamespace(window_center=40,window_width=400)])
w=ThreeJSWorkspace(prepared);w.resize(1100,800);w.show()
mask=np.zeros(shape,np.uint8);mask[4:23,5:25,6:26]=1;before=mask.copy()
r={'errors':[],'webgl':None,'loaded':False}
w.three.viewerError.connect(lambda s:r['errors'].append(s));w.three.rendererStatus.connect(lambda s:r.update(webgl=json.loads(s).get('webgl')))
def finish():
 r['source_unchanged']=bool(np.array_equal(mask,before));print(json.dumps(r),flush=True);app.quit()
def loaded(*args):
 r['loaded']=True;r['mask_installed']=w._mask is mask
 p=g.voxel_to_patient(7,11,17);w.set_patient_point(*p)
 r['indices']=[w.axial.slider.value(),w.coronal.slider.value(),w.sagittal.slider.value()]
 r['outside_before']=r['indices'][:];w.set_patient_point(1e6,1e6,1e6)
 r['outside_after']=[w.axial.slider.value(),w.coronal.slider.value(),w.sagittal.slider.value()]
 r['outside_status']=w.status.text()
 w.mark_stale();r['stale']=w._stale
 r['same_overlay_3d_grid']=w.three._organ_items['active-segment']['mask_zyx'] is w._mask
 r['read_only']=not mask.flags.writeable
 r['slice_sizes']=[list(a._image_size) for a in (w.axial,w.coronal,w.sagittal)]
 QTimer.singleShot(150,finish)
w.three.meshLoaded.connect(loaded)
QTimer.singleShot(500,lambda:w.install_snapshot(mask,name='Vertebra',color='#cba480',opacity=.75))
QTimer.singleShot(25000,finish);app.exec();w.shutdown_background()
'''
    env=dict(os.environ,HOME=str(tmp_path),QT_QPA_PLATFORM='offscreen',QTWEBENGINE_DISABLE_SANDBOX='1',QTWEBENGINE_CHROMIUM_FLAGS='--no-sandbox --use-gl=angle --use-angle=swiftshader --enable-unsafe-swiftshader',PYTHONPATH=os.pathsep.join([str(ROOT),str(ROOT/'ai_service')]))
    p=subprocess.run([sys.executable,'-c',code],cwd=ROOT,env=env,text=True,capture_output=True,timeout=32)
    assert p.returncode==0,p.stderr
    lines=[x for x in p.stdout.splitlines() if x.startswith('{')];assert lines,p.stderr
    r=json.loads(lines[-1])
    if r['webgl'] is False:pytest.skip('Headless WebGL unavailable')
    assert r['webgl'] is True and r['loaded'] and not r['errors'],r
    assert r['mask_installed'] and r['same_overlay_3d_grid'] and r['read_only'] and r['source_unchanged'],r
    assert r['indices']==[7,11,17] and r['outside_before']==r['outside_after'],r
    assert 'outside' in r['outside_status'] and r['stale'] and all(min(x)>0 for x in r['slice_sizes']),r


def test_ui_icons_are_colored_in_both_themes(tmp_path):
    code=r'''
import json
from PySide6.QtWidgets import QApplication
from medview import icons
app=QApplication([]);r={}
for theme in ('dark','light'):
 icons.set_theme(theme);image=icons.icon_3d().pixmap(32,32).toImage()
 colors=[image.pixelColor(x,y) for x in range(32) for y in range(32) if image.pixelColor(x,y).alpha()>100]
 assert colors and any(c.red()!=c.green() or c.green()!=c.blue() for c in colors)
 r[theme]=icons.get_theme()
print(json.dumps(r))
'''
    env=dict(os.environ,QT_QPA_PLATFORM='offscreen',PYTHONPATH=os.pathsep.join([str(ROOT),str(ROOT/'ai_service')]))
    p=subprocess.run([sys.executable,'-c',code],cwd=ROOT,env=env,text=True,capture_output=True,timeout=15)
    assert p.returncode==0,p.stderr
    assert json.loads(p.stdout)=={'dark':'dark','light':'light'}


def test_failed_new_snapshot_retains_old_3d_source_and_overlay(tmp_path):
    pytest.importorskip('PySide6.QtWebEngineCore')
    code=r'''
import json,numpy as np
from types import SimpleNamespace
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QTimer
from medview.mpr.volume_geometry import VolumeGeometry
from medview.widgets.threejs_workspace import ThreeJSWorkspace
app=QApplication([]);shape=(24,24,24);g=VolumeGeometry(shape=shape)
p=SimpleNamespace(volume=np.zeros(shape,np.float32),geometry=g,images=[SimpleNamespace(window_center=40,window_width=400)])
w=ThreeJSWorkspace(p);w.show();old=np.zeros(shape,np.uint8);old[5:19,5:19,5:19]=1;new=np.zeros(shape,np.uint8)
r={'webgl':None,'loaded':False};w.three.rendererStatus.connect(lambda s:r.update(webgl=json.loads(s).get('webgl')))
def finish():
 r['old_overlay']=w._mask is old
 r['old_worker_source']=w.three._organ_items.get('active-segment',{}).get('mask_zyx') is old
 r['no_pending']=w._pending is None;r['enabled']=w.update_button.isEnabled() and w.three.isEnabled()
 r['status']=w.status.text();print(json.dumps(r),flush=True);app.quit()
def loaded(*_):
 r['loaded']=True
 QTimer.singleShot(100,lambda:w.install_snapshot(new,name='empty',color='#ffaa22'))
def error(s):
 r['failure']=str(s);QTimer.singleShot(300,finish)
w.three.meshLoaded.connect(loaded);w.three.viewerError.connect(error)
QTimer.singleShot(300,lambda:w.install_snapshot(old,name='bone',color='#ffaa22'))
QTimer.singleShot(24000,finish);app.exec();w.shutdown_background()
'''
    env=dict(os.environ,HOME=str(tmp_path),QT_QPA_PLATFORM='offscreen',QTWEBENGINE_DISABLE_SANDBOX='1',QTWEBENGINE_CHROMIUM_FLAGS='--no-sandbox --use-gl=angle --use-angle=swiftshader --enable-unsafe-swiftshader',PYTHONPATH=os.pathsep.join([str(ROOT),str(ROOT/'ai_service')]))
    p=subprocess.run([sys.executable,'-c',code],cwd=ROOT,env=env,text=True,capture_output=True,timeout=30)
    assert p.returncode==0,p.stderr
    r=json.loads([x for x in p.stdout.splitlines() if x.startswith('{')][-1])
    if r['webgl'] is False:pytest.skip('Headless WebGL unavailable')
    assert r['loaded'] and r.get('failure') and r['old_overlay'] and r['old_worker_source'] and r['no_pending'] and r['enabled'],r
    assert 'retained' in r['status']


def test_main_window_rail_opens_workspace_and_loads_active_snapshot(tmp_path):
    pytest.importorskip('PySide6.QtWebEngineCore')
    code=r'''
import json,numpy as np
from types import SimpleNamespace
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QTimer
from medview.mpr.volume_geometry import VolumeGeometry
from medview.main_window import MainWindow
app=QApplication([]);m=MainWindow();m.resize(1200,800);m.show()
shape=(24,26,28);mask=np.zeros(shape,np.uint8);mask[5:19,6:20,7:21]=1
g=VolumeGeometry(shape=shape);image=SimpleNamespace(window_center=40,window_width=400,photometric='MONOCHROME2')
p=SimpleNamespace(volume=np.zeros(shape,np.float32),geometry=g,images=[image])
model=SimpleNamespace(active_label=1,segments={1:SimpleNamespace(name='Vertebra',color='#cca080',opacity=.8)})
seg=SimpleNamespace(mask=mask,_prepared_volume=p,seg_model=model,_wc=40.,_ww=400.)
seg._snapshot_arrays_for_export=lambda arrays,cb,**kwargs:cb({'mask':arrays['mask'].copy()})
series=SimpleNamespace(images=[image,image]);m._current_series=series;m._seg_tab_widget=seg;m._seg_tab_series_id=id(series);m._ensure_seg_tab=lambda:None
r={'webgl':None,'errors':[]}
def finish():
 w=m._slicer_tab_widget;r['tab_count']=m.center_tabs.count();r['index']=m.center_tabs.currentIndex()
 r['loaded']=w is not None and w._mask is not None
 if w is not None:
  r['snapshot_name']=w.three._organ_items['active-segment']['name'];r['snapshot_equal']=bool(np.array_equal(w._mask,mask));r['grid_match']=w.geometry is g
  w.shutdown_background()
 print(json.dumps(r),flush=True);m._seg_tab_widget=None;m._current_series=None;m.close();app.quit()
def start():
 m.rail_btn_3d.click();w=m._slicer_tab_widget
 if w is None:
  r['placeholder']=m._slicer_placeholder.text();finish();return
 w.three.rendererStatus.connect(lambda s:r.update(webgl=json.loads(s).get('webgl')))
 w.three.viewerError.connect(lambda s:r['errors'].append(s))
 w.three.meshLoaded.connect(lambda *_:QTimer.singleShot(100,finish))
 w.update_button.click()
QTimer.singleShot(350,start);QTimer.singleShot(22000,finish);app.exec()
'''
    env=dict(os.environ,HOME=str(tmp_path),USERPROFILE=str(tmp_path),QT_QPA_PLATFORM='offscreen',QTWEBENGINE_DISABLE_SANDBOX='1',QTWEBENGINE_CHROMIUM_FLAGS='--no-sandbox --use-gl=angle --use-angle=swiftshader --enable-unsafe-swiftshader',PYTHONPATH=os.pathsep.join([str(ROOT),str(ROOT/'ai_service')]))
    p=subprocess.run([sys.executable,'-c',code],cwd=ROOT,env=env,text=True,capture_output=True,timeout=29)
    assert p.returncode==0,p.stderr
    lines=[x for x in p.stdout.splitlines() if x.startswith('{')];assert lines,p.stderr
    r=json.loads(lines[-1])
    if r['webgl'] is False:pytest.skip('Headless WebGL unavailable')
    assert r['webgl'] is True and r['tab_count']==4 and r['index']==3 and r['loaded'] and not r['errors'],r
    assert r['snapshot_name']=='Vertebra' and r['snapshot_equal'] and r['grid_match'],r


def test_textured_surface_and_cutaway_follow_current_slice(tmp_path):
    pytest.importorskip('PySide6.QtWebEngineCore')
    code=r'''
import json,numpy as np
from types import SimpleNamespace
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QTimer
from medview.mpr.volume_geometry import VolumeGeometry
from medview.widgets.threejs_workspace import ThreeJSWorkspace
app=QApplication([]);shape=(30,32,34);z,y,x=np.indices(shape);vol=(3*x+2*y+z).astype(np.float32)
mask=np.zeros(shape,np.uint8);mask[4:26,5:27,6:28]=1;before=vol.copy()
g=VolumeGeometry(shape=shape);p=SimpleNamespace(volume=vol,geometry=g,images=[SimpleNamespace(window_center=80,window_width=160,photometric='MONOCHROME2')])
w=ThreeJSWorkspace(p);w.resize(1100,800);w.show();r={'error':[],'webgl':None,'phase':0}; state={}
w.three.viewerError.connect(lambda s:r['error'].append(s));w.three.rendererStatus.connect(lambda s:r.update(webgl=json.loads(s).get('webgl')))
def finish():
 r['unchanged']=bool(np.array_equal(vol,before));print(json.dumps(r),flush=True);app.quit()
def inspect():
 w.three.web_view.page().runJavaScript('JSON.stringify(window.__medviewCutawayStatus)',check)
def check(data):
 status=json.loads(data or '{}')
 if r['phase']==0 and status.get('enabled'):
  r['first']=status;r['phase']=0.5
  def after_render():
   img=w.three.web_view.grab().toImage();after=[img.pixelColor(xx,yy).rgb() for yy in range(0,img.height(),4) for xx in range(0,img.width(),4)]
   r['changed_pixels']=sum(a!=b for a,b in zip(state['before_pixels'],after))
   r['phase']=1;w.axial.slider.setValue(12);QTimer.singleShot(400,inspect)
  QTimer.singleShot(800,after_render)
 elif r['phase']==1 and status.get('enabled') and status.get('sliceIndex')==12:
  r['second']=status;r['phase']=2;w.cutaway_checkbox.setChecked(False);QTimer.singleShot(200,inspect)
 elif r['phase']==2 and not status.get('enabled'):
  r['cleared']=True;finish()
 else:QTimer.singleShot(250,inspect)
def loaded(*_):
 key=w.three._mesh_paths['active-segment'];payload=w.three._asset_server.mesh_bytes(key)
 import struct
 n=struct.unpack_from('<I',payload,12)[0];header=json.loads(payload[20:20+n])
 r['vertex_color']='COLOR_0' in header['meshes'][0]['primitives'][0]['attributes']
 r['samples']=w.three._pending_transfers.get('active-segment') is None
 w.three.set_camera_preset('superior')
 def begin_cut():
  img=w.three.web_view.grab().toImage();r['dimensions']=[img.width(),img.height()];state['before_pixels']=[img.pixelColor(xx,yy).rgb() for yy in range(0,img.height(),4) for xx in range(0,img.width(),4)]
  w.cutaway_checkbox.setChecked(True);QTimer.singleShot(350,inspect)
 QTimer.singleShot(700,begin_cut)
w.three.meshLoaded.connect(loaded)
QTimer.singleShot(400,lambda:w.install_snapshot(mask,name='Organ',color='#cc9966'))
QTimer.singleShot(20000,finish);app.exec();w.shutdown_background()
'''
    env=dict(os.environ,HOME=str(tmp_path),QT_QPA_PLATFORM='offscreen',QTWEBENGINE_DISABLE_SANDBOX='1',QTWEBENGINE_CHROMIUM_FLAGS='--no-sandbox --use-gl=angle --use-angle=swiftshader --enable-unsafe-swiftshader',PYTHONPATH=os.pathsep.join([str(ROOT),str(ROOT/'ai_service')]))
    p=subprocess.run([sys.executable,'-c',code],cwd=ROOT,env=env,text=True,capture_output=True,timeout=27)
    assert p.returncode==0,p.stderr
    lines=[x for x in p.stdout.splitlines() if x.startswith('{')];assert lines,p.stderr
    r=json.loads(lines[-1])
    if r['webgl'] is False:pytest.skip('Headless WebGL unavailable')
    assert r['webgl'] is True and not r['error'] and r['unchanged'] and r.get('vertex_color'),r
    assert r['first']['sliceIndex']==15 and r['second']['sliceIndex']==12 and r.get('cleared'),r
    assert r['first']['clippedMeshes']>=1 and r['changed_pixels']>30,r
