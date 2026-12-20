"""Qt WebEngine end-to-end profile and patient-space comparison checks."""
import json,os,subprocess,sys
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[1]


def test_viewer_profile_and_reference_switch(tmp_path):
    pytest.importorskip('PySide6.QtWebEngineCore')
    code=r'''
import json,numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from medview.widgets.threejs_view import ThreeJSViewWidget
from medview.segmentation.organ_reconstruction import PatientGrid
from medview.segmentation.threejs_mesh_service import MeshBuildOptions
app=QApplication([]);v=ThreeJSViewWidget(mesh_options=MeshBuildOptions(smoothing_iterations=2,target_face_count=None,preserve_volume=False));v.resize(1100,720);v.show()
z,y,x=np.ogrid[:38,:40,:42];mask=(((z-19)*1.5)**2+((y-20)*.8)**2+((x-21)*.8)**2<10**2).astype('uint8');before=mask.copy()
grid=PatientGrid(mask.shape,(.8,.8,1.5),(-20,30,-50),np.eye(3))
result={'webgl':None,'errors':[],'events':[]};state={'phase':0}
v.rendererStatus.connect(lambda s:result.update(webgl=json.loads(s).get('webgl')))
v.viewerError.connect(lambda e:result['errors'].append(e))
def finish():
 result['unchanged']=bool(np.array_equal(mask,before));print(json.dumps(result),flush=True);app.quit()
def js(expr,cb=lambda _:None):v.web_view.page().runJavaScript(expr,cb)
def change(selector,val):
 js("""(()=>{const e=document.querySelector('%s'); if(!e)return false;e.value='%s';e.dispatchEvent(new Event('change',{bubbles:true}));return true;})()"""%(selector,val))
def loaded(*args):
 phase=state['phase'];result['events'].append([phase,*args])
 if phase==0:
  state['phase']=1;QTimer.singleShot(300,lambda:change('.profile-select','high_quality'))
 elif phase==1:
  state['phase']=2
  js("JSON.stringify({profile:document.querySelector('.profile-select').value,qa:document.querySelector('.sdf-qa').textContent,comparison:document.querySelector('.comparison-select').value,slider:!!document.querySelector('.smooth-slider')})",lambda x:result.update(sdf=json.loads(x)))
  QTimer.singleShot(300,lambda:change('.comparison-select','reference'))
 elif phase==2:
  state['phase']=3
  js("JSON.stringify({profile:document.querySelector('.profile-select').value,comparison:document.querySelector('.comparison-select').value})",lambda x:result.update(reference=json.loads(x)))
  QTimer.singleShot(300,lambda:change('.comparison-select','refined'))
 elif phase==3:
  state['phase']=4
  js("JSON.stringify({profile:document.querySelector('.profile-select').value,comparison:document.querySelector('.comparison-select').value})",lambda x:result.update(refined=json.loads(x)))
  QTimer.singleShot(300,lambda:change('.profile-select','legacy'))
 elif phase==4:
  state['phase']=5
  js("JSON.stringify({profile:document.querySelector('.profile-select').value,slider:!!document.querySelector('.smooth-slider'),comparison:!!document.querySelector('.comparison-select')})",lambda x:(result.update(legacy=json.loads(x)),finish()))
v.meshLoaded.connect(loaded)
QTimer.singleShot(350,lambda:v.add_organ_mask(mask,grid,organ_id='liver',name='Liver',color='#e87946',opacity=1))
QTimer.singleShot(30000,finish);app.exec();v.shutdown_background()
'''
    env=dict(os.environ,HOME=str(tmp_path),USERPROFILE=str(tmp_path),QT_QPA_PLATFORM='offscreen',QTWEBENGINE_DISABLE_SANDBOX='1',QTWEBENGINE_CHROMIUM_FLAGS='--no-sandbox --use-gl=angle --use-angle=swiftshader --enable-unsafe-swiftshader',PYTHONPATH=os.pathsep.join([str(ROOT),str(ROOT/'ai_service')]))
    p=subprocess.run([sys.executable,'-c',code],env=env,cwd=ROOT,capture_output=True,text=True,timeout=38)
    assert p.returncode==0,p.stderr
    lines=[s for s in p.stdout.splitlines() if s.startswith('{')]
    assert lines,p.stderr
    r=json.loads(lines[-1])
    if r['webgl'] is False:pytest.skip('Headless WebGL unavailable')
    assert r['webgl'] is True and r['unchanged'] and not r['errors'],r
    assert r['sdf']['profile']=='high_quality' and not r['sdf']['slider'] and 'field Dice' in r['sdf']['qa'],r
    assert r['reference']=={'profile':'high_quality','comparison':'reference'},r
    assert r['refined']['comparison']=='refined',r
    assert r['legacy']=={'profile':'legacy','slider':True,'comparison':False},r
    assert len(r['events'])==5,r


def test_transfer_commit_and_failed_parse_keep_old_reference():
    from types import SimpleNamespace
    from medview.widgets.threejs_view import ThreeJSViewWidget
    revoked=[];events=[];saved=SimpleNamespace(metadata={'sdf_qa':{'sigma_mm':.5}})
    host=SimpleNamespace(_pending_transfers={'x':(2,'new','new-ref',saved,b'glb')},
        _organ_versions={'x':2},_mesh_paths={'x':'old'},_reference_paths={'x':'old-ref'},
        _sdf_assets={'x':object()},_reference_glbs={},_asset_server=SimpleNamespace(revoke_mesh=revoked.append),
        _sent_options={'x':(2,'opts')},_sent_profiles={'x':(2,'high_quality')},
        _viewer_confirmed={},_displayed_options={},_displayed_profiles={},_displayed_sigma={},_displayed_compute_backends={},
        _organ_items={'x':{'name':'Liver'}},statusMessage=SimpleNamespace(emit=events.append),
        _send_to_page=lambda *x:events.append(x))
    ThreeJSViewWidget._on_mesh_displayed(host,'x',9,10)
    assert set(revoked)=={'old','old-ref'} and host._mesh_paths['x']=='new'
    assert host._reference_paths['x']=='new-ref' and host._sdf_assets['x'] is saved
    assert host._displayed_profiles['x']=='high_quality'
    host._pending_transfers['x']=(3,'bad','bad-ref',object(),b'glb')
    host._organ_items['x']['pipeline_profile']='ultra_quality'
    host._discard_pending_transfer=lambda key:ThreeJSViewWidget._discard_pending_transfer(host,key)
    ThreeJSViewWidget._on_viewer_error(host,'x: invalid GLB')
    assert {'bad','bad-ref'}<=set(revoked)
    assert host._mesh_paths['x']=='new' and host._reference_paths['x']=='new-ref'
    assert host._organ_items['x']['pipeline_profile']=='high_quality'
    assert any(isinstance(e,tuple) and e[0]=='smoothingBuildFailed' for e in events)


def test_cancelled_profile_is_superseded_by_latest(tmp_path):
    pytest.importorskip('PySide6.QtWebEngineCore')
    code=r'''
import json,time,numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from medview.widgets.threejs_view import ThreeJSViewWidget
from medview.segmentation.organ_reconstruction import PatientGrid
from medview.segmentation.threejs_mesh_service import MeshBuildOptions
import medview.segmentation.engine3d.sdf_viewer_adapter as adapter
original=adapter.build_sdf_viewer_assets
def delayed(*args,**kwargs):
 for _ in range(10):
  time.sleep(.03)
  if kwargs.get('progress'):kwargs['progress'](0,8,'Waiting for cancellation')
 return original(*args,**kwargs)
adapter.build_sdf_viewer_assets=delayed
app=QApplication([]);v=ThreeJSViewWidget(mesh_options=MeshBuildOptions(smoothing_iterations=0,target_face_count=None,preserve_volume=False));v.resize(900,650);v.show()
mask=np.zeros((25,25,25),np.uint8);mask[5:20,6:19,7:18]=1;before=mask.copy();grid=PatientGrid(mask.shape,(1,1,1),(0,0,0),np.eye(3))
result={'loads':0,'webgl':None,'error':[]};v.rendererStatus.connect(lambda s:result.update(webgl=json.loads(s).get('webgl')));v.viewerError.connect(lambda s:result['error'].append(s))
def finish():
 result['unchanged']=bool(np.array_equal(mask,before));print(json.dumps(result),flush=True);app.quit()
def loaded(*_):
 result['loads']+=1
 if result['loads']==1:
  QTimer.singleShot(50,lambda:v.set_organ_profile('organ','preview'))
  QTimer.singleShot(140,lambda:v.set_organ_profile('organ','ultra_quality'))
 else:
  v.web_view.page().runJavaScript("document.querySelector('.profile-select').value",lambda x:(result.update(profile=x),finish()))
v.meshLoaded.connect(loaded)
QTimer.singleShot(300,lambda:v.add_organ_mask(mask,grid,organ_id='organ',name='Organ'))
QTimer.singleShot(15000,finish);app.exec();v.shutdown_background()
'''
    env=dict(os.environ,HOME=str(tmp_path),USERPROFILE=str(tmp_path),QT_QPA_PLATFORM='offscreen',QTWEBENGINE_DISABLE_SANDBOX='1',QTWEBENGINE_CHROMIUM_FLAGS='--no-sandbox --use-gl=angle --use-angle=swiftshader --enable-unsafe-swiftshader',PYTHONPATH=os.pathsep.join([str(ROOT),str(ROOT/'ai_service')]))
    p=subprocess.run([sys.executable,'-c',code],env=env,cwd=ROOT,capture_output=True,text=True,timeout=22)
    assert p.returncode==0,p.stderr
    lines=[s for s in p.stdout.splitlines() if s.startswith('{')];assert lines,p.stderr
    r=json.loads(lines[-1])
    if r['webgl'] is False:pytest.skip('Headless WebGL unavailable')
    assert r['webgl'] is True and r['profile']=='ultra_quality' and r['loads']==2 and r['unchanged'] and not r['error'],r


def test_sdf_sigma_slider_rebuilds_and_warns(tmp_path):
    pytest.importorskip('PySide6.QtWebEngineCore')
    code=r'''
import json,numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from medview.widgets.threejs_view import ThreeJSViewWidget
from medview.segmentation.organ_reconstruction import PatientGrid
from medview.segmentation.threejs_mesh_service import MeshBuildOptions
app=QApplication([]);v=ThreeJSViewWidget(mesh_options=MeshBuildOptions(smoothing_iterations=0,target_face_count=None,preserve_volume=False));v.resize(900,650);v.show()
z,y,x=np.ogrid[:30,:32,:34];mask=(((z-15)/9)**2+((y-16)/10)**2+((x-17)/11)**2<1).astype('uint8');before=mask.copy();grid=PatientGrid(mask.shape,(1,1,1),(7,-10,21),np.eye(3));result={'webgl':None,'error':[],'loads':0}
v.rendererStatus.connect(lambda s:result.update(webgl=json.loads(s).get('webgl')));v.viewerError.connect(lambda s:result['error'].append(s))
def finish():
 result['unchanged']=bool(np.array_equal(mask,before));print(json.dumps(result),flush=True);app.quit()
def loaded(*_):
 result['loads']+=1
 if result['loads']==1:
  QTimer.singleShot(100,lambda:v.set_organ_profile('a','high_quality'))
 elif result['loads']==2:
  QTimer.singleShot(100,lambda:v.web_view.page().runJavaScript("(()=>{let e=document.querySelector('.sdf-sigma-slider'); e.value='2'; e.dispatchEvent(new Event('change',{bubbles:true}));})()"))
 else:
  result['reference_reused']=v._sdf_assets['a'].metadata['sdf_qa']['reference_reused_from_glb']
  v.web_view.page().runJavaScript("JSON.stringify({value:document.querySelector('.sdf-sigma-slider').value,disabled:document.querySelector('.sdf-sigma-slider').disabled,qa:document.querySelector('.sdf-qa').textContent,warnings:document.querySelector('.organ-warning').textContent})",lambda s:(result.update(ui=json.loads(s)),finish()))
v.meshLoaded.connect(loaded)
QTimer.singleShot(300,lambda:v.add_organ_mask(mask,grid,organ_id='a',name='Organ'))
QTimer.singleShot(22000,finish);app.exec();v.shutdown_background()
'''
    env=dict(os.environ,HOME=str(tmp_path),USERPROFILE=str(tmp_path),QT_QPA_PLATFORM='offscreen',QTWEBENGINE_DISABLE_SANDBOX='1',QTWEBENGINE_CHROMIUM_FLAGS='--no-sandbox --use-gl=angle --use-angle=swiftshader --enable-unsafe-swiftshader',PYTHONPATH=os.pathsep.join([str(ROOT),str(ROOT/'ai_service')]))
    p=subprocess.run([sys.executable,'-c',code],env=env,cwd=ROOT,capture_output=True,text=True,timeout=28)
    assert p.returncode==0,p.stderr
    lines=[s for s in p.stdout.splitlines() if s.startswith('{')];assert lines,p.stderr
    r=json.loads(lines[-1])
    if r['webgl'] is False:pytest.skip('Headless WebGL unavailable')
    assert r['webgl'] is True and r['loads']==3 and r['unchanged'] and not r['error'],r
    assert r['reference_reused'] and r['ui']['value']=='2' and not r['ui']['disabled'],r
    assert '2.00 mm' in r['ui']['qa'] and 'mesh volume vs mask' in r['ui']['qa'],r
    assert 'Strong SDF smoothing' in r['ui']['warnings'],r


def test_failed_sigma_rebuild_restores_previous_surface_and_control(tmp_path):
    pytest.importorskip('PySide6.QtWebEngineCore')
    code=r'''
import json,numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from medview.widgets.threejs_view import ThreeJSViewWidget
from medview.segmentation.organ_reconstruction import PatientGrid
from medview.segmentation.threejs_mesh_service import MeshBuildOptions
import medview.segmentation.engine3d.sdf_viewer_adapter as a
original=a.build_sdf_viewer_assets
def fail(*args,**kwargs):
 if kwargs.get('sigma_mm')==2.0: raise ValueError('simulated smoothing failure')
 return original(*args,**kwargs)
a.build_sdf_viewer_assets=fail
app=QApplication([]);v=ThreeJSViewWidget(mesh_options=MeshBuildOptions(smoothing_iterations=0,target_face_count=None,preserve_volume=False));v.resize(900,650);v.show()
mask=np.zeros((24,24,24),np.uint8);mask[5:19,5:19,5:19]=1;grid=PatientGrid(mask.shape,(1,1,1),(0,0,0),np.eye(3));r={'webgl':None,'loads':0,'error':None};v.rendererStatus.connect(lambda s:r.update(webgl=json.loads(s).get('webgl')))
def finish():print(json.dumps(r),flush=True);app.quit()
def failed(msg):
 r['error']=msg
 def check():
  r['profile']=v._organ_items['a']['pipeline_profile'];r['sigma']=v._organ_items['a']['sdf_sigma_mm'];r['reference_present']=bool(v._reference_paths.get('a'))
  v.web_view.page().runJavaScript("JSON.stringify({value:document.querySelector('.sdf-sigma-slider').value,disabled:document.querySelector('.sdf-sigma-slider').disabled})",lambda s:(r.update(ui=json.loads(s)),finish()))
 QTimer.singleShot(500,check)
v.viewerError.connect(failed)
def loaded(*_):
 r['loads']+=1
 if r['loads']==1:QTimer.singleShot(100,lambda:v.set_organ_profile('a','high_quality'))
 elif r['loads']==2:QTimer.singleShot(100,lambda:v.web_view.page().runJavaScript("(()=>{let e=document.querySelector('.sdf-sigma-slider');e.value='2';e.dispatchEvent(new Event('change',{bubbles:true}));})()"))
v.meshLoaded.connect(loaded)
QTimer.singleShot(300,lambda:v.add_organ_mask(mask,grid,organ_id='a',name='Organ'))
QTimer.singleShot(18000,finish);app.exec();v.shutdown_background()
'''
    env=dict(os.environ,HOME=str(tmp_path),USERPROFILE=str(tmp_path),QT_QPA_PLATFORM='offscreen',QTWEBENGINE_DISABLE_SANDBOX='1',QTWEBENGINE_CHROMIUM_FLAGS='--no-sandbox --use-gl=angle --use-angle=swiftshader --enable-unsafe-swiftshader',PYTHONPATH=os.pathsep.join([str(ROOT),str(ROOT/'ai_service')]))
    p=subprocess.run([sys.executable,'-c',code],env=env,cwd=ROOT,capture_output=True,text=True,timeout=25)
    assert p.returncode==0,p.stderr
    lines=[s for s in p.stdout.splitlines() if s.startswith('{')];assert lines,p.stderr
    r=json.loads(lines[-1])
    if r['webgl'] is False:pytest.skip('Headless WebGL unavailable')
    assert r['webgl'] is True and 'simulated smoothing failure' in r['error'],r
    assert r['loads']==2 and r['profile']=='high_quality' and r['sigma']==.5 and r['reference_present'],r
    assert r['ui']=={'value':'0.5','disabled':False},r


def test_original_wireframe_overlay_toggles_without_changing_source(tmp_path):
    pytest.importorskip('PySide6.QtWebEngineCore')
    code=r'''
import json,numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from medview.widgets.threejs_view import ThreeJSViewWidget
from medview.segmentation.organ_reconstruction import PatientGrid
from medview.segmentation.threejs_mesh_service import MeshBuildOptions
app=QApplication([]);v=ThreeJSViewWidget(mesh_options=MeshBuildOptions(smoothing_iterations=0,target_face_count=None,preserve_volume=False));v.resize(1050,700);v.show()
z,y,x=np.ogrid[:32,:34,:36];mask=(((z-16)/10)**2+((y-17)/12)**2+((x-18)/9)**2<1).astype('uint8');before=mask.copy();grid=PatientGrid(mask.shape,(1,1,1),(-40,15,30),np.eye(3));r={'webgl':None,'errors':[],'phase':0}
v.rendererStatus.connect(lambda s:r.update(webgl=json.loads(s).get('webgl')));v.viewerError.connect(lambda s:r['errors'].append(s))
def finish():r['unchanged']=bool(np.array_equal(mask,before));print(json.dumps(r),flush=True);app.quit()
def sample():
 im=v.web_view.grab().toImage();return [im.pixelColor(x,y).rgb() for y in range(150,590,5) for x in range(330,1020,5)]
def loaded(*_):
 if r['phase']==0:r['phase']=1;QTimer.singleShot(100,lambda:v.set_organ_profile('a','high_quality'))
 else:
  r['phase']=2
  def start():
   r['before']=sample()
   v.web_view.page().runJavaScript("(()=>{const e=document.querySelector('.reference-overlay');e.checked=true;e.dispatchEvent(new Event('change',{bubbles:true}));})()")
   QTimer.singleShot(1800,after)
  QTimer.singleShot(500,start)
def after():
 overlay=sample();r['changed']=sum(a!=b for a,b in zip(r.pop('before'),overlay))
 v.web_view.page().runJavaScript("JSON.stringify({checked:document.querySelector('.reference-overlay').checked,disabled:document.querySelector('.reference-overlay').disabled,mode:document.querySelector('.comparison-select').value,status:document.getElementById('scene-status').textContent})",lambda s:r.update(ui=json.loads(s)))
 v.web_view.page().runJavaScript("(()=>{const e=document.querySelector('.reference-overlay');e.checked=false;e.dispatchEvent(new Event('change',{bubbles:true}));})()")
 QTimer.singleShot(600,off)
def off():v.web_view.page().runJavaScript("JSON.stringify({checked:document.querySelector('.reference-overlay').checked,disabled:document.querySelector('.reference-overlay').disabled})",lambda s:(r.update(off=json.loads(s)),finish()))
v.meshLoaded.connect(loaded)
QTimer.singleShot(300,lambda:v.add_organ_mask(mask,grid,organ_id='a',name='Organ',color='#d77155'))
QTimer.singleShot(22000,finish);app.exec();v.shutdown_background()
'''
    env=dict(os.environ,HOME=str(tmp_path),USERPROFILE=str(tmp_path),QT_QPA_PLATFORM='offscreen',QTWEBENGINE_DISABLE_SANDBOX='1',QTWEBENGINE_CHROMIUM_FLAGS='--no-sandbox --use-gl=angle --use-angle=swiftshader --enable-unsafe-swiftshader',PYTHONPATH=os.pathsep.join([str(ROOT),str(ROOT/'ai_service')]))
    p=subprocess.run([sys.executable,'-c',code],env=env,cwd=ROOT,capture_output=True,text=True,timeout=29)
    assert p.returncode==0,p.stderr
    lines=[s for s in p.stdout.splitlines() if s.startswith('{')];assert lines,p.stderr
    r=json.loads(lines[-1])
    if r['webgl'] is False:pytest.skip('Headless WebGL unavailable')
    assert r['webgl'] is True and r['unchanged'] and not r['errors'],r
    assert r['changed']>50 and r['ui']['checked'] and not r['ui']['disabled'],r
    assert r['ui']['mode']=='refined' and 'Cyan x-ray surface' in r['ui']['status'],r
    assert r['off']=={'checked':False,'disabled':False},r


def test_real_topology_guard_keeps_previous_surface(tmp_path):
    pytest.importorskip('PySide6.QtWebEngineCore')
    code=r'''
import json,numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from medview.widgets.threejs_view import ThreeJSViewWidget
from medview.segmentation.organ_reconstruction import PatientGrid
from medview.segmentation.threejs_mesh_service import MeshBuildOptions
app=QApplication([]);v=ThreeJSViewWidget(mesh_options=MeshBuildOptions(smoothing_iterations=0,target_face_count=None,preserve_volume=False));v.resize(900,650);v.show()
mask=np.zeros((30,30,30),np.uint8);mask[5:20,5:20,5:20]=1;mask[24,24,24]=1;before=mask.copy();grid=PatientGrid(mask.shape,(1,1,1),(0,0,0),np.eye(3));r={'webgl':None,'loads':0,'error':None};old={}
v.rendererStatus.connect(lambda s:r.update(webgl=json.loads(s).get('webgl')))
def finish():r['unchanged']=bool(np.array_equal(mask,before));print(json.dumps(r),flush=True);app.quit()
def failed(msg):
 r['error']=str(msg)
 def check():
  r['asset_retained']=v._sdf_assets.get('a') is old.get('asset')
  v.web_view.page().runJavaScript("JSON.stringify({value:document.querySelector('.sdf-sigma-slider').value,disabled:document.querySelector('.sdf-sigma-slider').disabled})",lambda s:(r.update(ui=json.loads(s)),finish()))
 QTimer.singleShot(400,check)
v.viewerError.connect(failed)
def loaded(*_):
 r['loads']+=1
 if r['loads']==1:QTimer.singleShot(100,lambda:v.set_organ_profile('a','preview'))
 elif r['loads']==2:
  old['asset']=v._sdf_assets['a']
  QTimer.singleShot(100,lambda:v.web_view.page().runJavaScript("(()=>{const e=document.querySelector('.sdf-sigma-slider');e.value='2';e.dispatchEvent(new Event('change',{bubbles:true}));})()"))
v.meshLoaded.connect(loaded)
QTimer.singleShot(300,lambda:v.add_organ_mask(mask,grid,organ_id='a',name='Organ'))
QTimer.singleShot(18000,finish);app.exec();v.shutdown_background()
'''
    env=dict(os.environ,HOME=str(tmp_path),USERPROFILE=str(tmp_path),QT_QPA_PLATFORM='offscreen',QTWEBENGINE_DISABLE_SANDBOX='1',QTWEBENGINE_CHROMIUM_FLAGS='--no-sandbox --use-gl=angle --use-angle=swiftshader --enable-unsafe-swiftshader',PYTHONPATH=os.pathsep.join([str(ROOT),str(ROOT/'ai_service')]))
    p=subprocess.run([sys.executable,'-c',code],env=env,cwd=ROOT,capture_output=True,text=True,timeout=25)
    assert p.returncode==0,p.stderr
    lines=[s for s in p.stdout.splitlines() if s.startswith('{')];assert lines,p.stderr
    r=json.loads(lines[-1])
    if r['webgl'] is False:pytest.skip('Headless WebGL unavailable')
    assert r['webgl'] is True and 'topology or component change' in r['error'],r
    assert r['loads']==2 and r['asset_retained'] and r['unchanged'],r
    assert r['ui']=={'value':'0.2','disabled':False},r


def test_shutdown_releases_stored_source_and_derived_references():
    from types import SimpleNamespace
    from medview.widgets.threejs_view import ThreeJSViewWidget
    closed=[]
    host=SimpleNamespace(_closing=False,_mesh_task=None,_pending_organs={'a':object()},_pending_commands=[object()],
      _mesh_paths={'a':'p'},_reference_paths={'a':'r'},_reference_glbs={'a':b'data'},_pending_transfers={'a':object()},
      _sdf_assets={'a':object()},_organ_items={'a':object()},_organ_versions={'a':1},_viewer_confirmed={'a':1},
      _sent_options={'a':object()},_displayed_options={'a':object()},_sent_profiles={'a':object()},
      _displayed_profiles={'a':object()},_displayed_sigma={'a':1.0},_displayed_compute_backends={'a':'cpu'},_asset_server=SimpleNamespace(close=lambda:closed.append(True)))
    ThreeJSViewWidget.shutdown_background(host)
    assert closed==[True] and host._asset_server is None and host._closing
    for key in ('_organ_items','_sdf_assets','_reference_glbs','_pending_transfers','_mesh_paths','_pending_organs'):
        assert not getattr(host,key)
