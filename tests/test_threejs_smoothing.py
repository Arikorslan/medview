"""Per-organ smoothing control, source preservation and worker coordination."""
from types import SimpleNamespace
import numpy as np
import pytest
from medview.widgets.threejs_view import ThreeJSViewWidget
from medview.segmentation.threejs_mesh_service import MeshBuildOptions, build_organ_glb
from medview.segmentation.organ_reconstruction import PatientGrid


def test_smoothing_requeues_snapshot_coalesces_and_retains_styles():
    source=np.ones((5,5,5),dtype=np.uint8)
    original=source.copy()
    options=MeshBuildOptions(smoothing_iterations=8, target_face_count=None, preserve_volume=False)
    item={'kind':'mask','name':'Liver','mask_zyx':source,'grid':object(),'options':options,
          'color':'#112233','opacity':0.5,'visible':True}
    events=[]; cancellations=[]
    class Task:
        def cancel(self): cancellations.append(1)
    host=SimpleNamespace(_closing=False,_organ_items={'liver':item},_organ_versions={'liver':1},
      _pending_organs={},_active_organ_id='liver',_mesh_task=Task(),
      _send_to_page=lambda *a:events.append(a),_start_next_mesh=lambda:events.append(('next',)),
      _discard_pending_transfer=lambda key:None,
      statusMessage=SimpleNamespace(emit=lambda *a:events.append(('status',)+a)),
      _color_hex=ThreeJSViewWidget._color_hex, _opacity_value=ThreeJSViewWidget._opacity_value)
    ThreeJSViewWidget._remember_viewer_style(host,'liver','#abcdef',0.8)
    ThreeJSViewWidget._remember_viewer_visibility(host,'liver',False)
    ThreeJSViewWidget.set_organ_smoothing(host,'liver',18)
    updated=host._organ_items['liver']
    assert updated['options'].smoothing_iterations==18
    assert updated['options'].target_face_count is None
    assert updated['options'].reject_topology_regression
    assert not updated['options'].detail_protection  # explicit slider request is not silently rolled back
    assert updated['options'].smoothing_sigma_max_mm == 0.5
    assert updated['options'].taubin_iterations == 72
    assert updated['mask_zyx'] is source and np.array_equal(source,original)
    assert (updated['color'],updated['opacity'],updated['visible'])==('#abcdef',0.8,False)
    assert ('invalidateOrganLoad','liver') in events and cancellations
    assert host._organ_versions['liver']==2
    ThreeJSViewWidget.set_organ_smoothing(host,'liver',5)
    assert host._pending_organs['liver']['options'].smoothing_iterations==5
    assert host._organ_versions['liver']==3
    ThreeJSViewWidget.set_organ_smoothing(host,'liver',31)
    assert host._organ_versions['liver']==3
    assert any(e[0]=='smoothingBuildFailed' for e in events)


def test_explicit_slider_smoothing_is_applied_and_topology_change_is_warned(tmp_path):
    mask=np.zeros((40,40,40),dtype=np.uint8)
    z,y,x=np.ogrid[:40,:40,:40]
    mask[((z-20)**2+(y-20)**2+(x-20)**2)<11**2]=1
    mask[34,34,34]=1  # an isolated small component that strong smoothing may remove
    before=mask.copy()
    grid=PatientGrid(mask.shape,(1,1,1),(0,0,0),np.eye(3))
    asset=build_organ_glb(mask,grid,organ_id='organ',cache_dir=tmp_path,
        options=MeshBuildOptions(smoothing_iterations=12,target_face_count=None,
            preserve_volume=False,detail_protection=False))
    assert np.array_equal(mask,before)  # source segmentation remains immutable
    assert asset.metadata['smoothing_sigma_mm'] > 0
    assert asset.metadata['options']['detail_protection'] is False
    assert any('topology changed' in warning.lower() for warning in asset.metadata['warnings'])


def test_taubin_edge_cleanup_reports_qa_and_retains_source_mask(tmp_path):
    shape=(40,40,40);z,y,x=np.ogrid[:40,:40,:40]
    mask=(((z-20)/11)**2+((y-20)/9)**2+((x-20)/7)**2<1).astype(np.uint8)
    before=mask.copy();grid=PatientGrid(shape,(0.4,0.4,0.8),(-10,3,12),np.eye(3))
    asset=build_organ_glb(mask,grid,organ_id='taubin',cache_dir=tmp_path,
        options=MeshBuildOptions(smoothing_iterations=21,target_face_count=None,
            preserve_volume=False,detail_protection=False,smoothing_sigma_max_mm=0.5,
            taubin_iterations=84))
    assert np.array_equal(mask,before)
    assert asset.metadata['smoothing_method'].startswith('gaussian scalar field + Taubin')
    assert asset.metadata['taubin_iterations']==84
    assert asset.metadata['smoothing_sigma_mm']==pytest.approx(0.35)
    assert asset.metadata['smoothing_displacement_p95_mm']>0
    assert any('Taubin' in warning for warning in asset.metadata['warnings'])


def test_smoothing_reports_displacement_and_does_not_modify_original(tmp_path):
    shape=(26,28,30);z,y,x=np.ogrid[:shape[0],:shape[1],:shape[2]]
    mask=(((z-13)/8)**2+((y-14)/9)**2+((x-15)/10)**2<=1).astype(np.uint8)
    before=mask.copy(); grid=PatientGrid(shape,(0.8,1.1,1.7),(-11,20,-30),np.eye(3))
    kwargs=dict(organ_id='organ',cache_dir=tmp_path)
    raw=build_organ_glb(mask,grid,options=MeshBuildOptions(smoothing_iterations=0,target_face_count=None,preserve_volume=False),**kwargs)
    smooth=build_organ_glb(mask,grid,options=MeshBuildOptions(smoothing_iterations=12,target_face_count=None,preserve_volume=False),**kwargs)
    assert np.array_equal(mask,before)
    assert raw.metadata['smoothing_displacement_p95_mm']==0
    assert smooth.metadata['smoothing_displacement_p95_mm']>0
    assert smooth.metadata['smoothing_displacement_max_mm']>=smooth.metadata['smoothing_displacement_p95_mm']
    assert smooth.metadata['options']['smoothing_iterations']==12
    assert smooth.source_grid.origin_xyz==grid.origin_xyz and smooth.watertight
    assert smooth.glb_bytes != raw.glb_bytes


def test_real_viewer_slider_rebuilds_latest_and_preserves_color(tmp_path):
    import json, os, subprocess, sys
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    code=r'''
import json, numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from medview.widgets.threejs_view import ThreeJSViewWidget
from medview.segmentation.organ_reconstruction import PatientGrid
from medview.segmentation.threejs_mesh_service import MeshBuildOptions
app=QApplication([]);v=ThreeJSViewWidget(mesh_options=MeshBuildOptions(smoothing_iterations=2,target_face_count=None,preserve_volume=False));v.resize(900,650);v.show()
z,y,x=np.ogrid[:36,:36,:36];mask=(((z-18)/9)**2+((y-18)/11)**2+((x-18)/8)**2<1).astype('uint8');before=mask.copy()
grid=PatientGrid(mask.shape,(1,1,1),(0,0,0),np.eye(3));result={'webgl':None,'error':None,'callbacks':0};state={'phase':0}
v.rendererStatus.connect(lambda s:result.update(webgl=json.loads(s).get('webgl')))
v.viewerError.connect(lambda s:result.update(error=s))
def finish():
 result['source_unchanged']=bool(np.array_equal(mask,before));print(json.dumps(result),flush=True);app.quit()
def loaded(*args):
 result['callbacks']+=1
 if state['phase']==0:
  state['phase']=1
  def change():
   v.web_view.page().runJavaScript("""(() => {const s=document.querySelector('.smooth-slider'); s.value='12';s.dispatchEvent(new Event('change',{bubbles:true}));s.value='14';s.dispatchEvent(new Event('change',{bubbles:true})); const c=document.querySelector('.organ-color');c.value='#33aa77';c.dispatchEvent(new Event('input',{bubbles:true}));return true})()""")
  QTimer.singleShot(150,change)
 else:
  def check():
   opts=v._displayed_options.get('organ')
   if opts is None or opts.smoothing_iterations!=14:return
   result['iterations']=opts.smoothing_iterations
   result['python_color']=v._organ_items['organ']['color']
   v.web_view.page().runJavaScript("JSON.stringify({slider:document.querySelector('.smooth-slider').value,color:document.querySelector('.organ-color').value,help:document.querySelector('.smooth-note').textContent})",lambda s:(result.update(ui=json.loads(s)),finish()))
  QTimer.singleShot(350,check)
v.meshLoaded.connect(loaded)
QTimer.singleShot(350,lambda:v.add_organ_mask(mask,grid,organ_id='organ',name='Organ',color='#d47a61',opacity=.9))
QTimer.singleShot(18000,finish);app.exec();v.shutdown_background()
'''
    env=dict(os.environ,HOME=str(tmp_path),USERPROFILE=str(tmp_path),QT_QPA_PLATFORM='offscreen',QTWEBENGINE_DISABLE_SANDBOX='1',QTWEBENGINE_CHROMIUM_FLAGS='--no-sandbox --use-gl=angle --use-angle=swiftshader --enable-unsafe-swiftshader',PYTHONPATH=os.pathsep.join([str(root),str(root/'ai_service')]))
    p=subprocess.run([sys.executable,'-c',code],cwd=root,env=env,capture_output=True,text=True,timeout=28)
    assert p.returncode==0,p.stderr
    lines=[s for s in p.stdout.splitlines() if s.startswith('{')]
    assert lines,p.stderr
    result=json.loads(lines[-1])
    if result['webgl'] is False:
        import pytest;pytest.skip('Headless WebGL unavailable')
    assert result['webgl'] is True and not result['error'],result
    assert result['iterations']==14 and result['source_unchanged'] and result['callbacks']>=2,result
    assert result['ui']['slider']=='14' and result['ui']['color']=='#33aa77',result
    assert result['python_color']=='#33aa77' and 'Display only' in result['ui']['help'],result


def test_gaussian_smoothing_warns_if_small_component_disappears(tmp_path):
    shape=(40,40,40);mask=np.zeros(shape,dtype=np.uint8)
    mask[8:27,8:27,8:27]=1;mask[34,34,34]=1
    original=mask.copy();grid=PatientGrid(shape,(1,1,1),(12,-35,4),np.eye(3))
    asset=build_organ_glb(mask,grid,organ_id='small',cache_dir=tmp_path,
        options=MeshBuildOptions(smoothing_iterations=30,target_face_count=None,preserve_volume=False))
    assert np.array_equal(mask,original)
    assert asset.metadata['smoothing_sigma_mm']==3.0
    assert any('topology changed' in warning.lower() for warning in asset.metadata['warnings'])
    assert asset.metadata['smoothing_displacement_p95_mm']>0


def test_zero_smoothing_keeps_an_isolated_voxel(tmp_path):
    mask=np.zeros((10,10,10),dtype=np.uint8);mask[5,5,5]=1
    grid=PatientGrid(mask.shape,(1,1,1),(0,0,0),np.eye(3))
    asset=build_organ_glb(mask,grid,organ_id='single',cache_dir=tmp_path,
        options=MeshBuildOptions(smoothing_iterations=0,target_face_count=None,preserve_volume=False))
    assert asset.metadata['smoothing_sigma_mm']==0 and asset.source_voxel_count==1
    assert asset.metadata['smoothing_displacement_p95_mm']==0
