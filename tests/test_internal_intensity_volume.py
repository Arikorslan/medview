from pathlib import Path
import json,os,subprocess,sys
import numpy as np
import pytest
from medview.segmentation.organ_volume import prepare_organ_volume
from medview.segmentation.organ_reconstruction import PatientGrid
from medview.segmentation.threejs_mesh_service import LPS_TO_GLTF_Y_UP

ROOT=Path(__file__).resolve().parents[1]


def test_native_volume_crop_and_affine_for_oblique_sheared_geometry():
    z,y,x=np.indices((20,21,22));image=(5*x+4*y+3*z).astype(np.float32)
    mask=np.zeros(image.shape,np.uint8);mask[3:13,4:16,5:18]=1
    before=image.copy();mask_before=mask.copy()
    basis=np.array([[.1,-.9,.2],[.8,.2,.3],[.1,0,1.7]])
    spacing=np.linalg.norm(basis,axis=0);g=PatientGrid(mask.shape,tuple(spacing),(-25,40,16),basis/spacing)
    payload,report=prepare_organ_volume(image,mask,g)
    dims=np.array(report['shape_xyz']);count=int(np.prod(dims))
    actual=np.frombuffer(payload,dtype='<f4',count=count).reshape(tuple(dims[::-1]))
    labels=np.frombuffer(payload,dtype='u1',count=count,offset=count*4).reshape(tuple(dims[::-1]))
    lo=report['crop_start_zyx'];np.testing.assert_array_equal(actual,image[lo[0]:lo[0]+dims[2],lo[1]:lo[1]+dims[1],lo[2]:lo[2]+dims[0]])
    assert np.count_nonzero(labels)==np.count_nonzero(mask)
    mat=np.asarray(report['matrix_column_major']).reshape(4,4).T
    low=mat@np.array([-.5,-.5,-.5,1]);expected=LPS_TO_GLTF_Y_UP@(np.asarray(g.origin_xyz)+basis@(np.asarray(lo[::-1])-.5))
    np.testing.assert_allclose(low[:3],expected,atol=1e-12)
    np.testing.assert_array_equal(image,before);np.testing.assert_array_equal(mask,mask_before)
    with pytest.raises(ValueError,match='No lower-resolution'):prepare_organ_volume(image,mask,g,max_voxels=100)


def test_invalid_image_voxels_are_excluded_not_coerced_to_bright():
    image=np.ones((8,8,8),np.float32);mask=np.zeros(image.shape,np.uint8);mask[2:6,2:6,2:6]=1;image[4,4,4]=np.nan
    grid=PatientGrid(image.shape,(1,1,1),(0,0,0),np.eye(3));payload,info=prepare_organ_volume(image,mask,grid)
    count=info['voxel_count'];output=np.frombuffer(payload,dtype='u1',offset=count*4).reshape(tuple(info['shape_xyz'][::-1]))
    loc=np.asarray((4,4,4))-np.asarray(info['crop_start_zyx'])
    assert info['invalid_inside_mask']==1 and output[tuple(loc)]==0


def test_webgl_bright_intensity_projection_uses_actual_internal_voxels(tmp_path):
    pytest.importorskip('PySide6.QtWebEngineCore')
    code=r'''
import json,numpy as np
from types import SimpleNamespace
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QTimer
from medview.mpr.volume_geometry import VolumeGeometry
from medview.widgets.threejs_workspace import ThreeJSWorkspace
app=QApplication([]);shape=(32,34,36);z,y,x=np.indices(shape)
image=np.full(shape,30,np.float32);image[(x-18)**2+(y-17)**2+(z-16)**2<=4**2]=190
mask=(((x-18)/12)**2+((y-17)/11)**2+((z-16)/10)**2<=1).astype(np.uint8)
g=VolumeGeometry(shape=shape);p=SimpleNamespace(volume=image,geometry=g,images=[SimpleNamespace(window_center=100,window_width=200,photometric='MONOCHROME2')])
w=ThreeJSWorkspace(p);w.resize(1100,820);w.show();r={'errors':[],'webgl':None,'phase':0};state={}
w.three.rendererStatus.connect(lambda s:r.update(webgl=json.loads(s).get('webgl')));w.three.viewerError.connect(lambda s:r['errors'].append(s))
def capture():
 im=w.three.web_view.grab().toImage()
 return [im.pixelColor(i,j).rgb() for j in range(0,im.height(),4) for i in range(0,im.width(),4)]
def finish():
 print(json.dumps(r),flush=True);app.quit()
def inspect():w.three.web_view.page().runJavaScript('JSON.stringify(window.__medviewIntensityVolume)',check)
def check(s):
 q=json.loads(s or '{}')
 if q.get('error'):r['status']=q;finish();return
 if q.get('enabled') and r['phase']==0:
  r['status']=q;r['phase']=1
  def rendered():
   after=capture();r['render_changed']=sum(a!=b for a,b in zip(state['before'],after))
   state['after']=after;w.ww_spin.setValue(1000);QTimer.singleShot(900,compare)
  QTimer.singleShot(900,rendered)
 else:QTimer.singleShot(250,inspect)
def compare():
 after=capture();r['window_changed']=sum(a!=b for a,b in zip(state['after'],after))
 w.intensity_checkbox.setChecked(False)
 w.three.web_view.page().runJavaScript('JSON.stringify(window.__medviewIntensityVolume)',lambda s:(r.update(cleared=not json.loads(s).get('enabled')),finish()))
def loaded(*_):
 def start():
  state['before']=capture();w.intensity_checkbox.setChecked(True);QTimer.singleShot(300,inspect)
 QTimer.singleShot(800,start)
w.three.meshLoaded.connect(loaded)
QTimer.singleShot(400,lambda:w.install_snapshot(mask,name='Organ',color='#aa6644',opacity=.35))
QTimer.singleShot(24000,finish);app.exec();w.shutdown_background()
'''
    env=dict(os.environ,HOME=str(tmp_path),QT_QPA_PLATFORM='offscreen',QTWEBENGINE_DISABLE_SANDBOX='1',QTWEBENGINE_CHROMIUM_FLAGS='--no-sandbox --use-gl=angle --use-angle=swiftshader --enable-unsafe-swiftshader',PYTHONPATH=os.pathsep.join([str(ROOT),str(ROOT/'ai_service')]))
    p=subprocess.run([sys.executable,'-c',code],cwd=ROOT,env=env,text=True,capture_output=True,timeout=31)
    assert p.returncode==0,p.stderr
    lines=[x for x in p.stdout.splitlines() if x.startswith('{')];assert lines,p.stderr
    r=json.loads(lines[-1])
    if r['webgl'] is False:pytest.skip('Headless WebGL unavailable')
    assert r['webgl'] is True and not r['errors'] and r.get('status',{}).get('enabled'),(r,p.stderr[-4000:])
    assert r['render_changed']>20 and r['window_changed']>20 and r.get('cleared'),(r,p.stderr[-6000:])
