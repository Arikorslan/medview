"""Patient-space camera presets and responsive, non-destructive navigation."""
import json, shutil, subprocess
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[1]


def test_patient_orientation_presets_and_fit_for_narrow_viewports(tmp_path):
    if not shutil.which('node'): pytest.skip('Node is unavailable')
    src=ROOT/'medview/resources/threejs/anatomical_view.js'
    shutil.copyfile(src,tmp_path/'anatomical_view.mjs')
    script=tmp_path/'check.mjs'
    script.write_text(r'''
import {ANATOMICAL_VIEWS as v,enclosingView} from './anatomical_view.mjs';
const expected={anterior:[0,0,1],posterior:[0,0,-1],left:[1,0,0],right:[-1,0,0],superior:[0,1,0],inferior:[0,-1,0]};
for (const [name,d] of Object.entries(expected)) {
 const a=v[name]; if (JSON.stringify(a.direction)!==JSON.stringify(d)) throw Error(name+' direction');
 if (a.direction.reduce((sum,n,i)=>sum+n*a.up[i],0)!==0) throw Error(name+' up must be perpendicular');
}
for (const aspect of [.25,.5,1,2]) {
 const f=enclosingView([100,150,300],aspect,34); const half=Math.atan(Math.tan(34*Math.PI/360)*Math.min(1,aspect));
 if (!(f.distance*Math.sin(half)>f.radius)) throw Error('perspective cropping');
 if (!(f.orthographicHalfHeight*Math.min(1,aspect)>f.radius)) throw Error('orthographic cropping');
}
console.log('OK');
''')
    p=subprocess.run(['node',str(script)],capture_output=True,text=True,timeout=15)
    assert p.returncode==0,p.stderr


def test_view_controls_render_move_and_projection_does_not_change_mask(tmp_path):
    import os,sys
    pytest.importorskip('PySide6.QtWebEngineCore')
    code=r'''
import json,numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from medview.widgets.threejs_view import ThreeJSViewWidget
from medview.segmentation.organ_reconstruction import PatientGrid
from medview.segmentation.threejs_mesh_service import MeshBuildOptions
app=QApplication([]);v=ThreeJSViewWidget(mesh_options=MeshBuildOptions(smoothing_iterations=0,target_face_count=None,preserve_volume=False));v.resize(900,650);v.show()
zz,yy,xx=np.ogrid[:38,:42,:46];mask=(((zz-18)/9)**2+((yy-20)/13)**2+((xx-23)/7)**2<1).astype('uint8');before=mask.copy()
grid=PatientGrid(mask.shape,(1.2,.8,1.7),(-20,30,-50),np.eye(3))
result={'webgl':None,'error':None,'loaded':False};state={}
v.rendererStatus.connect(lambda s:result.update(webgl=json.loads(s).get('webgl')));v.viewerError.connect(lambda s:result.update(error=s))
def finish():
 result['mask_unchanged']=bool(np.array_equal(mask,before));print(json.dumps(result),flush=True);app.quit()
def sample():
 im=v.web_view.grab().toImage()
 return [im.pixelColor(x,y).rgb() for y in range(140,540,10) for x in range(330,850,10)]
def loaded(*args):
 result['loaded']=True
 def first():
  state['before']=sample()
  v.web_view.page().runJavaScript("""(() => {
   const m=a=>document.querySelector('[data-axis="'+a+'"]').style.left;
   const markers={left:m('left'),right:m('right')};
   const p=document.getElementById('camera-projection');p.value='orthographic';p.dispatchEvent(new Event('change',{bubbles:true}));
   if (document.querySelector('[data-camera], [data-navigation], #reset-camera')) throw Error('Unexpected navigation buttons');
   return JSON.stringify(markers);
  })()""",lambda s:result.update(markers=json.loads(s)))
  QTimer.singleShot(900,after_projection)
 def after_projection():
  state['projection']=sample();result['changed']=sum(a!=b for a,b in zip(state['before'],state['projection']))
  v.web_view.page().runJavaScript("""(()=>{const c=document.querySelector('canvas');c.setPointerCapture=()=>{};c.releasePointerCapture=()=>{};const ev=(type,x,y)=>new PointerEvent(type,{pointerId:1,pointerType:'mouse',button:2,buttons:type==='pointerup'?0:2,clientX:x,clientY:y,bubbles:true});c.dispatchEvent(ev('pointerdown',500,300));document.dispatchEvent(ev('pointermove',560,320));document.dispatchEvent(ev('pointerup',560,320));})()""")
  QTimer.singleShot(800,after_pan)
 def after_pan():
  state['pan']=sample();result['pan_changed']=sum(a!=b for a,b in zip(state['projection'],state['pan']))
  v.web_view.page().runJavaScript("document.querySelector('canvas').dispatchEvent(new WheelEvent('wheel',{deltaY:-150,bubbles:true,cancelable:true}))")
  QTimer.singleShot(800,after_zoom)
 def after_zoom():
  state['zoom']=sample();result['zoom_changed']=sum(a!=b for a,b in zip(state['pan'],state['zoom']))
  v.web_view.page().runJavaScript("""(()=>{const c=document.querySelector('canvas');const ev=(type,x,y)=>new PointerEvent(type,{pointerId:2,pointerType:'mouse',button:0,buttons:type==='pointerup'?0:1,clientX:x,clientY:y,bubbles:true});c.dispatchEvent(ev('pointerdown',500,300));document.dispatchEvent(ev('pointermove',590,340));document.dispatchEvent(ev('pointerup',590,340));})()""")
  QTimer.singleShot(800,after_rotation)
 def after_rotation():
  result['rotate_changed']=sum(a!=b for a,b in zip(state['zoom'],sample()))
  v.web_view.page().runJavaScript("JSON.stringify({projection:document.getElementById('camera-projection').value,status:document.getElementById('scene-status').textContent,navigation:document.querySelector('.navigation-note').textContent,visible:document.getElementById('organ-count').textContent})",lambda s:(result.update(ui=json.loads(s)),finish()))
 QTimer.singleShot(1200,first)
v.meshLoaded.connect(loaded)
QTimer.singleShot(300,lambda:v.add_organ_mask(mask,grid,organ_id='a',name='A',color='#e87946',opacity=1))
QTimer.singleShot(20000,finish);app.exec();v.shutdown_background()
'''
    env=dict(os.environ,HOME=str(tmp_path),USERPROFILE=str(tmp_path),QT_QPA_PLATFORM='offscreen',QTWEBENGINE_DISABLE_SANDBOX='1',QTWEBENGINE_CHROMIUM_FLAGS='--no-sandbox --use-gl=angle --use-angle=swiftshader --enable-unsafe-swiftshader',PYTHONPATH=os.pathsep.join([str(ROOT),str(ROOT/'ai_service')]))
    p=subprocess.run([sys.executable,'-c',code],env=env,cwd=ROOT,capture_output=True,text=True,timeout=28)
    assert p.returncode==0,p.stderr
    lines=[s for s in p.stdout.splitlines() if s.startswith('{')]
    assert lines,p.stderr
    result=json.loads(lines[-1])
    if result['webgl'] is False: pytest.skip('Headless WebGL unavailable')
    assert result['webgl'] is True and result['loaded'] and not result['error'],result
    assert result['mask_unchanged'] and result['changed']>100,result
    assert result['pan_changed']>50 and result['zoom_changed']>50 and result['rotate_changed']>50,result
    assert result['ui']['projection']=='orthographic' and result['ui']['visible']=='1',result
    assert 'not the organs' in result['ui']['navigation'],result
    assert float(result['markers']['left'].replace('px','')) > float(result['markers']['right'].replace('px','')),result


def test_patient_space_centres_preserved_for_sheared_reflected_affine(tmp_path):
    import numpy as np
    from io import BytesIO
    import trimesh
    from medview.segmentation.organ_reconstruction import PatientGrid
    from medview.segmentation.threejs_mesh_service import build_organ_glb, MeshBuildOptions, GLTF_Y_UP_TO_LPS
    shape=(28,29,30)
    basis=np.array([[-.8,.15,.1],[.2,1.4,.25],[0,0,2.2]])
    spacing=np.linalg.norm(basis,axis=0); direction=basis/spacing[None,:]
    origin=np.array([-100.,44.,-300.])
    grid=PatientGrid(shape,tuple(spacing),tuple(origin),direction)
    a=np.zeros(shape,dtype=np.uint8); b=np.zeros_like(a)
    a[5:11,6:12,7:13]=1; b[8:14,10:16,12:18]=1
    original=a.copy();opts=MeshBuildOptions(smoothing_iterations=0,target_face_count=None,preserve_volume=False)
    def center(mask,id):
        asset=build_organ_glb(mask,grid,organ_id=id,options=opts,cache_dir=tmp_path)
        mesh=trimesh.load(BytesIO(asset.glb_bytes),file_type='glb',force='mesh',process=False)
        return np.asarray(mesh.vertices).mean(axis=0) @ GLTF_Y_UP_TO_LPS.T
    ca=center(a,'a'); cb=center(b,'b')
    np.testing.assert_allclose(ca,origin+basis@np.array([9.5,8.5,7.5]),atol=1e-4)
    np.testing.assert_allclose(cb-ca,basis@np.array([5,4,3]),atol=1e-4)
    np.testing.assert_array_equal(a,original)


def test_drag_and_right_click_do_not_trigger_surface_pick(tmp_path):
    if not shutil.which('node'): pytest.skip('Node is unavailable')
    source=(ROOT/'medview/resources/threejs/viewer.js').read_text(encoding='utf-8')
    start=source.index('// A camera drag is not a surface selection.')
    end=source.index("canvas.addEventListener('webglcontextlost'",start)
    guard=source[start:end]
    script=tmp_path/'gesture.cjs'
    script.write_text('''
let picks=0;const events={};const canvas={addEventListener:(type,fn)=>events[type]=fn};
function onSurfacePick(){picks++;}
'''+guard+'''
const e=(id,x,y,button=0)=>({pointerId:id,clientX:x,clientY:y,button});
events.pointerdown(e(1,20,20));events.pointermove(e(1,80,50));events.pointerup(e(1,80,50));
if(picks!==0)throw Error('drag selected a surface');
events.pointerdown(e(2,20,20,2));events.pointerup(e(2,20,20,2));
if(picks!==0)throw Error('right click selected a surface');
events.pointerdown(e(3,20,20));events.pointerup(e(3,22,21));
if(picks!==1)throw Error('click did not select a surface');
events.pointerdown(e(4,20,20));events.pointercancel();events.pointerup(e(4,20,20));
if(picks!==1)throw Error('cancel selected a surface');
''',encoding='utf-8')
    p=subprocess.run(['node',str(script)],capture_output=True,text=True,timeout=15)
    assert p.returncode==0,p.stderr


def test_current_geometry_warnings_are_visible_even_when_mesh_cache_is_reused(tmp_path):
    import numpy as np
    from medview.segmentation.organ_reconstruction import PatientGrid
    from medview.segmentation.threejs_mesh_service import MeshBuildOptions, build_organ_glb
    mask=np.zeros((14,14,14),dtype=np.uint8);mask[4:10,4:10,4:10]=1
    grid=PatientGrid(mask.shape,(1,1,1),(0,0,0),np.eye(3)); options=MeshBuildOptions(smoothing_iterations=0,target_face_count=None)
    a=build_organ_glb(mask,grid,organ_id='a',options=options,cache_dir=tmp_path,input_metadata={'qform_sform_warning':'Orientation is ambiguous'})
    b=build_organ_glb(mask,grid,organ_id='b',options=options,cache_dir=tmp_path,input_metadata={'spatial_unit_warning':'Units unknown'})
    assert 'Orientation is ambiguous' in json.loads(a.metadata_json())['warnings']
    warnings=json.loads(b.metadata_json())['warnings']
    assert b.cache_hit and 'Units unknown' in warnings and 'Orientation is ambiguous' not in warnings
