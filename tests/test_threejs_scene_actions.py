"""Qt WebEngine coverage for show-all and transparent-organ focus actions."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytest.importorskip("PySide6.QtWebEngineCore")


def test_show_all_and_ghost_others_restore_organ_opacity(tmp_path):
    code = r'''
import json,numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from medview.widgets.threejs_view import ThreeJSViewWidget
from medview.segmentation.organ_reconstruction import PatientGrid
from medview.segmentation.threejs_mesh_service import MeshBuildOptions
app=QApplication([]);v=ThreeJSViewWidget(mesh_options=MeshBuildOptions(smoothing_iterations=0,target_face_count=None,preserve_volume=False));v.resize(900,650);v.show()
r={'loads':0,'error':None}
v.viewerError.connect(lambda message:r.update(error=str(message)))
def finish(): print(json.dumps(r),flush=True);app.quit()
def loaded(*_):
 r['loads']+=1
 if r['loads']==2:
  def actions():
   script="""(()=>{document.getElementById('scene-menu-toggle').click();
    const drawer=document.getElementById('scene-controls');drawer.scrollTop=Math.min(100,drawer.scrollHeight-drawer.clientHeight);
    const scrollBefore=drawer.scrollTop;const eye=document.querySelector('.organ-visible');eye.checked=false;eye.dispatchEvent(new Event('change',{bubbles:true}));
    const scrollAfter=drawer.scrollTop;
    const search=document.getElementById('organ-search');search.value='Kidney';search.dispatchEvent(new Event('input',{bubbles:true}));
    const searchCount=document.querySelectorAll('.organ-card').length;search.value='';search.dispatchEvent(new Event('input',{bubbles:true}));
    const filter=document.getElementById('organ-category-filter');const categories=[...filter.options].map(o=>o.value);
    filter.value='Soft tissue';filter.dispatchEvent(new Event('change',{bubbles:true}));
    document.getElementById('category-color').value='#aabbcc';document.getElementById('apply-category-color').click();
    const colors=[...document.querySelectorAll('.organ-color')].map(e=>e.value);
    document.getElementById('hide-category').click();const categoryHidden=[...document.querySelectorAll('.organ-visible')].map(e=>e.checked);
    document.getElementById('show-category').click();const categoryShown=[...document.querySelectorAll('.organ-visible')].map(e=>e.checked);
    filter.value='all';filter.dispatchEvent(new Event('change',{bubbles:true}));
    const names=[...document.querySelectorAll('.organ-name')];names[1].click();
    document.getElementById('scene-ghost-others').click();
    const cards=[...document.querySelectorAll('.organ-card')];
    const ghost=cards.map(c=>({name:c.querySelector('.organ-name').textContent,visible:c.querySelector('.organ-visible').checked,opacity:Number(c.querySelector('.opacity-control input').value),selected:c.classList.contains('selected')}));
    const message=document.getElementById('scene-ghost-note').textContent;
    document.getElementById('scene-ghost-others').click();
    const restored=[...document.querySelectorAll('.organ-card')].map(c=>Number(c.querySelector('.opacity-control input').value));
    [...document.querySelectorAll('.organ-visible')].forEach(e=>e.checked=false);
    document.getElementById('scene-show-all').click();
    const all=[...document.querySelectorAll('.organ-visible')].map(e=>e.checked);
    return JSON.stringify({ghost,restored,all,message,status:document.getElementById('scene-status').textContent,categories,searchCount,colors,scrollBefore,scrollAfter,categoryHidden,categoryShown})})()"""
   v.web_view.page().runJavaScript(script,lambda s:(r.update(ui=json.loads(s)),finish()))
  QTimer.singleShot(300,actions)
v.meshLoaded.connect(loaded)
def start():
 z,y,x=np.ogrid[:28,:28,:28];grid=PatientGrid((28,28,28),(1,1,1),(0,0,0),np.eye(3))
 labels=np.zeros((28,28,28),dtype='uint8')
 first=(((z-10)**2+(y-12)**2+(x-12)**2)<7**2)
 second=(((z-18)**2+(y-15)**2+(x-17)**2)<6**2)
 labels[first]=1;labels[second]=2
 v.add_organ_labelmap(labels,grid,[
  {'label_value':1,'organ_id':'segment-1','name':'Liver','color':'#c56d58','opacity':.9},
  {'label_value':2,'organ_id':'segment-2','name':'Kidney','color':'#6da5d7','opacity':.8},
 ])
QTimer.singleShot(300,start);QTimer.singleShot(22000,finish);app.exec();v.shutdown_background()
'''
    env = dict(os.environ, HOME=str(tmp_path), USERPROFILE=str(tmp_path),
               QT_QPA_PLATFORM="offscreen", QTWEBENGINE_DISABLE_SANDBOX="1",
               QTWEBENGINE_CHROMIUM_FLAGS="--no-sandbox --use-gl=angle --use-angle=swiftshader --enable-unsafe-swiftshader",
               PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / "ai_service")]))
    proc = subprocess.run([sys.executable, "-c", code], env=env, cwd=ROOT,
                          capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    lines = [line for line in proc.stdout.splitlines() if line.startswith("{")]
    assert lines, proc.stdout + "\n" + proc.stderr
    result = json.loads(lines[-1])
    if result.get("loads", 0) < 2:
        pytest.skip("Headless WebGL did not load both surfaces")
    assert result["ui"]["ghost"] == [
        {"name":"Liver","visible":True,"opacity":0.14,"selected":False},
        {"name":"Kidney","visible":True,"opacity":0.8,"selected":True},
    ], result
    assert "Other organs remain visible" in result["ui"]["message"], result
    assert result["ui"]["searchCount"] == 1, result
    assert result["ui"]["scrollAfter"] == result["ui"]["scrollBefore"], result
    assert "Soft tissue" in result["ui"]["categories"], result
    assert result["ui"]["colors"] == ["#aabbcc", "#aabbcc"], result
    assert result["ui"]["categoryHidden"] == [False,False], result
    assert result["ui"]["categoryShown"] == [True,True], result
    assert result["ui"]["restored"] == pytest.approx([0.9,0.8]), result
    assert result["ui"]["all"] == [True,True], result
    assert not result["error"], result
