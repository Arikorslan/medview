"""Download progress and model availability state in the segmentation UI."""
import os, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def test_download_activity_and_completion_without_restart():
    script=r'''
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt
from medview.widgets.segmentation_dialog import SegmentationDialog
app=QApplication([]); d=SegmentationDialog([],standalone=False)
model={'id':'wholeBody_ct_segmentation','bundle_id':'wholeBody_ct_segmentation','backend':'monai_bundle','installed':False,'input_requirements':{'medview_inference_ready':True,'medview_inference_status':'adapter_available_unvalidated'}}
d.ai_model_combo.clear(); d.ai_model_combo.addItem('Whole body',model['id']); d.ai_model_combo.setItemData(0,model,Qt.ItemDataRole.UserRole+1)
d._ai_update_model_controls(model['id']);assert d.btn_ai_install.isEnabled()
class Client:
 def install_model(self,id): return dict(model,installed=True)
d._ai_ensure_client=lambda:Client()
pending=[]
d._run_ai_call=lambda fn,on_done=None,on_error=None: pending.append((fn,on_done,on_error))
refreshed=[];d._ai_refresh=lambda:refreshed.append(True)
d._ai_install_selected_model(); assert d.ai_install_progress.minimum()==0 and d.ai_install_progress.maximum()==0
assert not d.btn_ai_install.isEnabled(); work,done,fail=pending.pop();done(work())
assert d.ai_install_progress.value()==100 and refreshed and not d._ai_install_active
model['installed']=True;d.ai_model_combo.setItemData(0,model,Qt.ItemDataRole.UserRole+1);d._ai_update_model_controls(model['id']);assert d.btn_ai_load_selected.isEnabled()
d.close();app.processEvents()
'''
    env=os.environ.copy();env['QT_QPA_PLATFORM']='offscreen';env['PYTHONPATH']=os.pathsep.join([str(ROOT),str(ROOT/'ai_service'),env.get('PYTHONPATH','')])
    subprocess.run([sys.executable,'-c',script],env=env,cwd=ROOT,check=True,timeout=45)


def test_unvalidated_bundle_is_available_with_review_notice():
    script=r'''
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt
from medview.widgets.segmentation_dialog import SegmentationDialog
app=QApplication([]); d=SegmentationDialog([],standalone=False)
model={'id':'wholeBody_ct_segmentation','bundle_id':'wholeBody_ct_segmentation','backend':'monai_bundle','installed':True,'input_requirements':{'medview_inference_ready':True,'medview_inference_status':'adapter_available_unvalidated','human_review_required':True}}
d.ai_model_combo.addItem('Whole body (research / review required)',model['id']);d.ai_model_combo.setItemData(0,model,Qt.ItemDataRole.UserRole+1)
d._ai_update_model_controls(model['id']); assert d.btn_ai_load_selected.isEnabled()
assert 'not clinically validated' in d.ai_bundle_review_notice.text()
assert not hasattr(d,'ai_experimental_checkbox')
d.close();app.processEvents()
'''
    env=os.environ.copy();env['QT_QPA_PLATFORM']='offscreen';env['PYTHONPATH']=os.pathsep.join([str(ROOT),str(ROOT/'ai_service'),env.get('PYTHONPATH','')])
    subprocess.run([sys.executable,'-c',script],env=env,cwd=ROOT,check=True,timeout=45)
