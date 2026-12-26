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


def test_unvalidated_bundle_is_available_and_notice_widget_is_gone():
    script=r'''
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt
from medview.widgets.segmentation_dialog import SegmentationDialog
app=QApplication([]); d=SegmentationDialog([],standalone=False)
model={'id':'wholeBody_ct_segmentation','bundle_id':'wholeBody_ct_segmentation','backend':'monai_bundle','installed':True,'input_requirements':{'medview_inference_ready':True,'medview_inference_status':'adapter_available_unvalidated','human_review_required':True}}
d.ai_model_combo.addItem('Whole body (research / review required)',model['id']);d.ai_model_combo.setItemData(0,model,Qt.ItemDataRole.UserRole+1)
d._ai_update_model_controls(model['id']); assert d.btn_ai_load_selected.isEnabled()
assert not hasattr(d,'ai_bundle_review_notice')
assert not hasattr(d,'ai_log')
assert not hasattr(d,'ai_experimental_checkbox')
d.close();app.processEvents()
'''
    env=os.environ.copy();env['QT_QPA_PLATFORM']='offscreen';env['PYTHONPATH']=os.pathsep.join([str(ROOT),str(ROOT/'ai_service'),env.get('PYTHONPATH','')])
    subprocess.run([sys.executable,'-c',script],env=env,cwd=ROOT,check=True,timeout=45)


def test_nnunet_checkpoint_can_be_installed_from_the_ai_tab():
    """The renal-mass nnU-Net entry has no bundle_id but must still install."""
    script=r'''
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt
from medview.widgets.segmentation_dialog import SegmentationDialog
app=QApplication([]); d=SegmentationDialog([],standalone=False)
model={'id':'renal_masses_ct_nnunet_v2','bundle_id':None,'backend':'nnunet_v2','installed':False,
       'input_requirements':{'medview_inference_ready':True,'medview_pipeline':'renal_mass_tumor'}}
d.ai_model_combo.clear(); d.ai_model_combo.addItem('Renal masses',model['id'])
d.ai_model_combo.setItemData(0,model,Qt.ItemDataRole.UserRole+1)
d._ai_update_model_controls(model['id'])
assert d.btn_ai_install.isEnabled(), 'Install must be enabled for an uninstalled nnU-Net checkpoint'
assert 'nnU-Net' in d.btn_ai_install.toolTip()
assert not d.btn_ai_load_selected.isEnabled()

# Installing must reach the service instead of bailing out on the missing bundle_id.
class Client:
    def __init__(self): self.calls=[]
    def install_model(self,mid): self.calls.append(mid); return dict(model, installed=True)
client=Client(); d._ai_ensure_client=lambda:client
pending=[]
d._run_ai_call=lambda fn,on_done=None,on_error=None: pending.append((fn,on_done,on_error))
d._ai_refresh=lambda:None
d._ai_install_selected_model()
assert pending, 'install request was not dispatched'
work,done,fail=pending.pop(); done(work())
assert client.calls==['renal_masses_ct_nnunet_v2'], client.calls
assert d.ai_install_progress.value()==100

# Once installed, the entry becomes loadable and Install is disabled again.
model['installed']=True
d.ai_model_combo.setItemData(0,model,Qt.ItemDataRole.UserRole+1)
d._ai_update_model_controls(model['id'])
assert not d.btn_ai_install.isEnabled()
assert d.btn_ai_load_selected.isEnabled()
d.close();app.processEvents()
'''
    env=os.environ.copy();env['QT_QPA_PLATFORM']='offscreen';env['PYTHONPATH']=os.pathsep.join([str(ROOT),str(ROOT/'ai_service'),env.get('PYTHONPATH','')])
    subprocess.run([sys.executable,'-c',script],env=env,cwd=ROOT,check=True,timeout=60)


def test_lits_nnunet_checkpoint_is_installable_from_the_ai_tab():
    script=r'''
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt
from medview.widgets.segmentation_dialog import SegmentationDialog
app=QApplication([]); d=SegmentationDialog([],standalone=False)
model={'id':'lits_liver_tumor_nnunet_v2','bundle_id':None,'backend':'nnunet_v2','installed':False,
       'labels':{'1':'Liver','2':'Liver tumor'},
       'input_requirements':{'medview_inference_ready':True,'medview_pipeline':'lits_liver_tumor'}}
d.ai_model_combo.clear();d.ai_model_combo.addItem('LiTS liver tumor',model['id'])
d.ai_model_combo.setItemData(0,model,Qt.ItemDataRole.UserRole+1)
d._ai_update_model_controls(model['id'])
assert d.btn_ai_install.isEnabled() and not d.btn_ai_load_selected.isEnabled()
class Client:
    def __init__(self): self.calls=[]
    def install_model(self,mid): self.calls.append(mid); return dict(model,installed=True)
client=Client();d._ai_ensure_client=lambda:client
pending=[];d._run_ai_call=lambda fn,on_done=None,on_error=None:pending.append((fn,on_done,on_error))
d._ai_refresh=lambda:None
d._ai_install_selected_model()
work,done,_=pending.pop();done(work())
assert client.calls==['lits_liver_tumor_nnunet_v2']
assert 'Install nnU-Net Checkpoint' in d.btn_ai_install.text()
d.close();app.processEvents()
'''
    env=os.environ.copy();env['QT_QPA_PLATFORM']='offscreen';env['PYTHONPATH']=os.pathsep.join([str(ROOT),str(ROOT/'ai_service'),env.get('PYTHONPATH','')])
    subprocess.run([sys.executable,'-c',script],env=env,cwd=ROOT,check=True,timeout=60)


def test_vesselfm_install_requires_research_license_acceptance():
    script=r'''
from PySide6.QtWidgets import QApplication, QMessageBox
from PySide6.QtCore import Qt
from medview.widgets.segmentation_dialog import SegmentationDialog
import medview.widgets.segmentation_dialog as sd

app=QApplication([]); d=SegmentationDialog([],standalone=False)
model={'id':'vesselfm_ct_vessels','name':'VesselFM','bundle_id':None,'backend':'vesselfm',
       'installed':False,'license_accepted':False,
       'input_requirements':{'medview_inference_ready':True,'medview_inference_status':'adapter_available_unvalidated'}}
d.ai_model_combo.clear(); d.ai_model_combo.addItem('VesselFM',model['id'])
d.ai_model_combo.setItemData(0,model,Qt.ItemDataRole.UserRole+1)
d._ai_update_model_controls(model['id'])
assert d.btn_ai_install.isEnabled()
assert not d.btn_ai_load_selected.isEnabled()
assert 'Accept License' in d.btn_ai_install.text()

answers=[QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes]
questions=[]
sd.notifications.question=lambda *args,**kwargs: (questions.append(args[1]),answers.pop(0))[1]
class Client:
    def __init__(self): self.calls=[]
    def install_model(self,mid,*,license_accepted=False):
        self.calls.append((mid,license_accepted))
        return dict(model,installed=True,license_accepted=license_accepted)
client=Client(); d._ai_ensure_client=lambda:client
pending=[]
d._run_ai_call=lambda fn,on_done=None,on_error=None: pending.append((fn,on_done,on_error))
d._ai_refresh=lambda:None

d._ai_install_selected_model()
assert not pending and not client.calls, 'declining must not start a download'
d._ai_install_selected_model()
assert pending and not d.btn_ai_install.isEnabled()
work,done,fail=pending.pop()
result=work()
assert client.calls==[('vesselfm_ct_vessels',True)], client.calls
done(result)
assert len(questions)==2 and 'VesselFM' in questions[0]

d.ai_model_combo.setItemData(0,result,Qt.ItemDataRole.UserRole+1)
d._ai_update_model_controls(model['id'])
assert d.btn_ai_load_selected.isEnabled()
assert not d.btn_ai_install.isEnabled()
assert 'Install VesselFM Model' in d.btn_ai_install.text()
d.close();app.processEvents()
'''
    env=os.environ.copy();env['QT_QPA_PLATFORM']='offscreen';env['PYTHONPATH']=os.pathsep.join([str(ROOT),str(ROOT/'ai_service'),env.get('PYTHONPATH','')])
    subprocess.run([sys.executable,'-c',script],env=env,cwd=ROOT,check=True,timeout=60)


def test_rsuper_install_requires_accepting_its_noncommercial_license():
    script=r'''
from PySide6.QtWidgets import QApplication, QMessageBox
from PySide6.QtCore import Qt
from medview.widgets.segmentation_dialog import SegmentationDialog
import medview.widgets.segmentation_dialog as sd

app=QApplication([]);d=SegmentationDialog([],standalone=False)
model={'id':'r_super_merlin_cancer','name':'R-Super','bundle_id':None,'backend':'rsuper',
       'installed':False,'license_accepted':False,
       'input_requirements':{'medview_inference_ready':True,'medview_pipeline':'r_super_multiorgan_tumor'}}
d.ai_model_combo.clear();d.ai_model_combo.addItem('R-Super',model['id'])
d.ai_model_combo.setItemData(0,model,Qt.ItemDataRole.UserRole+1)
d._ai_update_model_controls(model['id'])
assert d.btn_ai_install.isEnabled() and not d.btn_ai_load_selected.isEnabled()
assert 'Accept License' in d.btn_ai_install.text()
questions=[]
sd.notifications.question=lambda *args,**kwargs:(questions.append((args[1],args[2])),QMessageBox.StandardButton.Yes)[1]
class Client:
    def __init__(self): self.calls=[]
    def install_model(self,mid,*,license_accepted=False):
        self.calls.append((mid,license_accepted))
        return dict(model,installed=True,license_accepted=license_accepted)
client=Client();d._ai_ensure_client=lambda:client
pending=[];d._run_ai_call=lambda fn,on_done=None,on_error=None:pending.append((fn,on_done,on_error))
d._ai_refresh=lambda:None
d._ai_install_selected_model()
work,done,_=pending.pop();result=work();done(result)
assert client.calls==[('r_super_merlin_cancer',True)]
assert 'CC BY-NC-ND 4.0' in questions[0][1]
model.update(result)
d.ai_model_combo.setItemData(0,model,Qt.ItemDataRole.UserRole+1)
d._ai_update_model_controls(model['id'])
assert d.btn_ai_load_selected.isEnabled()
assert not d.btn_ai_install.isEnabled()
d.close();app.processEvents()
'''
    env=os.environ.copy();env['QT_QPA_PLATFORM']='offscreen';env['PYTHONPATH']=os.pathsep.join([str(ROOT),str(ROOT/'ai_service'),env.get('PYTHONPATH','')])
    subprocess.run([sys.executable,'-c',script],env=env,cwd=ROOT,check=True,timeout=60)


def test_kipa22_install_requires_rights_and_noncommercial_acknowledgment():
    script=r'''
from PySide6.QtWidgets import QApplication, QMessageBox
from PySide6.QtCore import Qt
from medview.widgets.segmentation_dialog import SegmentationDialog
import medview.widgets.segmentation_dialog as sd

app=QApplication([]); d=SegmentationDialog([],standalone=False)
model={'id':'kipa22_renal_structures','name':'KiPA22','bundle_id':None,'backend':'kipa22',
       'installed':False,'license_accepted':False,
       'input_requirements':{'medview_inference_ready':True,'medview_inference_status':'adapter_available_unvalidated'}}
d.ai_model_combo.clear(); d.ai_model_combo.addItem('KiPA22',model['id'])
d.ai_model_combo.setItemData(0,model,Qt.ItemDataRole.UserRole+1)
d._ai_update_model_controls(model['id'])
assert d.btn_ai_install.isEnabled()
assert not d.btn_ai_load_selected.isEnabled()
assert 'Confirm Terms' in d.btn_ai_install.text()

answers=[QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes]
questions=[]
sd.notifications.question=lambda *args,**kwargs: (questions.append((args[1],args[2])),answers.pop(0))[1]
class Client:
    def __init__(self): self.calls=[]
    def install_model(self,mid,*,license_accepted=False):
        self.calls.append((mid,license_accepted))
        return dict(model,installed=True,license_accepted=license_accepted)
client=Client(); d._ai_ensure_client=lambda:client
pending=[]
d._run_ai_call=lambda fn,on_done=None,on_error=None: pending.append((fn,on_done,on_error))
d._ai_refresh=lambda:None

d._ai_install_selected_model()
assert not pending and not client.calls, 'declining must not start a download'
d._ai_install_selected_model()
assert pending and not d.btn_ai_install.isEnabled()
work,done,fail=pending.pop()
result=work()
assert client.calls==[('kipa22_renal_structures',True)], client.calls
done(result)
assert len(questions)==2 and 'CC BY-NC-ND' in questions[0][1]
assert 'confirmed' in questions[0][1] or 'rights' in questions[0][1].lower()

d.ai_model_combo.setItemData(0,result,Qt.ItemDataRole.UserRole+1)
d._ai_update_model_controls(model['id'])
assert d.btn_ai_load_selected.isEnabled()
assert not d.btn_ai_install.isEnabled()
assert 'Install KiPA22 Model' in d.btn_ai_install.text()
d.close();app.processEvents()
'''
    env=os.environ.copy();env['QT_QPA_PLATFORM']='offscreen';env['PYTHONPATH']=os.pathsep.join([str(ROOT),str(ROOT/'ai_service'),env.get('PYTHONPATH','')])
    subprocess.run([sys.executable,'-c',script],env=env,cwd=ROOT,check=True,timeout=60)


def test_swinunetr_v4_install_requires_accepting_research_only_disclaimer():
    script=r'''
from PySide6.QtWidgets import QApplication, QMessageBox
from PySide6.QtCore import Qt
from medview.widgets.segmentation_dialog import SegmentationDialog
import medview.widgets.segmentation_dialog as sd

app=QApplication([]);d=SegmentationDialog([],standalone=False)
model={'id':'swinunetr_v4_liver_tumor','name':'SwinUNETR V4','bundle_id':None,
   'backend':'swinunetr_v4','installed':False,'license_accepted':False,
   'input_requirements':{'medview_inference_ready':True,
                         'medview_pipeline':'swinunetr_v4_liver_tumor'}}
d.ai_model_combo.clear();d.ai_model_combo.addItem('SwinUNETR V4',model['id'])
d.ai_model_combo.setItemData(0,model,Qt.ItemDataRole.UserRole+1)
d._ai_update_model_controls(model['id'])
assert d.btn_ai_install.isEnabled() and not d.btn_ai_load_selected.isEnabled()
assert 'Accept Terms' in d.btn_ai_install.text()
answers=[QMessageBox.StandardButton.No,QMessageBox.StandardButton.Yes]
questions=[]
sd.notifications.question=lambda *args,**kwargs:(questions.append((args[1],args[2])),answers.pop(0))[1]
class Client:
    def __init__(self): self.calls=[]
    def install_model(self,mid,*,license_accepted=False):
        self.calls.append((mid,license_accepted))
        return dict(model,installed=True,license_accepted=license_accepted)
client=Client();d._ai_ensure_client=lambda:client
pending=[];d._run_ai_call=lambda fn,on_done=None,on_error=None:pending.append((fn,on_done,on_error))
d._ai_refresh=lambda:None
d._ai_install_selected_model()
assert not pending and not client.calls
d._ai_install_selected_model()
work,done,_=pending.pop();result=work();done(result)
assert client.calls==[('swinunetr_v4_liver_tumor',True)]
assert 'not be used' in questions[0][1] and 'real patients' in questions[0][1]
model.update(result)
d.ai_model_combo.setItemData(0,model,Qt.ItemDataRole.UserRole+1)
d._ai_update_model_controls(model['id'])
assert d.btn_ai_load_selected.isEnabled() and not d.btn_ai_install.isEnabled()
d.close();app.processEvents()
'''
    env=os.environ.copy();env['QT_QPA_PLATFORM']='offscreen';env['PYTHONPATH']=os.pathsep.join([str(ROOT),str(ROOT/'ai_service'),env.get('PYTHONPATH','')])
    subprocess.run([sys.executable,'-c',script],env=env,cwd=ROOT,check=True,timeout=60)


def test_uninstalled_nnunet_model_blocks_run_with_an_install_hint():
    script=r'''
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt
import numpy as np
from medview.widgets.segmentation_dialog import SegmentationDialog
import medview.widgets.segmentation_dialog as sd
app=QApplication([]); d=SegmentationDialog([],standalone=False)
model={'id':'renal_masses_ct_nnunet_v2','bundle_id':None,'backend':'nnunet_v2','installed':False,
       'input_requirements':{'medview_inference_ready':True,'medview_pipeline':'renal_mass_tumor'}}
d.ai_model_combo.clear(); d.ai_model_combo.addItem('Renal masses',model['id'])
d.ai_model_combo.setItemData(0,model,Qt.ItemDataRole.UserRole+1)
d.volume=np.zeros((3,8,8),dtype=np.float32)
seen=[]
sd.notifications.information=lambda parent,title,detail,*a,**k: seen.append((title,detail))
d._ai_run_segmentation()
assert seen, 'no notice was shown for an uninstalled model'
assert seen[0][0]=='Model not installed', seen
assert 'Install' in seen[0][1], seen
d.close();app.processEvents()
'''
    env=os.environ.copy();env['QT_QPA_PLATFORM']='offscreen';env['PYTHONPATH']=os.pathsep.join([str(ROOT),str(ROOT/'ai_service'),env.get('PYTHONPATH','')])
    subprocess.run([sys.executable,'-c',script],env=env,cwd=ROOT,check=True,timeout=60)


def test_status_line_reports_the_service_engine_version():
    """A stale service is the usual cause of a missing model; make it visible."""
    script=r'''
from PySide6.QtWidgets import QApplication
from medview.widgets.segmentation_dialog import SegmentationDialog
from shared.ai_protocol.version import ENGINE_VERSION
app=QApplication([]); d=SegmentationDialog([],standalone=False)
class Client:
    def health(self): return {'status':'ok'}
    def system(self): return {'engine_version':ENGINE_VERSION,
                             'gpu':{'selected_device':'cpu','cuda_available':False},
                             'python_executable':'','torch_version':'','monai_version':'',
                             'totalsegmentator_version':'','models_dir':''}
    def list_models(self): return {'models':[{'id':'renal_masses_ct_nnunet_v2','name':'Renal Masses','installed':False,
                                              'input_requirements':{'medview_inference_ready':True}}]}
d._ai_ensure_client=lambda:Client()
d._run_ai_call=lambda fn,on_done=None,on_error=None: on_done(fn())
d._ai_refresh()
text=d.ai_status_label.text()
assert 'engine='+ENGINE_VERSION in text, text
assert 'models=1' in text, text
assert d.ai_model_combo.currentData()=='renal_masses_ct_nnunet_v2'
d.close();app.processEvents()
'''
    env=os.environ.copy();env['QT_QPA_PLATFORM']='offscreen';env['PYTHONPATH']=os.pathsep.join([str(ROOT),str(ROOT/'ai_service'),env.get('PYTHONPATH','')])
    subprocess.run([sys.executable,'-c',script],env=env,cwd=ROOT,check=True,timeout=60)


def test_stale_service_is_reported_with_restart_steps():
    """A service older than this build hides new models; say so explicitly."""
    script=r'''
from PySide6.QtWidgets import QApplication
from medview.widgets.segmentation_dialog import SegmentationDialog
import medview.widgets.segmentation_dialog as sd
app=QApplication([]); d=SegmentationDialog([],standalone=False)

OLD='2026-12-28-rsuper-lits-v4'   # the version before the R-Super input-layout fix
warnings=[]
sd.notifications.warning=lambda parent,title,detail,*a,**k: warnings.append((title,detail))

class Client:
    def __init__(self, engine): self.engine=engine
    def health(self): return {'status':'ok'}
    def system(self):
        return {'engine_version':self.engine,
                'gpu':{'selected_device':'cuda:0','cuda_available':True},
                'python_executable':'','torch_version':'2.5.1','monai_version':'1.6.2',
                'totalsegmentator_version':'2.18.0','models_dir':''}
    def list_models(self): return {'models':[{'id':'spleen_ct_segmentation','name':'Spleen','installed':False,
                                              'input_requirements':{'medview_inference_ready':True}}]}

d._run_ai_call=lambda fn,on_done=None,on_error=None: on_done(fn())

d._ai_ensure_client=lambda:Client(OLD)
d._ai_refresh()
text=d.ai_status_label.text()
assert text.startswith('STALE SERVICE'), text
assert 'engine='+OLD in text, text
assert warnings, 'no warning shown for a stale service'
title,detail=warnings[0]
assert 'out of date' in title.lower(), title
assert 'Stop Service' in detail and '8765' in detail, detail
assert 'Renal Masses' in detail, detail

# A second refresh must not nag again.
warnings.clear(); d._ai_refresh()
assert not warnings, warnings

# A matching engine clears the warning banner and stays quiet.
d._ai_stale_engine_warned=False
from shared.ai_protocol.version import ENGINE_VERSION
d._ai_ensure_client=lambda:Client(ENGINE_VERSION)
d._ai_refresh()
assert not d.ai_status_label.text().startswith('STALE'), d.ai_status_label.text()
assert not warnings, warnings
d.close();app.processEvents()
'''
    env=os.environ.copy();env['QT_QPA_PLATFORM']='offscreen';env['PYTHONPATH']=os.pathsep.join([str(ROOT),str(ROOT/'ai_service'),env.get('PYTHONPATH','')])
    subprocess.run([sys.executable,'-c',script],env=env,cwd=ROOT,check=True,timeout=60)


def test_service_and_viewer_share_one_engine_version():
    """Both sides import the same constant; a bump must not drift apart."""
    script=r'''
import sys
sys.path.insert(0,'.')
from shared.ai_protocol.version import ENGINE_VERSION as V
from ai_service.engine.inference_engine import ENGINE_VERSION as S
from ai_service.api.routes.system import ENGINE_VERSION as R
assert V == S == R, (V, S, R)
print('shared engine version:', V)
'''
    env=os.environ.copy();env['PYTHONPATH']=os.pathsep.join([str(ROOT),str(ROOT/'ai_service'),env.get('PYTHONPATH','')])
    subprocess.run([sys.executable,'-c',script],env=env,cwd=ROOT,check=True,timeout=60)
