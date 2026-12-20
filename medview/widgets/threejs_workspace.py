"""Four-pane experimental Three.js and source-grid slice workspace.

All three overlays and the 3D mesh use the same acknowledged mask snapshot.
This is not a live segmentation editor or a clinically validated display.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, Signal, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QWidget,QVBoxLayout,QHBoxLayout,QLabel,QPushButton,QSplitter,QCheckBox,QDoubleSpinBox

from ..segmentation.organ_reconstruction import grid_from_volume_geometry
from .slicer3d_window import _InteractiveSliceView,_compose_mask_overlay,_color_to_rgb
from .mpr_dialog import _normalize_to_u8
from .threejs_view import ThreeJSViewWidget


class ThreeJSWorkspace(QWidget):
    snapshotRequested = Signal()

    def __init__(self, prepared, parent=None, *, wc=None, ww=None):
        super().__init__(parent)
        self.prepared=prepared
        self.volume=np.asarray(prepared.volume)
        self.geometry=prepared.geometry
        if self.volume.ndim != 3 or tuple(self.volume.shape) != tuple(self.geometry.shape):
            raise ValueError('Image volume and patient geometry do not match')
        self._closing=False
        self._mask=None
        self._pending=None
        self._pending_stale=False
        self._prior_item=None
        self._cut_request=None
        self._cut_task=None
        self._cut_key=None
        self._cut_generation=0
        self._volume_generation=0
        self._volume_task=None
        self._volume_path=None
        self._color='#ef9b69'
        self._opacity=.38
        self._stale=False
        image=prepared.images[len(prepared.images)//2] if prepared.images else None
        self._wc=float(wc if wc is not None else getattr(image,'window_center',40.0) or 40.0)
        self._ww=max(1.0,float(ww if ww is not None else getattr(image,'window_width',400.0) or 400.0))
        self._photometric=str(getattr(image,'photometric','MONOCHROME2') or 'MONOCHROME2')
        self._modality=str(getattr(image,'modality','') or '').upper()
        self.setStyleSheet('ThreeJSWorkspace { background: #202a35; color: #dce8f3; }')
        root=QVBoxLayout(self);root.setContentsMargins(5,5,5,5);root.setSpacing(5)
        toolbar=QHBoxLayout()
        title=QLabel('3D + linked slices');title.setStyleSheet('font-weight:700; font-size:14px; color:#69b7f4')
        self.update_button=QPushButton('Update from active segment')
        self.update_button.setToolTip('Capture the selected segment; later edits require another update.')
        self.update_button.clicked.connect(self.snapshotRequested)
        self.texture_checkbox=QCheckBox('Image-modulated surface')
        self.texture_checkbox.setChecked(True)
        self.texture_checkbox.setToolTip('Sample the matched CT/MRI at surface vertices; apply by updating the active segment. Internal lesions are not visible on the exterior surface.')
        self.texture_checkbox.setStyleSheet('color:#dce8f3')
        self.texture_checkbox.toggled.connect(self._mapping_setting_changed)
        self.cutaway_checkbox=QCheckBox('Axial image cutaway')
        self.cutaway_checkbox.setStyleSheet('color:#dce8f3')
        self.cutaway_checkbox.setToolTip('Clip the mesh at the current axial slice and show source CT/MRI inside the active segmentation. Rotate the view to inspect it. Not exported.')
        self.cutaway_checkbox.toggled.connect(self._request_cutaway)
        self.status=QLabel('Open Segmentation, select a structure and update this snapshot.')
        self.status.setWordWrap(True);self.status.setStyleSheet('color:#dce8f3')
        toolbar.addWidget(title);toolbar.addWidget(self.update_button);toolbar.addWidget(self.status,1);root.addLayout(toolbar)
        settings=QHBoxLayout();settings.addWidget(self.texture_checkbox);settings.addWidget(self.cutaway_checkbox)
        self.wc_spin=QDoubleSpinBox();self.wc_spin.setRange(-1e9,1e9);self.wc_spin.setDecimals(1);self.wc_spin.setValue(self._wc);self.wc_spin.setPrefix('W/L center ');self.wc_spin.setMaximumWidth(155)
        self.ww_spin=QDoubleSpinBox();self.ww_spin.setRange(1,1e9);self.ww_spin.setDecimals(1);self.ww_spin.setValue(self._ww);self.ww_spin.setPrefix('width ');self.ww_spin.setMaximumWidth(120)
        self.wc_spin.valueChanged.connect(self._window_changed);self.ww_spin.valueChanged.connect(self._window_changed)
        settings.addWidget(self.wc_spin);settings.addWidget(self.ww_spin);settings.addStretch(1);root.addLayout(settings)
        projection=QHBoxLayout()
        self.intensity_checkbox=QCheckBox('Internal bright-intensity projection')
        self.intensity_checkbox.setStyleSheet('color:#dce8f3')
        self.intensity_checkbox.setToolTip('Maximum-intensity projection inside the selected segment. This is not lesion detection or lesion segmentation.')
        self.intensity_checkbox.toggled.connect(self._intensity_toggled)
        self.intensity_threshold=QDoubleSpinBox();self.intensity_threshold.setRange(0,1);self.intensity_threshold.setSingleStep(.05);self.intensity_threshold.setValue(.65);self.intensity_threshold.setPrefix('Bright above ');self.intensity_threshold.setMaximumWidth(145)
        self.intensity_opacity=QDoubleSpinBox();self.intensity_opacity.setRange(0,1);self.intensity_opacity.setSingleStep(.05);self.intensity_opacity.setValue(.70);self.intensity_opacity.setPrefix('Intensity opacity ');self.intensity_opacity.setMaximumWidth(165)
        self.intensity_threshold.valueChanged.connect(self._send_intensity_controls);self.intensity_opacity.valueChanged.connect(self._send_intensity_controls)
        self.intensity_value_label=QLabel();self.intensity_value_label.setStyleSheet('color:#dce8f3')
        projection.addWidget(self.intensity_checkbox);projection.addWidget(self.intensity_threshold);projection.addWidget(self.intensity_opacity);projection.addWidget(self.intensity_value_label);projection.addStretch(1);root.addLayout(projection)
        self.axial=_InteractiveSliceView('Source axial',QColor('#ef6666'),'axial',self)
        self.coronal=_InteractiveSliceView('Source coronal',QColor('#67c96e'),'coronal',self)
        self.sagittal=_InteractiveSliceView('Source sagittal',QColor('#f1c85f'),'sagittal',self)
        for pane,accent in ((self.axial,'#ef7777'),(self.coronal,'#75d27d'),(self.sagittal,'#f1c85f')):
            pane.title_label.setStyleSheet('font-weight:700; font-size:12px; color:'+accent)
        self.three=ThreeJSViewWidget(self)
        self.three.meshLoaded.connect(self._mesh_ready)
        self.three.viewerError.connect(self._mesh_error)
        self.three.statusMessage.connect(self._mesh_status)
        self.three._bridge.intensityVolumeStatus.connect(self._intensity_status)
        self.three.pointPickedLPS.connect(self.set_patient_point)
        self.three.styleChanged.connect(self._style_changed)
        self.three.removeRequested.connect(self._remove_surface)
        self.three.setMinimumSize(280,180)
        top=QSplitter(Qt.Orientation.Horizontal);top.setChildrenCollapsible(False);top.addWidget(self.axial);top.addWidget(self.coronal)
        bottom=QSplitter(Qt.Orientation.Horizontal);bottom.setChildrenCollapsible(False);bottom.addWidget(self.sagittal);bottom.addWidget(self.three)
        split=QSplitter(Qt.Orientation.Vertical);split.setChildrenCollapsible(False);split.addWidget(top);split.addWidget(bottom);root.addWidget(split,1)
        for splitter in (top,bottom,split):
            splitter.setStretchFactor(0,1);splitter.setStretchFactor(1,1);splitter.setSizes([500,500])
        self._splitters=(split,top,bottom)
        for view,count in zip((self.axial,self.coronal,self.sagittal),self.volume.shape):
            view.slider.setRange(0,int(count)-1);view.slider.setValue(int(count)//2)
            view.slider.valueChanged.connect(self._refresh)
        self.axial.crosshairPicked.connect(lambda x,y:self._picked('axial',x,y))
        self.coronal.crosshairPicked.connect(lambda x,y:self._picked('coronal',x,y))
        self.sagittal.crosshairPicked.connect(lambda x,y:self._picked('sagittal',x,y))
        self._send_intensity_controls();self._refresh()

    def install_snapshot(self, mask, *, name, color, opacity=.75):
        source=np.asarray(mask)
        if self._closing or source.shape != self.volume.shape or source.ndim != 3:
            raise ValueError('Segment snapshot must match the displayed image volume grid')
        if not self.three.web_engine_available:
            raise RuntimeError('Three.js WebEngine is unavailable')
        # Snapshot is copied by the segmentation worker; make it immutable so
        # the 3D worker and slice views share exactly the same data.
        source.setflags(write=False)
        if self.intensity_checkbox.isChecked():self.intensity_checkbox.setChecked(False)
        key='active-segment'
        self._pending_stale=False
        self._prior_item=self.three._organ_items.get(key)
        self._pending=(source,str(name),str(color),float(opacity),None)
        image_grid=grid_from_volume_geometry(self.geometry)
        texture = {'volume':self.volume,'grid':image_grid,'center':self._wc,'width':self._ww,
                   'photometric':self._photometric} if self.texture_checkbox.isChecked() else None
        self.three.add_organ_mask(source,image_grid,organ_id=key,
            name=str(name),color=color,opacity=float(opacity),visible=True,image_texture=texture,
            input_metadata={'source':'revision-checked segmentation snapshot','clinical_alignment_verified':False})
        self._pending=(source,str(name),str(color),float(opacity),self.three._organ_versions[key])
        self.update_button.setEnabled(False);self.three.setEnabled(False)
        self.status.setText('Building the selected segment; the previous 3D and overlays remain until ready.')

    def _mesh_ready(self,key,faces,vertices):
        if key!='active-segment' or self._pending is None:return
        source,name,color,opacity,version=self._pending
        if self.three._viewer_confirmed.get(key)!=version:return
        self._pending=None;self._prior_item=None;self.three.setEnabled(True);self._mask=source;self._color=color;self._opacity=min(.65,max(.18,opacity))
        self._stale=self._pending_stale;self.update_button.setEnabled(True)
        if self._stale:
            self.status.setText('Segmentation changed during reconstruction: 3D and overlays show an older snapshot. Select Update.')
        else:
            self.status.setText(f'{name}: snapshot mapped in all views. Later edits require Update. Experimental; verify source slices.')
        self._refresh()

    def _mesh_error(self,message):
        if self._pending is not None:
            pending=self._pending
            QTimer.singleShot(0, lambda: self._rollback_snapshot('3D update failed; previous 3D and overlays retained. '+str(message))
                if not self._closing and self._pending is pending else None)

    def _mesh_status(self,message):
        if self._pending is not None and 'surface update cancelled' in str(message).lower():
            self._rollback_snapshot('3D update cancelled; previous 3D and overlays retained.')

    def _rollback_snapshot(self,message):
        key='active-segment'
        if self._prior_item is None:
            self.three._organ_items.pop(key,None)
        else:
            self.three._organ_items[key]=self._prior_item
        self._prior_item=None;self._pending=None;self.three.setEnabled(True);self.update_button.setEnabled(True)
        self.status.setText(message)

    def mark_stale(self):
        if self._pending is not None:
            self._pending_stale=True
        if self._mask is not None:
            self._stale=True
            self.status.setText('Segmentation changed: displayed 3D and overlays are an older snapshot. Select Update.')

    def _remove_surface(self,key):
        self.three.remove_organ(key)
        if key=='active-segment':
            self._mask=None;self._pending=None;self.update_button.setEnabled(True);self._request_cutaway()
            if self.intensity_checkbox.isChecked():self.intensity_checkbox.setChecked(False)
            self.status.setText('Surface removed; select Update to load a segment.');self._refresh()

    def _style_changed(self,key,color,opacity):
        if key=='active-segment' and self._mask is not None:
            self._color=str(color);self._opacity=min(.65,max(.18,float(opacity)));self._refresh()

    def set_patient_point(self,x,y,z):
        vox=np.asarray(self.geometry.patient_to_voxel(np.array([x,y,z],dtype=float)),dtype=float)
        shape=np.asarray(self.volume.shape)
        if not np.isfinite(vox).all() or np.any(vox < -.51) or np.any(vox > shape-.49):
            self.status.setText('Picked point is outside the displayed image grid; slices were not moved.')
            return
        vals=np.clip(np.rint(vox).astype(int),0,shape-1)
        self._set_indices(*map(int,vals))

    def _set_indices(self,z,y,x):
        for view,value in zip((self.axial,self.coronal,self.sagittal),(z,y,x)):
            view.slider.blockSignals(True);view.slider.setValue(value);view.slider.blockSignals(False)
        self._refresh()

    def _picked(self,plane,x,y):
        zdim,ydim,xdim=self.volume.shape
        z,y0,x0=(v.slider.value() for v in (self.axial,self.coronal,self.sagittal))
        view={'axial':self.axial,'coronal':self.coronal,'sagittal':self.sagittal}[plane]
        w,h=view._image_size
        nx,ny={'axial':(xdim,ydim),'coronal':(xdim,zdim),'sagittal':(ydim,zdim)}[plane]
        a=int(np.clip(round(x*nx/max(w,1)),0,nx-1));b=int(np.clip(round(y*ny/max(h,1)),0,ny-1))
        if plane=='axial':x0,y0=a,b
        elif plane=='coronal':x0,z=a,zdim-1-b
        else:y0,z=a,zdim-1-b
        self._set_indices(z,y0,x0)

    def _mapping_setting_changed(self,*_):
        if self._mask is not None:
            self.status.setText('Image modulation setting changed; select Update to apply it to the 3D surface.')

    def _window_changed(self,*_):
        self._wc=float(self.wc_spin.value());self._ww=float(self.ww_spin.value())
        if self._mask is not None and self.texture_checkbox.isChecked():
            self.status.setText('Window changed; select Update to remap the 3D surface. The slice views use the new window.')
        self._request_cutaway();self._send_intensity_controls();self._refresh()

    def _volume_controls(self):
        return {'center':self._wc,'width':self._ww,'threshold':self.intensity_threshold.value(),
                'opacity':self.intensity_opacity.value(),'invert':self._photometric.upper()=='MONOCHROME1'}

    def _send_intensity_controls(self,*_):
        import json
        if hasattr(self,'intensity_value_label'):
            if self._ww>1:
                threshold=float(self.intensity_threshold.value())
                if self._photometric.upper()=='MONOCHROME1':threshold=1-threshold
                raw=self._wc-.5-(self._ww-1)/2+threshold*(self._ww-1)
                operator='≤' if self._photometric.upper()=='MONOCHROME1' else '≥'
                units='HU' if self._modality=='CT' else 'image units'
                self.intensity_value_label.setText(f'{operator} {raw:.1f} {units} (approx.)')
            else:self.intensity_value_label.setText('Window threshold')
        if not self._closing and hasattr(self,'three'):
            self.three._send_to_page('setOrganIntensityControls',json.dumps(self._volume_controls()))

    def _revoke_volume_path(self):
        path=self._volume_path;self._volume_path=None
        if path and self.three._asset_server is not None:
            self.three._asset_server.revoke_mesh(path)

    def _intensity_toggled(self,enabled):
        import json
        if self._closing or not hasattr(self,'three'):return
        self._volume_generation+=1;generation=self._volume_generation
        if self._volume_task is not None:
            self._volume_task.cancel()
        self._revoke_volume_path()
        self.three._send_to_page('setOrganIntensityVolume',json.dumps({'enabled':False}))
        if not enabled:return
        if self._volume_task is not None:
            self.intensity_checkbox.setChecked(False)
            self.status.setText('Previous intensity preparation is still stopping; please retry shortly.')
            return
        if self._mask is None or self._pending is not None:
            self.intensity_checkbox.setChecked(False)
            self.status.setText('Load a current segment before enabling internal intensity projection.')
            return
        if self.cutaway_checkbox.isChecked():self.cutaway_checkbox.setChecked(False)
        from ..qt_tasks import run_background_task
        from ..segmentation.organ_volume import prepare_organ_volume
        mask=self._mask;grid=grid_from_volume_geometry(self.geometry)
        self.status.setText('Preparing native-resolution source image projection in a worker…')
        self.intensity_checkbox.setEnabled(False)
        handle_ref={}
        def clear_handle():
            if self._volume_task is handle_ref.get('handle'):
                self._volume_task=None
                self.intensity_checkbox.setEnabled(True)
        def work(progress=None):
            return prepare_organ_volume(self.volume,mask,grid,progress=progress)
        def done(result):
            clear_handle()
            if self._closing or generation!=self._volume_generation or not self.intensity_checkbox.isChecked() or self._mask is not mask:return
            payload,info=result
            try:
                self._volume_path=self.three._asset_server.publish_volume(payload)
                request={'enabled':True,'path':self._volume_path,**info,**self._volume_controls()}
                self.three._send_to_page('setOrganIntensityVolume',json.dumps(request,separators=(',',':')))
                self.status.setText('Uploading image intensities. Projection is not lesion segmentation.')
            except (RuntimeError,OSError,MemoryError) as exc:
                self.intensity_checkbox.setChecked(False)
                self.status.setText('Internal projection could not start: '+str(exc))
        def failed(message):
            clear_handle()
            if not self._closing and generation==self._volume_generation:
                self.intensity_checkbox.setChecked(False)
                self.status.setText('Internal projection unavailable: '+str(message))
        def cancelled():
            clear_handle()
            if not self._closing and generation==self._volume_generation:
                self.intensity_checkbox.setChecked(False)
                self.status.setText('Internal projection cancelled.')
        self._volume_task=run_background_task(self,title='Internal source intensity projection',
            label='Preparing native-resolution image region…',fn=work,on_done=done,on_error=failed,
            on_cancel=cancelled,maximum=3,cancellable=True,modal=False,minimum_duration_ms=400)
        handle_ref['handle']=self._volume_task

    def _intensity_status(self,status):
        import json
        if self._closing:return
        try:result=json.loads(status)
        except (ValueError,TypeError):return
        if result.get('error'):
            self._revoke_volume_path()
            if self.intensity_checkbox.isChecked():self.intensity_checkbox.setChecked(False)
            self.status.setText('Internal projection unavailable: '+str(result['error']))
        elif result.get('enabled') and self.intensity_checkbox.isChecked():
            self._revoke_volume_path()
            mode=result.get('interpolation','unknown')
            invalid=int(result.get('invalidInside',0))
            extra=f' {invalid:,} invalid source voxels excluded.' if invalid else ''
            self.status.setText(f'Bright-intensity projection ({mode} image sampling). Not a lesion segmentation; verify linked slices.'+extra)

    def _request_cutaway(self,*_):
        import json
        if self._closing:return
        self._cut_generation+=1
        generation=self._cut_generation
        self._cut_request=None
        self._cut_key=None
        self.three._send_to_page('setAxialCutaway',json.dumps({'enabled':False}))
        if self.cutaway_checkbox.isChecked() and self.intensity_checkbox.isChecked():
            self.intensity_checkbox.setChecked(False)
        if self.cutaway_checkbox.isChecked() and self._mask is not None:
            z=self.axial.slider.value()
            self._cut_key=(id(self._mask),z)
            self._cut_request=(generation,self._mask,z)
            QTimer.singleShot(100,self._start_cutaway)

    def _start_cutaway(self):
        if self._closing or self._cut_task is not None or self._cut_request is None:return
        from ..qt_tasks import run_background_task
        from ..segmentation.image_cutaway import make_axial_cutaway
        import json
        request=self._cut_request;self._cut_request=None
        generation,mask,z=request
        grid=grid_from_volume_geometry(self.geometry)
        def work(progress=None):
            return make_axial_cutaway(self.volume,mask,grid,z,center=self._wc,width=self._ww,
                                      photometric=self._photometric,progress=progress)
        def done(result):
            self._cut_task=None
            if not self._closing and generation==self._cut_generation and self.cutaway_checkbox.isChecked():
                self.three._send_to_page('setAxialCutaway',json.dumps(result,separators=(',',':')))
                if result.get('invalid_pixels'):
                    self.status.setText(f"Cutaway contains {result['invalid_pixels']:,} invalid source pixels; these are transparent, not image data.")
            if self._cut_request is not None and not self._closing:QTimer.singleShot(0,self._start_cutaway)
        def failed(message):
            self._cut_task=None
            if not self._closing and generation==self._cut_generation:
                self.status.setText('Cutaway unavailable; linked slices remain available: '+str(message))
            if self._cut_request is not None and not self._closing:QTimer.singleShot(0,self._start_cutaway)
        def cancelled():
            self._cut_task=None
            if self._cut_request is not None and not self._closing:QTimer.singleShot(0,self._start_cutaway)
        self._cut_task=run_background_task(self,title='Source image cutaway',label='Preparing source slice…',
            fn=work,on_done=done,on_error=failed,on_cancel=cancelled,maximum=1,cancellable=True,
            modal=False,minimum_duration_ms=600)

    def _refresh(self,*_):
        if self._closing:return
        z,y,x=(v.slider.value() for v in (self.axial,self.coronal,self.sagittal))
        if self.cutaway_checkbox.isChecked() and self._mask is not None and self._cut_key!=(id(self._mask),z):
            self._request_cutaway()
        zd,yd,xd=self.volume.shape
        planes=(self.volume[z,:,:],self.volume[::-1,y,:],self.volume[::-1,:,x])
        masks=(None,None,None) if self._mask is None else (self._mask[z,:,:],self._mask[::-1,y,:],self._mask[::-1,:,x])
        spacing=(self.geometry.spacing_col,self.geometry.spacing_row,self.geometry.spacing_slice)
        specs=((self.axial,x,y,spacing[0],spacing[1],z,zd),
               (self.coronal,x,zd-1-z,spacing[0],spacing[2],y,yd),
               (self.sagittal,y,zd-1-z,spacing[1],spacing[2],x,xd))
        for image,mask,(view,cx,cy,sx,sy,index,total) in zip(planes,masks,specs):
            gray=_normalize_to_u8(image,self._wc,self._ww,photometric=self._photometric)
            qimg=_compose_mask_overlay(gray,mask,_color_to_rgb(self._color),self._opacity)
            # Physical aspect correction; capped to avoid unbounded pixmaps.
            w,h=qimg.width(),qimg.height();scale=1/max(min(sx,sy),1e-9)
            pw,ph=w*sx*scale,h*sy*scale;shrink=min(1.0,1536/max(pw,ph,1))
            qimg=qimg.scaled(max(1,int(round(pw*shrink))),max(1,int(round(ph*shrink))),Qt.AspectRatioMode.IgnoreAspectRatio,Qt.TransformationMode.FastTransformation)
            view.set_image(qimg,round(cx*qimg.width()/w),round(cy*qimg.height()/h),
                'Source-grid slice · not diagnostic','')
            view.index_label.setText(f'{index+1} / {total}')

    def shutdown_background(self):
        if self._closing:return
        self._closing=True;self._cut_generation+=1;self._cut_request=None
        self._volume_generation+=1
        if self._volume_task is not None:
            try:self._volume_task.cancel()
            except RuntimeError:pass
        self._revoke_volume_path()
        if self._cut_task is not None:
            try:self._cut_task.cancel()
            except RuntimeError:pass
        self.three.shutdown_background();self._pending=None;self._mask=None
