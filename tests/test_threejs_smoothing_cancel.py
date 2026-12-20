"""Long Taubin work checks cancellation between bounded smoothing chunks."""
import numpy as np
import pytest

from medview.segmentation.organ_reconstruction import PatientGrid
from medview.segmentation.threejs_mesh_service import MeshBuildOptions, build_organ_glb


def test_taubin_smoothing_checks_cancellation_between_chunks(tmp_path):
    z,y,x=np.ogrid[:40,:40,:40]
    mask=(((z-20)/12)**2+((y-20)/10)**2+((x-20)/8)**2<1).astype(np.uint8)
    grid=PatientGrid(mask.shape,(1,1,1),(0,0,0),np.eye(3))
    before=mask.copy()
    progress_calls=[]
    def cancel_after_first_chunk(value,maximum,text):
        if text.startswith("Smoothing display surface"):
            progress_calls.append(text)
            raise RuntimeError("cancelled by test")
    with pytest.raises(RuntimeError,match="cancelled by test"):
        build_organ_glb(mask,grid,organ_id="cancel",cache_dir=tmp_path,
            options=MeshBuildOptions(smoothing_iterations=30,target_face_count=None,
                preserve_volume=False,detail_protection=False,smoothing_sigma_max_mm=0.5,
                taubin_iterations=120),progress=cancel_after_first_chunk)
    assert progress_calls
    assert np.array_equal(mask,before)
