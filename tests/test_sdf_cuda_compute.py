"""CUDA planning, fail-closed behavior and numerical contracts.

Fake backend tests use NumPy/SciPy and do not establish real GPU correctness.
The optional hardware test explicitly skips when CUDA/CuPy is unavailable.
"""
from contextlib import nullcontext
from types import SimpleNamespace
import numpy as np
import pytest
from scipy import ndimage
from medview.segmentation.engine3d.cuda_compute import CUDACompute, CUDADeviceInfo, CUDAUnavailable
from medview.segmentation.engine3d.signed_distance import build_signed_distance_field
from medview.segmentation.engine3d.sdf_surface import reconstruct_sdf_surface, SDFProfile
from medview.segmentation.organ_reconstruction import PatientGrid


class _Pool:
    def __init__(self):self.released=0
    def malloc(self,*args):return None
    def free_all_blocks(self):self.released+=1


def _fake_cuda(free=10_000_000_000):
    pools=[]
    def pool():
        x=_Pool();pools.append(x);return x
    runtime=SimpleNamespace(memGetInfo=lambda:(free,free))
    cuda=SimpleNamespace(Device=lambda _:nullcontext(),using_allocator=lambda _:nullcontext(),
        MemoryPool=pool,runtime=runtime,get_current_stream=lambda:SimpleNamespace(synchronize=lambda:None))
    cp=SimpleNamespace(cuda=cuda,bool_=np.bool_,float32=np.float32,
        asarray=np.asarray,asnumpy=np.asarray,pad=np.pad)
    def edt(a,*,sampling,float64_distances):
        assert float64_distances is True
        return ndimage.distance_transform_edt(a,sampling=sampling)
    ndi=SimpleNamespace(distance_transform_edt=edt,gaussian_filter=ndimage.gaussian_filter,label=ndimage.label)
    info=CUDADeviceInfo(0,'fake CUDA (not hardware)',free,free,min(int(free*.35),3_000_000_000))
    return CUDACompute(cp,ndi,info),pools


def test_simulated_cuda_sdf_matches_cpu_and_frees_pool():
    gpu,pools=_fake_cuda()
    mask=np.zeros((13,15,17),np.uint8);mask[3:10,4:11,5:12]=1;original=mask.copy()
    grid=PatientGrid(mask.shape,(.7,1.1,2.0),(-20,15,40),np.eye(3))
    a=build_signed_distance_field(mask,grid,sigma_mm=.5)
    b=gpu.signed_distance(mask,grid,.5,max_host_bytes=20_000_000)
    np.testing.assert_allclose(a.values_zyx,b.values_zyx,atol=1e-6,rtol=0)
    np.testing.assert_allclose(a.grid.origin_xyz,b.grid.origin_xyz)
    np.testing.assert_array_equal(mask,original)
    assert pools and all(p.released for p in pools)


def test_simulated_cuda_counts_all_components_and_pipeline_reports_backend():
    gpu,pools=_fake_cuda()
    mask=np.zeros((48,48,48),np.uint8);mask[4:39,4:39,4:39]=1;mask[44,44,44]=1
    second=mask.copy();second[44,44,44]=0
    assert gpu.component_counts(mask,second)==(2,1)
    grid=PatientGrid(mask.shape,(1,1,1),(-8,3,4),np.eye(3))
    result=reconstruct_sdf_surface(mask,grid,profile=SDFProfile('gpu-test',0),target_spacing_mm=2,
        max_working_bytes=250_000,max_voxels=1_000_000,cuda_compute=gpu)
    assert result.report['compute_backend']=='cuda' and result.report['component_qa_backend']=='cuda'
    assert result.report['component_qa_available'] is True
    assert result.report['source_components_6_connected']==2
    assert not any('component counting was skipped' in w for w in result.report['warnings'])
    assert all(p.released for p in pools)


def test_cuda_resource_preflight_fails_without_coarsening():
    gpu,_=_fake_cuda(free=200_000_000)
    mask=np.zeros((22,22,22),np.uint8);mask[4:18,4:18,4:18]=1
    grid=PatientGrid(mask.shape,(.7,.7,1.4),(0,0,0),np.eye(3))
    with pytest.raises(CUDAUnavailable,match='no lower-resolution result was substituted'):
        gpu.ensure_budget(200_000_000,'test')
    with pytest.raises(ValueError,match='host'):
        gpu.signed_distance(mask,grid,.5,max_host_bytes=100)


def test_real_cuda_matches_scipy_when_hardware_is_available():
    try:gpu=CUDACompute.detect()
    except CUDAUnavailable as exc:pytest.skip(str(exc))
    mask=np.zeros((18,20,22),np.uint8);mask[3:14,4:15,5:16]=1;mask[15,18,20]=1
    grid=PatientGrid(mask.shape,(.7,1.1,2.0),(-20,15,40),np.eye(3))
    cpu=build_signed_distance_field(mask,grid,sigma_mm=.5)
    cuda=gpu.signed_distance(mask,grid,.5,max_host_bytes=20_000_000)
    np.testing.assert_allclose(cuda.values_zyx,cpu.values_zyx,atol=1e-4,rtol=1e-5)
    assert gpu.component_counts(mask,mask)==(2,2)


def test_simulated_cuda_component_cancellation_releases_pool():
    gpu,pools=_fake_cuda()
    mask=np.zeros((8,8,8),bool);mask[2:4,2:4,2:4]=True
    def cancel(_):raise InterruptedError('cancelled')
    with pytest.raises(InterruptedError,match='cancelled'):
        gpu.component_counts(mask,mask,progress=cancel)
    assert pools and pools[-1].released


def test_viewer_cuda_requests_native_resolution_and_never_silently_falls_back(monkeypatch):
    from medview.segmentation.engine3d import sdf_viewer_adapter as adapter
    gpu,_=_fake_cuda()
    monkeypatch.setattr(CUDACompute,'detect',classmethod(lambda cls:gpu))
    observed={}
    def fail(mask,grid,**kwargs):
        observed.update(kwargs)
        raise CUDAUnavailable('test GPU budget exceeded')
    monkeypatch.setattr(adapter,'reconstruct_sdf_surface',fail)
    mask=np.zeros((12,12,12),np.uint8);mask[2:9,2:9,2:9]=1
    grid=PatientGrid(mask.shape,(.7,1.2,2.0),(0,0,0),np.eye(3))
    with pytest.raises(CUDAUnavailable,match='budget exceeded'):
        adapter.build_sdf_viewer_assets(mask,grid,organ_id='a',name='test',profile_name='preview',compute_backend='cuda')
    assert observed['target_spacing_mm']==.7 and observed['cuda_compute'] is gpu
    assert observed['max_voxels']==24_000_000
