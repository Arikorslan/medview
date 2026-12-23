"""Optional NVIDIA CUDA volume operations for the experimental SDF pipeline.

CuPy is optional; importing this module never initializes a CUDA context. These
operations must run in a worker, not on the Qt GUI thread. Graphics availability
is not evidence of CUDA compute support. No automatic CPU fallback is performed.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from .signed_distance import SignedDistanceField
from ..organ_reconstruction import PatientGrid, validate_grid


class CUDAUnavailable(RuntimeError):
    """CUDA/CuPy is unavailable or has insufficient resources."""


@dataclass(frozen=True, slots=True)
class CUDADeviceInfo:
    device_id: int
    name: str
    free_bytes: int
    total_bytes: int
    budget_bytes: int


class CUDACompute:
    """Run selected volume operations on one CUDA device with a private pool."""
    def __init__(self, cp, ndi, info: CUDADeviceInfo):
        self.cp, self.ndi, self.info = cp, ndi, info

    @classmethod
    def detect(cls, device_id=0):
        try:
            import cupy as cp
            from cupyx.scipy import ndimage as ndi
            if not callable(getattr(ndi,'distance_transform_edt',None)) or not callable(getattr(ndi,'label',None)):
                raise CUDAUnavailable('Installed CuPy lacks the required CUDA distance-transform or label operation.')
            count=int(cp.cuda.runtime.getDeviceCount())
            if count <= int(device_id):
                raise CUDAUnavailable('No usable NVIDIA CUDA device was found.')
            with cp.cuda.Device(int(device_id)):
                free,total=map(int,cp.cuda.runtime.memGetInfo())
                props=cp.cuda.runtime.getDeviceProperties(int(device_id))
                name=props.get('name',props.get(b'name',b'NVIDIA CUDA device'))
                if isinstance(name,bytes): name=name.decode('utf-8',errors='replace').rstrip('\x00')
                budget=min(int(free*.35),3_000_000_000)
                if budget < 64_000_000:
                    raise CUDAUnavailable('Insufficient free GPU memory for a safe CUDA reconstruction budget.')
            return cls(cp,ndi,CUDADeviceInfo(int(device_id),str(name),free,total,budget))
        except CUDAUnavailable:
            raise
        except ImportError as exc:
            raise CUDAUnavailable('CUDA reconstruction needs a compatible CuPy installation; graphics support alone is not CUDA.') from exc
        except Exception as exc:
            raise CUDAUnavailable(f'CUDA device could not be initialized: {exc}') from exc

    def ensure_budget(self, estimate: int, stage: str):
        # Device availability can change while other software is using the GPU.
        try:
            with self.cp.cuda.Device(self.info.device_id):
                free,_=self.cp.cuda.runtime.memGetInfo()
            effective=min(self.info.budget_bytes,int(free*.35))
        except Exception as exc:
            raise CUDAUnavailable(f'Unable to query free CUDA memory: {exc}') from exc
        if int(estimate)>effective:
            raise CUDAUnavailable(f'{stage} needs an estimated {int(estimate):,} GPU bytes, above the current safe budget of {effective:,}; no lower-resolution result was substituted.')

    def signed_distance(self, mask_zyx, grid: PatientGrid, sigma_mm: float, *, max_host_bytes: int):
        """Return host float32 field; both CUDA and CPU RAM remain necessary."""
        cp,ndi=self.cp,self.ndi
        source=np.asarray(mask_zyx)
        validate_grid(grid)
        if source.ndim!=3 or source.shape!=grid.shape_zyx or source.dtype.kind not in 'buif':
            raise ValueError('Binary mask and patient grid do not match')
        # Scan bounded slabs rather than making multiple full-volume Boolean
        # temporaries just to validate the host input.
        any_foreground = any_background = False
        for slab in source:
            if not np.all((slab == 0) | (slab == 1)):
                raise ValueError('CUDA SDF requires a nonempty, non-full binary mask')
            any_foreground |= bool(np.any(slab))
            any_background |= bool(np.any(slab == 0))
        if not any_foreground or not any_background:
            raise ValueError('CUDA SDF requires a nonempty, non-full binary mask')
        direction=np.asarray(grid.direction_xyz)
        if not np.allclose(direction.T@direction,np.eye(3),atol=1e-6,rtol=0):
            raise ValueError('CUDA SDF requires an orthogonal grid')
        sigma=float(sigma_mm)
        if not np.isfinite(sigma) or sigma<0:
            raise ValueError('SDF sigma must be finite and nonnegative')
        spacing=np.asarray(grid.spacing_xyz[::-1],dtype=np.float64)
        pad_float=np.ceil(4*sigma/spacing)+2
        if not np.isfinite(pad_float).all() or np.any(pad_float>max_host_bytes//4):
            raise ValueError('CUDA SDF padding exceeds the host-memory limit')
        padding=np.maximum(2,pad_float.astype(np.int64))
        shape=tuple(int(n)+2*int(p) for n,p in zip(source.shape,padding))
        voxels=math.prod(shape)
        host_estimate=voxels*4
        if max_host_bytes<=0 or host_estimate>int(max_host_bytes):
            raise ValueError(f'CUDA SDF output needs {host_estimate:,} host bytes, above the host output limit')
        self.ensure_budget(voxels*96,'CUDA SDF')
        pool=cp.cuda.MemoryPool()
        gpu_mask=gpu_inside=gpu_outside=gpu_field=None
        try:
            with cp.cuda.Device(self.info.device_id), cp.cuda.using_allocator(pool.malloc):
                gpu_mask=cp.pad(cp.asarray(source,dtype=cp.bool_),tuple((int(x),int(x)) for x in padding),mode='constant',constant_values=False)
                # Use float64 distances for parity with SciPy; conversion to
                # float32 occurs only after subtraction, as in the CPU path.
                gpu_inside=ndi.distance_transform_edt(gpu_mask,sampling=tuple(spacing),float64_distances=True)
                gpu_outside=ndi.distance_transform_edt(~gpu_mask,sampling=tuple(spacing),float64_distances=True)
                gpu_outside-=gpu_inside
                del gpu_inside;gpu_inside=None
                gpu_field=gpu_outside.astype(cp.float32)
                del gpu_outside;gpu_outside=None
                if sigma:
                    gpu_field=ndi.gaussian_filter(gpu_field,sigma=tuple(sigma/spacing),mode='nearest')
                cp.cuda.get_current_stream().synchronize()
                values=cp.asnumpy(gpu_field)
        except Exception as exc:
            if isinstance(exc,(ValueError,CUDAUnavailable,InterruptedError)): raise
            raise CUDAUnavailable(f'CUDA SDF failed; previous surface retained: {exc}') from exc
        finally:
            del gpu_mask,gpu_inside,gpu_outside,gpu_field
            pool.free_all_blocks()
        if not np.isfinite(values).all() or not (float(values.min())<0<float(values.max())):
            raise ValueError('Smoothing removed the zero-level surface; choose a lower sigma')
        origin=np.asarray(grid.origin_xyz)-grid.basis_xyz@np.asarray(padding[::-1],dtype=float)
        padded_grid=PatientGrid(shape,grid.spacing_xyz,tuple(origin),direction)
        # The return field estimate is for GPU-stage temporary memory; not total
        # application CPU or GPU usage.
        return SignedDistanceField(values,padded_grid,tuple(int(x) for x in padding),sigma,voxels*96)

    def component_counts(self, first, second, *, progress=None):
        """Count six-connected components in two equal source-grid masks."""
        cp,ndi=self.cp,self.ndi
        a,b=np.asarray(first,dtype=bool),np.asarray(second,dtype=bool)
        if a.ndim!=3 or a.shape!=b.shape:
            raise ValueError('Component QA masks must have equal 3D shapes')
        # Label arrays, union-find/intermediate allocations and input buffers.
        self.ensure_budget(int(a.size)*48,'CUDA component checking')
        pool=cp.cuda.MemoryPool()
        results=[]
        try:
            with cp.cuda.Device(self.info.device_id), cp.cuda.using_allocator(pool.malloc):
                for index,mask in enumerate((a,b)):
                    if progress: progress(index)
                    data=cp.asarray(mask,dtype=cp.bool_)
                    labels,count=ndi.label(data)  # default 6-connectivity in 3D
                    cp.cuda.get_current_stream().synchronize()
                    results.append(int(count))
                    del labels,data
                    pool.free_all_blocks()
        except Exception as exc:
            if isinstance(exc,(ValueError,CUDAUnavailable,InterruptedError)): raise
            raise CUDAUnavailable(f'CUDA component checking failed; previous surface retained: {exc}') from exc
        finally:
            pool.free_all_blocks()
        return tuple(results)
