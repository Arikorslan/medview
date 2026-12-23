# High-Quality 3D Anatomical Reconstruction Pipeline

## Implementation specification for the PySide6 DICOM viewer

**Project context:** Existing application uses TotalSegmentator for
anatomical segmentation, Python/scikit-image Marching Cubes for surface
extraction, GLB for model interchange, and Three.js for interactive 3D
rendering.

**Observed defect:** Reconstructed models show visible voxel
stair-stepping, especially along the slice direction.

**Primary objective:** Build a reusable, testable reconstruction
subsystem that converts 3D segmentation masks into smooth, anatomically
faithful, correctly oriented GLB meshes. Keep Three.js as the renderer.
Fix the geometry pipeline before attempting another renderer
replacement.

> This is an engineering specification for visualization. Smoothing must
> never be presented as improving diagnostic accuracy. Preserve the
> original segmentation and provide an unsmoothed reference. All
> reconstructed models must remain traceable to their source image and
> segmentation.

------------------------------------------------------------------------

# 1. Required outcome

The subsystem must:

1.  Accept 3D label maps or binary masks from TotalSegmentator, MONAI,
    or manual segmentation.
2.  Read and preserve physical image geometry: voxel spacing, origin,
    direction cosines, dimensions, and coordinate convention.
3.  Resample masks to a suitable near-isotropic grid without inventing
    anatomical detail.
4.  Reduce staircase artifacts using a physically calibrated signed
    distance field (SDF).
5.  Extract the zero-level surface using scikit-image Lewiner Marching
    Cubes.
6.  Apply conservative mesh smoothing and optional mesh optimization.
7.  Validate geometry, topology, orientation, and physical dimensions.
8.  Export named GLB meshes with materials and metadata.
9.  Load GLB files in the existing Three.js viewer with smooth normals,
    suitable lighting, antialiasing, and PBR materials.
10. Keep an immutable link to the original segmentation and allow
    side-by-side/overlay comparison.
11. Support configurable profiles for preview, high quality, and ultra
    quality.
12. Run expensive operations off the GUI thread and report progress,
    cancellation, and errors.

## Explicit non-goals

-   Do not replace Three.js solely because the input mesh is rough.
-   Do not use subdivision as a substitute for correct volume
    reconstruction.
-   Do not smooth away lesions, small vessels, foramina, cortical
    details, or thin structures.
-   Do not claim that interpolation or smoothing restores information
    absent from the original scan.
-   Do not change the source DICOM series or TotalSegmentator output.
-   Do not silently flip axes, change units, or discard DICOM geometry.

------------------------------------------------------------------------

# 2. Architecture

``` text
DICOM series / source volume
          |
          v
Image geometry adapter
  - spacing, origin, direction
  - coordinate convention
  - source UID / provenance
          |
          v
Segmentation adapter
  - TotalSegmentator label map
  - MONAI output
  - manual binary mask
          |
          v
Mask validation and isolation
  - select one label
  - validate empty/full masks
  - optional connected components
          |
          v
Physical-space resampling
  - near-isotropic grid
  - nearest-neighbour for labels
          |
          v
Signed distance field
  - physical distances in mm
  - Gaussian smoothing in mm
  - padded exterior
          |
          v
Lewiner Marching Cubes
  - level = 0
  - step_size = 1
  - degenerate triangles disabled
          |
          v
Coordinate transformation
  - array Z,Y,X -> physical LPS/RAS/world
  - preserve origin and direction
          |
          v
Mesh refinement
  - conservative Taubin smoothing
  - normals and topology checks
  - optional decimation
          |
          v
Quality validation
  - dimensions / volume / surface area
  - components / holes / winding
  - comparison against original mask
          |
          v
GLB export + manifest
          |
          v
Three.js GLTFLoader
  - PBR material
  - soft lighting
  - antialiasing
  - interactive anatomy tools
```

## Suggested package structure

Integrate into the existing repository without breaking current imports.
Adjust the root package name to match the application.

``` text
3d_reconstruction/
├── __init__.py
├── core/
│   ├── geometry_context.py
│   ├── coordinate_transform.py
│   ├── reconstruction_config.py
│   ├── reconstruction_result.py
│   └── exceptions.py
├── adapters/
│   ├── totals_segmentator_adapter.py
│   ├── monai_adapter.py
│   └── sitk_image_adapter.py
├── volume/
│   ├── mask_validation.py
│   ├── label_selection.py
│   ├── isotropic_resampler.py
│   └── connected_components.py
├── refinement/
│   ├── signed_distance_field.py
│   ├── distance_field_smoothing.py
│   ├── mask_cleanup.py
│   └── mesh_smoothing.py
├── extraction/
│   └── marching_cubes_extractor.py
├── optimization/
│   ├── mesh_validation.py
│   ├── mesh_decimation.py
│   └── mesh_subdivision.py
├── export/
│   ├── glb_exporter.py
│   ├── material_manager.py
│   └── manifest_writer.py
├── pipeline/
│   ├── reconstruction_pipeline.py
│   ├── reconstruction_profiles.py
│   └── pipeline_worker.py
└── tests/
    ├── test_sdf.py
    ├── test_resampling.py
    ├── test_marching_cubes.py
    ├── test_coordinate_transform.py
    ├── test_mesh_quality.py
    ├── test_glb_roundtrip.py
    └── test_anatomical_preservation.py
```

------------------------------------------------------------------------

# 3. Dependencies

Use the existing project environment and pin tested versions in the
project's dependency lock file. Do not install arbitrary latest versions
into the production environment without running tests.

Core dependencies:

``` bash
pip install numpy scipy scikit-image SimpleITK trimesh
```

Optional tools:

``` bash
pip install open3d
```

Use Open3D only if a required mesh operation is not adequately supported
by Trimesh. Avoid maintaining two competing mesh representations
unnecessarily.

Responsibilities:

  Library        Responsibility
  -------------- ------------------------------------------------------
  NumPy          Arrays and coordinate operations
  SciPy          Euclidean distance transform and Gaussian filtering
  SimpleITK      Medical image geometry and resampling
  scikit-image   Lewiner Marching Cubes
  Trimesh        Mesh cleanup, smoothing, validation, GLB export
  Three.js       Interactive rendering
  PySide6        GUI, worker orchestration, progress and cancellation

Important: SimpleITK image indices and spacing are conventionally
expressed as X,Y,Z, while `GetArrayFromImage()` returns NumPy arrays in
Z,Y,X order. Keep this distinction explicit throughout the
implementation.

------------------------------------------------------------------------

# 4. Data contracts and coordinate conventions

This is a critical part of the implementation. Incorrect axis conversion
can create a visually smooth model in the wrong orientation or at the
wrong physical location.

## 4.1 Geometry context

Create a typed data object containing at least:

``` python
from dataclasses import dataclass
from typing import Tuple
import numpy as np


@dataclass
class GeometryContext:
    spacing_xyz: Tuple[float, float, float]
    origin_xyz: Tuple[float, float, float]
    direction_3x3: np.ndarray
    size_xyz: Tuple[int, int, int]
    coordinate_system: str  # "LPS" or "RAS"
    units: str = "mm"

    @property
    def spacing_zyx(self):
        sx, sy, sz = self.spacing_xyz
        return (sz, sy, sx)
```

The direction matrix must be a 3x3 matrix obtained from the source
image. Do not replace it with an identity matrix unless the source truly
has identity direction.

## 4.2 Coordinate transformation

scikit-image returns vertex coordinates in the same axis order as the
input array. If the input is a NumPy array shaped `(Z, Y, X)`, vertices
are returned as `(z, y, x)`.

When Marching Cubes is called with `spacing=(sz, sy, sx)`, its vertices
are already scaled to millimetres relative to the array's starting
index. Reorder them to XYZ, account for any padding offset, then apply
the image direction and origin.

For a vertex in continuous index coordinates:

``` text
index_xyz = [x, y, z]
physical_xyz = origin_xyz + direction_matrix @
               (index_xyz * spacing_xyz)
```

If the vertex coordinates are already scaled to mm by Marching Cubes:

``` text
physical_xyz = origin_xyz + direction_matrix @
               scaled_index_xyz
```

Do not multiply by spacing a second time.

Coordinate-system conversion: - DICOM and SimpleITK commonly use LPS
physical coordinates. - Three.js scenes commonly use a right-handed
world convention selected by the application. - If converting LPS to
RAS, apply `diag(-1, -1, 1)` to physical coordinates. - If converting to
a Three.js-specific scene basis, define one documented transform and use
it for every volume, mesh, annotation, camera, and measurement.

Never use a guessed `vertices[:, ::-1]` as the complete orientation
correction. Axis permutation, direction cosines, origin, and handedness
must all be handled.

------------------------------------------------------------------------

# 5. Stage A --- Validate and isolate the segmentation

Input: - 3D label map or binary mask. - Geometry context from the source
image. - Selected label ID and anatomical name.

Requirements: 1. Confirm a 3D array. 2. Confirm mask dimensions match
the geometry context. 3. Confirm finite values and valid spacing. 4.
Convert the selected label into a Boolean mask. 5. Reject empty masks.
6. Detect a mask filling the complete volume. 7. Detect masks touching
volume boundaries; pad before distance transforms and extraction. 8.
Record voxel count and physical voxel volume. 9. Preserve the original
mask unchanged. 10. Do not remove small connected components by default.
Make component filtering optional and anatomy-specific.

Example:

``` python
import numpy as np


def select_binary_mask(label_volume, label_id):
    volume = np.asarray(label_volume)

    if volume.ndim != 3:
        raise ValueError("Expected a 3D label volume")

    if not np.isfinite(volume).all():
        raise ValueError("Label volume contains non-finite values")

    mask = volume == label_id

    if not mask.any():
        raise ValueError(f"Label {label_id} is absent")

    if mask.all():
        raise ValueError("Mask fills the entire volume")

    return mask.astype(bool, copy=False)
```

Do not apply generic morphological closing/opening to all organs. Such
operations can merge adjacent structures, close real openings, or remove
thin anatomy. If cleanup is enabled, it must be an explicit
per-structure operation and must be tested against the original label
map.

------------------------------------------------------------------------

# 6. Stage B --- Isotropic resampling

The staircase problem is often pronounced when slice spacing is much
larger than in-plane pixel spacing.

Example native spacing:

``` text
X = 0.70 mm
Y = 0.70 mm
Z = 2.50 mm
```

A near-isotropic target grid could be:

``` text
X = 0.70 mm
Y = 0.70 mm
Z = 0.70 mm
```

Do not blindly force every scan to 0.3 mm. Upsampling increases memory
and computation but cannot restore missing through-plane detail.

## 6.1 Target-spacing policy

Start with the smallest native spacing as the target only when resource
limits permit. Consider a configurable maximum upsampling factor and
memory estimate.

Suggested initial policy:

  Native spacing (mm)   Candidate target spacing
  --------------------- --------------------------
  0.5, 0.5, 0.8         0.5--0.6
  0.7, 0.7, 2.0         0.7
  0.8, 0.8, 3.0         0.8--1.0
  1.0, 1.0, 1.0         1.0

These are starting points, not clinical standards. The UI should show
the original and target spacing.

## 6.2 SimpleITK resampling

Use nearest-neighbour interpolation for label maps. It is the
interpolation method that does not introduce new label IDs. For a binary
mask, use nearest-neighbour at this stage, then build the continuous SDF
from the resampled mask.

``` python
import SimpleITK as sitk
import numpy as np


def resample_label_image(
    image: sitk.Image,
    target_spacing_xyz=(0.7, 0.7, 0.7),
):
    old_spacing = image.GetSpacing()
    old_size = image.GetSize()

    target_spacing = tuple(float(v) for v in target_spacing_xyz)

    if any(v <= 0 for v in target_spacing):
        raise ValueError("Target spacing must be positive")

    # Preserve approximate physical extent.
    new_size = [
        max(1, int(round(
            old_size[i] * old_spacing[i] / target_spacing[i]
        )))
        for i in range(3)
    ]

    resampler = sitk.ResampleImageFilter()
    resampler.SetSize(new_size)
    resampler.SetOutputSpacing(target_spacing)
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetTransform(sitk.Transform(3, sitk.sitkIdentity))
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    resampler.SetDefaultPixelValue(0)
    resampler.SetOutputPixelType(image.GetPixelID())

    return resampler.Execute(image)
```

Check the output physical extent and alignment against the original
image. A one-voxel extent difference from rounding can occur; do not let
this cause a registration shift.

When the source is a NumPy array rather than a SimpleITK image,
construct a SimpleITK image and set its origin, spacing, and direction
before resampling. Never invent missing geometry silently.

------------------------------------------------------------------------

# 7. Stage C --- Signed distance field (main anti-staircase operation)

## 7.1 Concept

A binary mask has only inside/outside values. A signed distance field
represents the physical distance from the boundary:

``` text
inside:  positive distance
boundary: approximately zero
outside: negative distance
```

Mathematically:

``` text
D(x) = + distance(x, boundary), inside
D(x) = - distance(x, boundary), outside
```

Smooth the scalar distance field in physical units, then extract the
zero isosurface.

This can produce a more continuous surface than extracting directly from
the raw binary mask. It does not add true image resolution or guarantee
preservation of every small feature.

## 7.2 Implementation

Create `refinement/signed_distance_field.py`.

``` python
import numpy as np
from scipy import ndimage


def create_signed_distance_field(
    mask: np.ndarray,
    spacing_zyx=(1.0, 1.0, 1.0),
    sigma_mm=0.5,
    padding_voxels=3,
):
    # Build a physically calibrated SDF from a 3D Boolean mask.
    # Array axis order: Z, Y, X. Spacing is in mm.
    # Positive = inside; negative = outside.

    mask = np.asarray(mask, dtype=bool)

    if mask.ndim != 3:
        raise ValueError("Expected a 3D mask")
    if not mask.any():
        raise ValueError("Mask is empty")
    if mask.all():
        raise ValueError("Mask fills the entire volume")

    spacing = np.asarray(spacing_zyx, dtype=np.float64)

    if spacing.shape != (3,) or np.any(spacing <= 0):
        raise ValueError("spacing_zyx must contain 3 positive values")

    if sigma_mm < 0:
        raise ValueError("sigma_mm cannot be negative")

    if padding_voxels < 1:
        raise ValueError("At least one padding voxel is required")

    padded = np.pad(
        mask,
        pad_width=padding_voxels,
        mode="constant",
        constant_values=False,
    )

    inside_distance = ndimage.distance_transform_edt(
        padded,
        sampling=spacing,
    )
    outside_distance = ndimage.distance_transform_edt(
        ~padded,
        sampling=spacing,
    )

    sdf = inside_distance - outside_distance

    if sigma_mm > 0:
        sigma_voxels = sigma_mm / spacing
        sdf = ndimage.gaussian_filter(
            sdf.astype(np.float32),
            sigma=sigma_voxels,
            mode="nearest",
        )

    return sdf.astype(np.float32), padding_voxels
```

## 7.3 Sigma settings

Use conservative, configurable starting values:

  Profile           SDF Gaussian sigma
  --------------- --------------------
  Preview                  0.0--0.3 mm
  High quality             0.4--0.6 mm
  Ultra quality            0.6--0.8 mm

These are tuning values, not fixed universal settings. The earlier 0.9
mm suggestion should not be used as a blanket default because it can
round off small anatomical structures.

For vessels, thin cortical structures, small bones, and lesions, use a
smaller sigma or no SDF smoothing. Offer a per-structure override.

Do not run binary-mask smoothing and SDF smoothing at strong settings
simultaneously. That can over-smooth the anatomy.

------------------------------------------------------------------------

# 8. Stage D --- Marching Cubes extraction

Continue using scikit-image. Use the Lewiner implementation,
`step_size=1`, and `allow_degenerate=False`.

Create `extraction/marching_cubes_extractor.py`.

``` python
import numpy as np
from skimage.measure import marching_cubes


def extract_surface(
    sdf,
    spacing_zyx=(1.0, 1.0, 1.0),
):
    if sdf.ndim != 3:
        raise ValueError("SDF must be 3D")

    if not np.isfinite(sdf).all():
        raise ValueError("SDF contains non-finite values")

    if float(sdf.min()) > 0 or float(sdf.max()) < 0:
        raise ValueError("SDF does not cross the zero level")

    vertices_zyx_mm, faces, normals, values = marching_cubes(
        volume=sdf,
        level=0.0,
        spacing=spacing_zyx,
        method="lewiner",
        step_size=1,
        allow_degenerate=False,
    )

    return {
        "vertices_zyx_mm": vertices_zyx_mm.astype(np.float64),
        "faces": faces.astype(np.int64),
        "normals": normals.astype(np.float32),
        "values": values,
    }
```

Why these settings: - Lewiner resolves ambiguities and is the
recommended scikit-image method. - `step_size=1` avoids deliberately
skipping sampling steps. - `allow_degenerate=False` removes degenerate
triangles during extraction. - Physical spacing must correspond to the
array's Z,Y,X axes.

Do not increase `step_size` to make the pipeline faster if the goal is
to reduce stair-stepping.

------------------------------------------------------------------------

# 9. Stage E --- Convert mesh vertices into physical coordinates

This stage must be implemented and tested before GLB export.

Marching Cubes vertices are returned in Z,Y,X axis order. Because the
SDF was padded, remove the padding offset in physical units before
applying the image origin and direction.

``` python
import numpy as np


def vertices_zyx_mm_to_physical_xyz(
    vertices_zyx_mm,
    spacing_zyx,
    padding_voxels,
    origin_xyz,
    direction_3x3,
):
    # Convert padded Marching Cubes vertices into physical XYZ.
    # vertices_zyx_mm are already scaled by spacing_zyx.
    # Do NOT multiply by spacing again after this point.

    vertices = np.asarray(vertices_zyx_mm, dtype=np.float64)

    # Reorder Z,Y,X -> X,Y,Z.
    vertices_xyz_mm = vertices[:, ::-1].copy()

    # Remove the physical offset caused by padding.
    pad_mm_zyx = (
        np.asarray(spacing_zyx, dtype=np.float64)
        * float(padding_voxels)
    )
    pad_mm_xyz = pad_mm_zyx[::-1]

    vertices_xyz_mm -= pad_mm_xyz

    direction = np.asarray(direction_3x3, dtype=np.float64).reshape(3, 3)
    origin = np.asarray(origin_xyz, dtype=np.float64)

    # Row-vector equivalent of origin + direction @ point.
    physical_xyz = vertices_xyz_mm @ direction.T + origin

    return physical_xyz
```

Validate this transform with synthetic volumes whose origin, spacing,
and direction are known. Test identity direction and non-identity
direction matrices. Also test LPS/RAS conversion explicitly.

Important: if the SDF is computed after resampling, use the resampled
image's geometry context, not the original image's spacing. The
resampled grid may have a changed size and spacing.

------------------------------------------------------------------------

# 10. Stage F --- Mesh smoothing

After SDF smoothing and surface extraction, use a conservative Taubin
pass to reduce residual mesh noise.

Taubin smoothing alternates smoothing and a compensating pass to reduce
the shrinkage associated with ordinary Laplacian smoothing. It still
changes geometry and must be validated.

Create `refinement/mesh_smoothing.py`.

``` python
import numpy as np
import trimesh


def smooth_mesh_taubin(
    vertices_xyz,
    faces,
    iterations=10,
    lamb=0.5,
    nu=0.53,
):
    mesh = trimesh.Trimesh(
        vertices=np.asarray(vertices_xyz, dtype=np.float64),
        faces=np.asarray(faces, dtype=np.int64),
        process=True,
    )

    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError("Cannot smooth an empty mesh")

    if iterations > 0:
        trimesh.smoothing.filter_taubin(
            mesh,
            lamb=lamb,
            nu=nu,
            iterations=iterations,
        )

    trimesh.repair.fix_normals(mesh)

    return mesh
```

Starting values:

  Profile           Iterations
  --------------- ------------
  Preview                 0--5
  High quality           5--12
  Ultra quality         10--20

Use `lambda=0.5` and `nu=0.53` only as starting values. Validate the
installed Trimesh API and pin the version. Never run many smoothing
iterations simply to make the surface look polished.

For delicate anatomy, provide a mesh-smoothing toggle and default to
lower values. The original segmentation must remain available for
comparison.

## 10.1 Optional alternative: windowed-sinc smoothing

If Taubin smoothing is insufficient, evaluate VTK's windowed-sinc
polydata smoothing as an alternative. Do not stack several strong
smoothing algorithms by default.

Useful VTK reference:
https://vtk.org/doc/nightly/html/classvtkWindowedSincPolyDataFilter.html

------------------------------------------------------------------------

# 11. Stage G --- Mesh validation and quality metrics

Create `optimization/mesh_validation.py`.

Minimum checks:

-   Non-empty vertices and faces.
-   Finite vertex coordinates.
-   Face indices within valid bounds.
-   No zero-area triangles.
-   Consistent face winding where possible.
-   Normals are valid and normalized.
-   Number of connected components is reported.
-   Watertightness is reported, not blindly enforced.
-   Physical bounding box is plausible.
-   Surface area and volume are computed where valid.
-   Mesh remains aligned with the original segmentation.

Example:

``` python
import numpy as np
import trimesh


def validate_mesh(mesh: trimesh.Trimesh):
    if len(mesh.vertices) == 0:
        raise ValueError("Mesh has no vertices")

    if len(mesh.faces) == 0:
        raise ValueError("Mesh has no faces")

    if not np.isfinite(mesh.vertices).all():
        raise ValueError("Mesh contains invalid coordinates")

    if mesh.faces.min() < 0:
        raise ValueError("Negative face index")

    if mesh.faces.max() >= len(mesh.vertices):
        raise ValueError("Face index exceeds vertex count")

    report = {
        "vertex_count": int(len(mesh.vertices)),
        "face_count": int(len(mesh.faces)),
        "is_watertight": bool(mesh.is_watertight),
        "is_winding_consistent": bool(mesh.is_winding_consistent),
        "bounds_mm": mesh.bounds.tolist(),
        "surface_area_mm2": float(mesh.area),
        "volume_mm3": (
            float(abs(mesh.volume))
            if mesh.is_watertight
            else None
        ),
    }

    return report
```

Do not treat a non-watertight mesh as automatically invalid. Open
surfaces can occur in real segmentation workflows. Record the condition
and decide based on the intended use.

## 11.1 Anatomical preservation checks

Compare the refined surface with the original segmentation in physical
space. Suggested metrics:

-   Original versus refined volume difference.
-   Bounding-box dimension difference.
-   Surface-to-mask distance.
-   Hausdorff distance or 95th percentile Hausdorff distance.
-   Dice overlap after rasterizing the mesh onto the same grid.
-   Connected-component count.
-   Minimum feature size where applicable.

Set acceptance thresholds per anatomy and source resolution. Do not
invent one universal tolerance for every organ.

------------------------------------------------------------------------

# 12. Stage H --- Optional mesh optimization

Mesh optimization is not the anti-staircase fix. Apply it only after
geometry quality is acceptable.

## Decimation

-   Use a configurable target triangle count or reduction ratio.
-   Preserve boundaries and sharp features where supported.
-   Re-run quality checks after decimation.
-   Keep the high-quality source mesh; export optimized copies
    separately.
-   Never decimate small vessels or thin anatomy aggressively.

## Subdivision

-   Do not apply subdivision as the primary smoothing method.
-   Subdivision increases polygon count but does not recover missing
    source detail.
-   Use only if the mesh needs additional tessellation for a downstream
    operation.
-   Avoid a global subdivision that makes GLB files unnecessarily large.

------------------------------------------------------------------------

# 13. Stage I --- GLB export and provenance

Use Trimesh for GLB export. Preserve one named mesh per anatomical
structure where possible. If exporting a scene, retain node names and
transforms.

``` python
import trimesh


def export_mesh_glb(mesh, output_path, name="Anatomy"):
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError("Cannot export an empty mesh")

    trimesh.repair.fix_normals(mesh)
    mesh.metadata["name"] = name

    mesh.export(
        output_path,
        file_type="glb",
    )

    return output_path
```

For multiple organs, use a `trimesh.Scene` with named geometry nodes and
explicit transforms. Avoid merging all structures into one mesh if the
user needs independent visibility, color, selection, or measurements.

Create a JSON manifest beside the GLB:

``` json
{
  "schema_version": "1.0",
  "model_name": "liver",
  "source": {
    "segmentation_engine": "TotalSegmentator",
    "source_series_uid": "stored-in-application-provenance",
    "label_id": 5
  },
  "geometry": {
    "coordinate_system": "LPS",
    "units": "mm",
    "spacing_xyz": [0.7, 0.7, 0.7],
    "origin_xyz": [0.0, 0.0, 0.0]
  },
  "reconstruction": {
    "method": "signed_distance_field + Lewiner Marching Cubes",
    "sdf_sigma_mm": 0.5,
    "marching_cubes_step_size": 1,
    "taubin_iterations": 8
  },
  "validation": {
    "passed": false,
    "report_path": "liver_qa.json"
  }
}
```

The example values are placeholders. Populate them from actual runtime
metadata; do not write fake UIDs or geometry values.

If the GLB coordinate system differs from the manifest coordinate
system, record the applied transform explicitly.

------------------------------------------------------------------------

# 14. Stage J --- Three.js rendering

Do not expect renderer settings to repair geometry. The renderer should
display the improved mesh without introducing faceted shading or
aliasing.

## 14.1 Renderer

``` javascript
import * as THREE from "three";

const renderer = new THREE.WebGLRenderer({
  antialias: true,
  alpha: true,
  powerPreference: "high-performance"
});

renderer.setPixelRatio(
  Math.min(window.devicePixelRatio || 1, 2)
);

renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.0;

renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
```

Use a sensible pixel ratio cap for performance. If rendering inside a Qt
WebEngine widget, test actual device-pixel-ratio behavior and resize
handling.

## 14.2 PBR anatomical materials

``` javascript
const boneMaterial = new THREE.MeshStandardMaterial({
  color: 0xe8dcc9,
  roughness: 0.55,
  metalness: 0.0,
  flatShading: false
});

const softTissueMaterial = new THREE.MeshStandardMaterial({
  color: 0xc98278,
  roughness: 0.62,
  metalness: 0.0,
  flatShading: false
});
```

Use per-structure materials and allow the user to adjust opacity and
color. Avoid an excessively glossy plastic appearance.

## 14.3 Soft lighting

``` javascript
const hemisphere = new THREE.HemisphereLight(
  0xffffff,
  0x505060,
  1.5
);

const keyLight = new THREE.DirectionalLight(
  0xffffff,
  2.0
);
keyLight.position.set(5, 8, 10);

const fillLight = new THREE.DirectionalLight(
  0xffffff,
  0.7
);
fillLight.position.set(-6, 2, -5);

const rimLight = new THREE.DirectionalLight(
  0xffffff,
  0.8
);
rimLight.position.set(0, 4, -8);

scene.add(hemisphere, keyLight, fillLight, rimLight);
```

Use a neutral background, controlled ambient occlusion if available, and
shadows only where they improve depth perception. Ensure the camera,
clipping planes, and model scale are appropriate.

## 14.4 GLB loading and normals

``` javascript
import { GLTFLoader } from
  "three/addons/loaders/GLTFLoader.js";

const loader = new GLTFLoader();

loader.load(
  modelUrl,
  (gltf) => {
    const model = gltf.scene;

    model.traverse((object) => {
      if (!object.isMesh) return;

      object.geometry.computeBoundingBox();
      object.geometry.computeBoundingSphere();

      // Do not overwrite valid exported normals unnecessarily.
      if (!object.geometry.attributes.normal) {
        object.geometry.computeVertexNormals();
      }

      object.material.flatShading = false;
      object.material.needsUpdate = true;

      object.castShadow = true;
      object.receiveShadow = true;
    });

    scene.add(model);
  },
  undefined,
  (error) => {
    console.error("GLB loading failed:", error);
  }
);
```

Do not recompute normals automatically if the GLB contains intentionally
authored split normals or hard edges. Inspect the imported material and
geometry before modifying them.

------------------------------------------------------------------------

# 15. Reconstruction profiles

Profiles must be configurable, anatomy-aware, and visible to the user.

Suggested initial configuration:

``` python
RECONSTRUCTION_PROFILES = {
    "preview": {
        "target_spacing_policy": "adaptive",
        "sdf_sigma_mm": 0.2,
        "taubin_iterations": 0,
        "marching_cubes_step_size": 1,
        "decimation_ratio": None,
    },
    "high_quality": {
        "target_spacing_policy": "adaptive",
        "sdf_sigma_mm": 0.5,
        "taubin_iterations": 8,
        "marching_cubes_step_size": 1,
        "decimation_ratio": None,
    },
    "ultra_quality": {
        "target_spacing_policy": "adaptive",
        "sdf_sigma_mm": 0.7,
        "taubin_iterations": 12,
        "marching_cubes_step_size": 1,
        "decimation_ratio": None,
    },
}
```

These are initial engineering defaults, not validated clinical settings.

Add anatomy-specific overrides, for example:

-   Thin vessels: lower or zero SDF sigma; no aggressive mesh smoothing.
-   Small bones and delicate processes: conservative smoothing.
-   Large solid organs: moderate smoothing may be acceptable after QA.
-   Lesions: preserve source boundary; avoid smoothing that changes
    lesion volume or contour.
-   Cortical bone: compare against the original segmentation and CT
    surface; do not round away thin structures.

The UI should show: - Profile name. - Target spacing. - SDF sigma in
mm. - Taubin iterations. - Triangle count. - Reconstruction duration. -
QA status. - Warning if the settings exceed anatomy-specific limits.

------------------------------------------------------------------------

# 16. Qt integration and background processing

Do not execute resampling, SDF, Marching Cubes, smoothing, or GLB export
on the GUI thread.

Implement a worker using `QThread` or the application's existing task
framework.

Required signals: - `progress_changed(int, str)` -
`stage_changed(str)` - `finished(object)` - `failed(str)` -
`cancelled()`

Stages: 1. Validate input. 2. Resample. 3. Generate SDF. 4. Extract
surface. 5. Transform coordinates. 6. Smooth and validate. 7. Export. 8.
Load into viewer.

Requirements: - Cancellation checks between stages. - No partial GLB
presented as a completed model. - Temporary files written to a temporary
directory. - Atomic final file replacement after successful
validation. - Memory estimate before resampling. - Clear error
messages. - Cache results using a hash of source segmentation, geometry,
profile, and pipeline version. - Avoid rerunning TotalSegmentator if a
valid segmentation already exists.

------------------------------------------------------------------------

# 17. Testing strategy

Build synthetic test volumes before testing real patient studies.

## 17.1 Synthetic sphere

Create a binary sphere with known radius and isotropic spacing.
Reconstruct it and compare the mesh with the analytical sphere.

Check: - Radius error. - Surface area error. - Volume error. - Hausdorff
distance. - Triangle count. - Smooth appearance under rotating lighting.

## 17.2 Anisotropic sphere

Create a sphere in physical space on a grid with spacing such as
`(0.7, 0.7, 2.5)` mm. This tests whether the implementation respects
spacing instead of treating voxels as cubes.

## 17.3 Coordinate transform test

Use: - Non-zero origin. - Non-identity direction matrix. - Anisotropic
spacing. - Known landmark points.

Verify that mesh vertices map to expected physical coordinates.

## 17.4 Thin-structure test

Create a narrow tube and thin plate. Confirm that SDF and mesh smoothing
do not erase them.

## 17.5 GLB round-trip test

Export GLB, reload it with Trimesh, and verify: - Geometry exists. -
Bounds are preserved. - Mesh count and names are preserved where
expected. - Materials and colors are present. - Coordinates remain
correct.

## 17.6 Real segmentation QA

Use representative TotalSegmentator outputs: - Skull or vertebra. -
Liver. - Kidney. - Aorta or another vessel. - A small structure. - A
lesion, if the application supports lesion segmentation.

Compare the original segmentation, raw mesh, and refined mesh in the
same view and scale.

------------------------------------------------------------------------

# 18. Acceptance criteria

Do not mark the subsystem complete until all of the following pass:

-   [ ] Staircase artifacts are visibly reduced on anisotropic test
    volumes.
-   [ ] No unexplained axis flips or translations.
-   [ ] Correct physical units and coordinate system.
-   [ ] Original segmentation is preserved and accessible.
-   [ ] Thin structures survive within defined test tolerances.
-   [ ] Lesion boundaries are not silently altered.
-   [ ] No non-finite vertices.
-   [ ] Degenerate triangles are handled.
-   [ ] Normals render consistently.
-   [ ] GLB opens in an independent viewer.
-   [ ] Multiple structures remain separately selectable.
-   [ ] GUI remains responsive during reconstruction.
-   [ ] Cancellation and error handling work.
-   [ ] QA report and reconstruction manifest are produced.
-   [ ] High-quality and preview profiles produce predictable
    differences.

A visually smooth mesh is not sufficient evidence of anatomical
accuracy. All quality claims must be supported by comparisons with the
original volume and segmentation.

------------------------------------------------------------------------

# 19. Reference software and real 3D examples

Use these references to guide implementation and visual quality. They
are references for software behavior and anatomy presentation, not
evidence that a smoothed reconstruction is diagnostically accurate.

## Medical imaging applications

1.  **3D Slicer --- official project and documentation**\
    https://www.slicer.org/\
    https://slicer.readthedocs.io/\
    Study its segmentations module, 3D surface display, model hierarchy,
    opacity controls, and export workflow.

2.  **TotalSegmentator --- official repository**\
    https://github.com/wasserth/TotalSegmentator\
    Use this to understand source masks, label outputs, and segmentation
    provenance.

3.  **3D Slicer --- glTF export documentation**\
    https://slicer.readthedocs.io/en/latest/developer_guide/script_repository.html\
    Search the documentation for glTF export and model/segmentation
    export examples.

## Real interactive 3D model viewers

4.  **Don McCurdy glTF Viewer**\
    https://gltf-viewer.donmccurdy.com/\
    Drag and drop generated GLB files here to inspect exported
    materials, normals, orientation, and model quality independently of
    the application.

5.  **3DViewer.net**\
    https://3dviewer.net/\
    Independent viewer for checking GLB geometry and scene export.

6.  **Khronos glTF Sample Viewer**\
    https://github.khronos.org/glTF-Sample-Viewer-Release/\
    Reference for physically based materials, lighting, and glTF
    rendering behavior.

7.  **NIH 3D**\
    https://3d.nih.gov/\
    Explore real anatomical 3D models for surface appearance,
    proportions, and presentation. Model quality varies by source.

## Technical references

8.  **scikit-image Marching Cubes documentation**\
    https://scikit-image.org/docs/stable/api/skimage.measure.html#skimage.measure.marching_cubes

9.  **SciPy Euclidean distance transform**\
    https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.distance_transform_edt.html

10. **SciPy Gaussian filter**\
    https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.gaussian_filter.html

11. **SimpleITK resampling concepts**\
    https://simpleitk.readthedocs.io/

12. **Trimesh documentation**\
    https://trimesh.org/

13. **Three.js GLTFLoader**\
    https://threejs.org/docs/#examples/en/loaders/GLTFLoader

14. **Three.js materials**\
    https://threejs.org/docs/#api/en/materials/MeshStandardMaterial

15. **Three.js renderer**\
    https://threejs.org/docs/#api/en/renderers/WebGLRenderer

16. **VTK windowed-sinc smoothing**\
    https://vtk.org/doc/nightly/html/classvtkWindowedSincPolyDataFilter.html

17. **Lewiner et al., Marching Cubes**\
    https://doi.org/10.1080/10867651.2003.10487582

------------------------------------------------------------------------

# 20. Implementation instructions for the coding agent

Implement this in the existing repository, not as a disconnected
demonstration.

Before modifying files:

1.  Inspect the existing DICOM loading, segmentation, Marching Cubes,
    GLB export, and Three.js loading code.
2.  Identify the current array axis order and coordinate convention at
    every stage.
3.  Identify the exact source of the current staircase artifacts.
4.  Preserve existing working features and public interfaces wherever
    possible.
5.  Report the current pipeline and proposed integration points before
    making destructive changes.

Then implement incrementally:

**Milestone 1 --- Geometry correctness** - Geometry context. -
Coordinate transforms. - Isotropic resampling. - Tests for anisotropic
spacing and non-identity direction.

**Milestone 2 --- Surface reconstruction** - SDF creation. -
Physical-unit Gaussian smoothing. - Lewiner Marching Cubes. - Correct
padded-volume coordinate handling.

**Milestone 3 --- Mesh refinement** - Conservative Taubin smoothing. -
Normals. - Mesh validation. - Anatomy-specific settings.

**Milestone 4 --- Export and rendering** - GLB export and manifest. -
Independent GLB round-trip tests. - Three.js loading and material
tuning.

**Milestone 5 --- Application integration** - Qt background worker. -
Progress and cancellation. - Profile selector. - Before/after
comparison. - QA report and cache.

At each milestone: - Run the tests. - Show changed files. - Explain
design decisions. - Report any remaining limitations. - Do not claim
completion if tests have not been run.

## Final instruction

The primary defect is voxel stair-stepping in meshes extracted from
anisotropic segmentation masks. Solve it in the physical-space
volume-to-surface reconstruction pipeline. Do not attempt to hide it
with lighting, material changes, arbitrary polygon subdivision, or a
renderer rewrite.

The finished subsystem must produce smooth-looking but anatomically
faithful, correctly oriented, independently validated GLB models for the
existing PySide6 and Three.js DICOM viewer.
