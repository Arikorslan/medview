"""MPR engine: holds volume + geometry and produces reconstructed planes.

Core principle: every plane/crosshair/measurement references the same
patient-coordinate system (VolumeGeometry).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .volume_geometry import VolumeGeometry
from .resampling import sample_plane, sample_slab


@dataclass
class PlaneState:
    """A reconstruction plane definition in patient space."""
    name: str
    origin_patient: np.ndarray          # patient coord of output (0,0) top-left
    axis_u: np.ndarray                  # unit direction, +output x (right)
    axis_v: np.ndarray                  # unit direction, +output y (down)
    spacing_u: float                    # mm/pixel
    spacing_v: float                    # mm/pixel
    width: int                          # pixels
    height: int                         # pixels

    @property
    def normal(self) -> np.ndarray:
        n = np.cross(self.axis_u, self.axis_v)
        ln = float(np.linalg.norm(n))
        return n / ln if ln > 1e-8 else np.array([0.0, 0.0, 1.0])

    def patient_at(self, col: float, row: float) -> np.ndarray:
        return self.origin_patient + self.axis_u * (col * self.spacing_u) + self.axis_v * (row * self.spacing_v)

    def project_patient_to_uv(self, point: np.ndarray) -> tuple[float, float]:
        rel = np.asarray(point, dtype=np.float64) - self.origin_patient
        basis = np.column_stack([
            self.axis_u * max(self.spacing_u, 1e-8),
            self.axis_v * max(self.spacing_v, 1e-8),
        ])
        try:
            uv, *_ = np.linalg.lstsq(basis, rel, rcond=None)
            return float(uv[0]), float(uv[1])
        except Exception:
            u = float(np.dot(rel, self.axis_u) / max(self.spacing_u, 1e-8))
            v = float(np.dot(rel, self.axis_v) / max(self.spacing_v, 1e-8))
            return u, v


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n <= 1e-8:
        return v.copy()
    return v / n


def _rotation_matrix(axis: np.ndarray, angle_deg: float) -> np.ndarray:
    axis = _normalize(np.asarray(axis, dtype=np.float64))
    a = np.deg2rad(float(angle_deg))
    c, s = np.cos(a), np.sin(a)
    x, y, z = axis
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) * c + (1 - c) * np.outer(axis, axis) + s * K


class MPREngine:
    def __init__(self, volume: np.ndarray, geometry: VolumeGeometry):
        self.volume = np.asarray(volume, dtype=np.float32)
        self.geometry = geometry
        self.interpolation: str = "linear"
        self.slab_mode: str = "mpr"  # mpr|mip|minip|aip
        self.slab_thickness_mm: float = 1.0
        self.z_flip: bool = False  # display convention

        # Crosshair in patient coordinates
        self.crosshair_patient: np.ndarray = geometry.center_patient().copy()

        # Oblique rotation angles (degrees) relative to volume-aligned basis
        self.oblique_axial_deg: float = 0.0   # in-plane rotation
        self.oblique_coronal_deg: float = 0.0 # tilt
        self.oblique_sagittal_deg: float = 0.0

        # Cached
        self._warnings: list[str] = list(geometry.warnings)

    @property
    def warnings(self) -> list[str]:
        return self._warnings

    def set_crosshair_voxel(self, z: float, y: float, x: float) -> None:
        z, y, x = self.geometry.clip_voxel(z, y, x)
        self.crosshair_patient = self.geometry.voxel_to_patient(z, y, x)

    def crosshair_voxel(self) -> tuple[float, float, float]:
        v = self.geometry.patient_to_voxel(self.crosshair_patient)
        return float(v[0]), float(v[1]), float(v[2])  # z,y,x

    def reset_crosshair(self) -> None:
        self.crosshair_patient = self.geometry.center_patient().copy()
        self.oblique_axial_deg = 0.0
        self.oblique_coronal_deg = 0.0
        self.oblique_sagittal_deg = 0.0

    # ------------------------------------------------------------------ plane builders
    def _base_axes(self):
        # volume-aligned axes in patient space
        u = _normalize(self.geometry.row_dir.copy())   # +col / +x
        v = _normalize(self.geometry.col_dir.copy())   # +row / +y
        n = _normalize(self.geometry.slice_dir.copy()) # +slice / +z
        return u, v, n

    def make_axial_plane(self) -> PlaneState:
        u, v, n = self._base_axes()
        rotated = abs(self.oblique_axial_deg) > 1e-6
        if rotated:
            R = _rotation_matrix(n, self.oblique_axial_deg)
            u = _normalize(R @ u)
            v = _normalize(R @ v)
        z, _, _ = self.crosshair_voxel()
        zi = int(round(np.clip(z, 0, self.geometry.slices - 1)))
        w = self.geometry.cols
        h = self.geometry.rows
        if rotated:
            # Center on volume center (stable) but keep selected slice depth.
            center = self.geometry.voxel_to_patient(zi, (self.geometry.rows - 1) / 2.0, (self.geometry.cols - 1) / 2.0)
            origin = center - u * ((w - 1) / 2.0 * self.geometry.spacing_col) - v * ((h - 1) / 2.0 * self.geometry.spacing_row)
        else:
            # Anchor to volume grid (no in-plane drift): origin is row=0,col=0 of selected slice.
            origin = self.geometry.voxel_to_patient(zi, 0, 0)
        return PlaneState(
            name="Axial",
            origin_patient=origin,
            axis_u=u,
            axis_v=v,
            spacing_u=self.geometry.spacing_col,
            spacing_v=self.geometry.spacing_row,
            width=w,
            height=h,
        )

    def make_coronal_plane(self) -> PlaneState:
        u, v_row, n = self._base_axes()
        # coronal: horizontal = row_dir (u), vertical = slice_dir (n) but flipped so superior up
        # existing code shows superior at top => vertical axis is -slice_dir
        v = -n if not self.z_flip else n
        rotated = abs(self.oblique_coronal_deg) > 1e-6
        if rotated:
            R = _rotation_matrix(u, self.oblique_coronal_deg)
            v = _normalize(R @ v)
        _, yi_f, _ = self.crosshair_voxel()
        yi = int(round(np.clip(yi_f, 0, self.geometry.rows - 1)))
        w = self.geometry.cols
        h = self.geometry.slices
        if rotated:
            # Stable center: keep selected Y slice but anchor in-plane to volume center.
            center = self.geometry.voxel_to_patient((self.geometry.slices - 1) / 2.0, yi, (self.geometry.cols - 1) / 2.0)
            origin = center - u * ((w - 1) / 2.0 * self.geometry.spacing_col) - v * ((h - 1) / 2.0 * self.geometry.spacing_slice)
        else:
            # Anchor to volume grid: top-left is max-z, y=yi, x=0 (superior at top)
            z_top = self.geometry.slices - 1
            origin = self.geometry.voxel_to_patient(z_top, yi, 0)
        return PlaneState(
            name="Coronal",
            origin_patient=origin,
            axis_u=u,
            axis_v=v,
            spacing_u=self.geometry.spacing_col,
            spacing_v=self.geometry.spacing_slice,
            width=w,
            height=h,
        )

    def make_sagittal_plane(self) -> PlaneState:
        u_row, v_col, n = self._base_axes()
        # sagittal: horizontal = col_dir (v_col), vertical = -slice_dir
        u = v_col
        v = -n if not self.z_flip else n
        rotated = abs(self.oblique_sagittal_deg) > 1e-6
        if rotated:
            R = _rotation_matrix(u, self.oblique_sagittal_deg)
            v = _normalize(R @ v)
        _, _, xi_f = self.crosshair_voxel()
        xi = int(round(np.clip(xi_f, 0, self.geometry.cols - 1)))
        w = self.geometry.rows
        h = self.geometry.slices
        if rotated:
            # Stable center: keep selected X slice but anchor in-plane to volume center.
            center = self.geometry.voxel_to_patient((self.geometry.slices - 1) / 2.0, (self.geometry.rows - 1) / 2.0, xi)
            origin = center - u * ((w - 1) / 2.0 * self.geometry.spacing_row) - v * ((h - 1) / 2.0 * self.geometry.spacing_slice)
        else:
            # Anchor to volume grid: top-left is max-z, y=0, x=xi
            z_top = self.geometry.slices - 1
            origin = self.geometry.voxel_to_patient(z_top, 0, xi)
        return PlaneState(
            name="Sagittal",
            origin_patient=origin,
            axis_u=u,
            axis_v=v,
            spacing_u=self.geometry.spacing_row,
            spacing_v=self.geometry.spacing_slice,
            width=w,
            height=h,
        )

    def make_oblique_plane(self) -> PlaneState:
        """Oblique plane: start from axial then apply coronal/sagittal rotations.

        Anchored to volume center (not crosshair) to avoid darting when crosshair moves.
        """
        u, v, n = self._base_axes()
        # apply rotations around u (sagittal tilt) and v (coronal tilt) and n (in-plane)
        if abs(self.oblique_sagittal_deg) > 1e-6:
            R = _rotation_matrix(v, self.oblique_sagittal_deg)
            u = _normalize(R @ u)
            n = _normalize(R @ n)
        if abs(self.oblique_coronal_deg) > 1e-6:
            R = _rotation_matrix(u, self.oblique_coronal_deg)
            v = _normalize(R @ v)
            n = _normalize(R @ n)
        if abs(self.oblique_axial_deg) > 1e-6:
            R = _rotation_matrix(n, self.oblique_axial_deg)
            u = _normalize(R @ u)
            v = _normalize(R @ v)
        center = self.geometry.center_patient()
        w = self.geometry.cols
        h = self.geometry.rows
        # use average spacing for oblique
        sp = (self.geometry.spacing_col + self.geometry.spacing_row) / 2.0
        origin = center - u * ((w - 1) / 2.0 * sp) - v * ((h - 1) / 2.0 * sp)
        return PlaneState(
            name="Oblique",
            origin_patient=origin,
            axis_u=u,
            axis_v=v,
            spacing_u=sp,
            spacing_v=sp,
            width=w,
            height=h,
        )

    # ------------------------------------------------------------------ extraction
    def extract_plane(self, plane: PlaneState) -> np.ndarray:
        # Fast path for standard axis-aligned planes (no rotation) - much faster and no drift.
        try:
            if self._can_use_fast_path(plane):
                return self._extract_fast(plane)
        except Exception:
            pass

        if self.slab_thickness_mm > max(plane.spacing_u, plane.spacing_v, 0.5) + 1e-3 and self.slab_mode != "mpr":
            return sample_slab(
                self.volume,
                self.geometry,
                plane.origin_patient,
                plane.axis_u,
                plane.axis_v,
                plane.normal,
                plane.width,
                plane.height,
                plane.spacing_u,
                plane.spacing_v,
                slab_thickness_mm=self.slab_thickness_mm,
                slab_mode=self.slab_mode,
                interpolation=self.interpolation,
            )
        return sample_plane(
            self.volume,
            self.geometry,
            plane.origin_patient,
            plane.axis_u,
            plane.axis_v,
            plane.width,
            plane.height,
            plane.spacing_u,
            plane.spacing_v,
            interpolation=self.interpolation,
        )

    def _can_use_fast_path(self, plane: PlaneState) -> bool:
        # Only for standard orthogonal planes with no oblique rotation and default axis alignment.
        if self.oblique_axial_deg != 0.0 or self.oblique_coronal_deg != 0.0 or self.oblique_sagittal_deg != 0.0:
            # axial can still be fast when only axial rotation is 0? no, be safe
            pass
        name = (plane.name or "").lower()
        if name == "axial" and abs(self.oblique_axial_deg) < 1e-6:
            return True
        if name == "coronal" and abs(self.oblique_coronal_deg) < 1e-6:
            return True
        if name == "sagittal" and abs(self.oblique_sagittal_deg) < 1e-6:
            return True
        return False

    def _extract_fast(self, plane: PlaneState) -> np.ndarray:
        z, y, x = self.crosshair_voxel()
        zi = int(round(np.clip(z, 0, self.geometry.slices - 1)))
        yi = int(round(np.clip(y, 0, self.geometry.rows - 1)))
        xi = int(round(np.clip(x, 0, self.geometry.cols - 1)))
        name = (plane.name or "").lower()
        mode = (self.slab_mode or "mpr").lower()
        thick = float(self.slab_thickness_mm)

        def project_stack(stack: np.ndarray) -> np.ndarray:
            if stack.shape[0] <= 1 or mode == "mpr" or thick <= 0.5:
                return stack[stack.shape[0] // 2].astype(np.float32)
            if mode == "mip":
                return np.max(stack, axis=0).astype(np.float32)
            if mode == "minip":
                return np.min(stack, axis=0).astype(np.float32)
            return np.mean(stack, axis=0).astype(np.float32)

        if name == "axial":
            half = 0
            if mode != "mpr" and thick > 0.5:
                plane_spacing = self.geometry.slice_plane_spacing
                half = max(0, int(round((thick / max(plane_spacing, 1e-6)) / 2.0)))
            z0 = max(0, zi - half); z1 = min(self.geometry.slices, zi + half + 1)
            return project_stack(self.volume[z0:z1, :, :])

        if name == "coronal":
            half = 0
            if mode != "mpr" and thick > 0.5:
                half = max(0, int(round((thick / max(self.geometry.spacing_row, 1e-6)) / 2.0)))
            y0 = max(0, yi - half); y1 = min(self.geometry.rows, yi + half + 1)
            # coronal: rows in output = z (flipped superior top), cols = x
            stack = self.volume[::-1, y0:y1, :]
            # stack shape (z, slab_y, x) -> project over slab_y -> (z,x)
            if stack.shape[1] <= 1 or mode == "mpr" or thick <= 0.5:
                return stack[:, stack.shape[1] // 2, :].astype(np.float32)
            if mode == "mip":
                return np.max(stack, axis=1).astype(np.float32)
            if mode == "minip":
                return np.min(stack, axis=1).astype(np.float32)
            return np.mean(stack, axis=1).astype(np.float32)

        if name == "sagittal":
            half = 0
            if mode != "mpr" and thick > 0.5:
                half = max(0, int(round((thick / max(self.geometry.spacing_col, 1e-6)) / 2.0)))
            x0 = max(0, xi - half); x1 = min(self.geometry.cols, xi + half + 1)
            stack = self.volume[::-1, :, x0:x1]
            # stack shape (z, y, slab_x) -> project over slab_x -> (z,y)
            if stack.shape[2] <= 1 or mode == "mpr" or thick <= 0.5:
                return stack[:, :, stack.shape[2] // 2].astype(np.float32)
            if mode == "mip":
                return np.max(stack, axis=2).astype(np.float32)
            if mode == "minip":
                return np.min(stack, axis=2).astype(np.float32)
            return np.mean(stack, axis=2).astype(np.float32)

        # fallback
        return sample_plane(self.volume, self.geometry, plane.origin_patient, plane.axis_u, plane.axis_v,
                            plane.width, plane.height, plane.spacing_u, plane.spacing_v, interpolation=self.interpolation)

    # ------------------------------------------------------------------ helpers
    def slice_index_for_plane(self, plane_name: str) -> tuple[int, int]:
        """Return (current_index, max_index) for a standard plane."""
        z, y, x = self.crosshair_voxel()
        z = int(round(np.clip(z, 0, self.geometry.slices - 1)))
        y = int(round(np.clip(y, 0, self.geometry.rows - 1)))
        x = int(round(np.clip(x, 0, self.geometry.cols - 1)))
        if plane_name.lower() == "axial":
            return z, self.geometry.slices
        if plane_name.lower() == "coronal":
            # coronal iterates rows (y) in our volume-aligned convention
            return y, self.geometry.rows
        if plane_name.lower() == "sagittal":
            return x, self.geometry.cols
        return 0, 0

    def set_slice_index(self, plane_name: str, index: int) -> None:
        z, y, x = self.crosshair_voxel()
        index = int(index)
        if plane_name.lower() == "axial":
            z = np.clip(index, 0, self.geometry.slices - 1)
        elif plane_name.lower() == "coronal":
            y = np.clip(index, 0, self.geometry.rows - 1)
        elif plane_name.lower() == "sagittal":
            x = np.clip(index, 0, self.geometry.cols - 1)
        self.set_crosshair_voxel(z, y, x)

    def patient_coord_label(self) -> str:
        p = self.crosshair_patient
        return f"L/R:{p[0]:.1f}  A/P:{p[1]:.1f}  S/I:{p[2]:.1f} mm"

    def voxel_label(self) -> str:
        z, y, x = self.crosshair_voxel()
        return f"voxel z={z:.1f} y={y:.1f} x={x:.1f}"
