"""In-memory FoundationPose localization for the Namiko red/blue blocks."""

from __future__ import annotations

import os
import sys
import tempfile
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np


class FoundationPoseBlockLocalizer:
    """Register both colored block meshes from one calibrated RGB-D frame."""

    def __init__(
        self,
        foundationpose_root: str | Path,
        mesh_dir: str | Path,
        weights_dir: str | Path | None = None,
        *,
        workspace_roi: tuple[float, float, float, float] = (0.70, 0.20, 0.90, 0.90),
        min_mask_pixels: int = 1500,
        min_depth_m: float = 0.20,
        max_depth_m: float = 1.10,
        refine_iterations: int = 5,
    ) -> None:
        self.root = Path(foundationpose_root).expanduser().resolve()
        self.mesh_dir = Path(mesh_dir).expanduser().resolve()
        if not (self.root / "estimater.py").is_file():
            raise FileNotFoundError(f"FoundationPose checkout not found at {self.root}")
        if len(workspace_roi) != 4:
            raise ValueError("workspace_roi must be normalized x0,y0,x1,y1")
        x0, y0, x1, y1 = (float(value) for value in workspace_roi)
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError("workspace_roi must be valid normalized bounds")
        self.workspace_roi = (x0, y0, x1, y1)
        self.min_mask_pixels = int(min_mask_pixels)
        self.min_depth_m = float(min_depth_m)
        self.max_depth_m = float(max_depth_m)
        self.refine_iterations = int(refine_iterations)
        self._lock = threading.Lock()

        default_weights = self.root / "weights_local"
        if weights_dir is not None:
            selected_weights = Path(weights_dir).expanduser().resolve()
        else:
            selected_weights = default_weights
        if not selected_weights.is_dir():
            raise FileNotFoundError(f"FoundationPose weights directory not found: {selected_weights}")
        os.environ["FOUNDATIONPOSE_WEIGHTS_DIR"] = str(selected_weights)
        sys.path.insert(0, str(self.root))

        import nvdiffrast.torch as dr
        import trimesh
        from estimater import FoundationPose, PoseRefinePredictor, ScorePredictor

        expected_runs = (
            ("2023-10-28-18-33-37", "refiner"),
            ("2024-01-11-20-02-45", "scorer"),
        )
        for run_name, label in expected_runs:
            for filename in ("config.yml", "model_best.pth"):
                path = selected_weights / run_name / filename
                if not path.is_file():
                    raise FileNotFoundError(f"Missing FoundationPose {label} file: {path}")

        self.scorer = ScorePredictor()
        self.refiner = PoseRefinePredictor()
        self.glctx = dr.RasterizeCudaContext()
        self.estimators: dict[str, Any] = {}
        self.half_extents: dict[str, np.ndarray] = {}
        for name in ("red_block", "blue_block"):
            mesh_path = self.mesh_dir / f"{name}.obj"
            if not mesh_path.is_file():
                raise FileNotFoundError(f"Block mesh not found: {mesh_path}")
            mesh = trimesh.load(str(mesh_path), force="mesh")
            if not np.allclose(np.sort(mesh.extents), np.sort([0.08, 0.04, 0.04]), atol=0.002):
                raise ValueError(f"Unexpected {name} mesh dimensions: {mesh.extents} m")
            self.estimators[name] = FoundationPose(
                model_pts=np.asarray(mesh.vertices, dtype=np.float64),
                model_normals=np.asarray(mesh.vertex_normals, dtype=np.float64),
                mesh=mesh,
                scorer=self.scorer,
                refiner=self.refiner,
                debug=0,
                glctx=self.glctx,
                debug_dir=str(Path(tempfile.gettempdir()) / "foundationpose_gap_debug" / name),
            )
            self.half_extents[name] = np.asarray(mesh.extents, dtype=np.float64) / 2.0

    @staticmethod
    def _color_mask(rgb: np.ndarray, name: str) -> np.ndarray:
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        if name == "red_block":
            raw = cv2.inRange(hsv, (0, 100, 80), (8, 255, 255))
        elif name == "blue_block":
            raw = cv2.inRange(hsv, (95, 70, 50), (135, 255, 255))
        else:
            raise ValueError(f"Unsupported block: {name}")
        kernel = np.ones((7, 7), dtype=np.uint8)
        mask = cv2.morphologyEx(raw, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        return mask > 0

    def _initial_mask(self, rgb: np.ndarray, depth_m: np.ndarray, name: str) -> np.ndarray | None:
        height, width = depth_m.shape
        x0, y0, x1, y1 = self.workspace_roi
        roi = np.zeros((height, width), dtype=bool)
        roi[int(y0 * height):int(y1 * height), int(x0 * width):int(x1 * width)] = True
        valid_depth = np.isfinite(depth_m) & (depth_m >= self.min_depth_m) & (depth_m <= self.max_depth_m)
        candidate = self._color_mask(rgb, name) & roi & valid_depth
        count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate.astype(np.uint8), 8)
        if count <= 1:
            return None
        component_id = max(range(1, count), key=lambda idx: int(stats[idx, cv2.CC_STAT_AREA]))
        if int(stats[component_id, cv2.CC_STAT_AREA]) < self.min_mask_pixels:
            return None
        return labels == component_id

    def estimate(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        intrinsics: np.ndarray,
        camera_to_world: np.ndarray,
    ) -> dict[str, dict[str, Any] | None]:
        """Return world-frame OBBs; `None` means the color mask was not reliable."""
        rgb = np.asarray(rgb, dtype=np.uint8)
        depth_m = np.asarray(depth_m, dtype=np.float32)
        intrinsics = np.asarray(intrinsics, dtype=np.float64).reshape(3, 3)
        camera_to_world = np.asarray(camera_to_world, dtype=np.float64).reshape(4, 4)
        if rgb.ndim != 3 or rgb.shape[2] != 3 or depth_m.shape != rgb.shape[:2]:
            raise ValueError(f"RGB/depth shape mismatch: rgb={rgb.shape}, depth={depth_m.shape}")
        if not np.all(np.isfinite(intrinsics)) or intrinsics[0, 0] <= 0 or intrinsics[1, 1] <= 0:
            raise ValueError("Invalid camera intrinsics")

        result: dict[str, dict[str, Any] | None] = {}
        with self._lock:
            for name, estimator in self.estimators.items():
                mask = self._initial_mask(rgb, depth_m, name)
                if mask is None:
                    result[name] = None
                    continue
                T_camera_object = np.asarray(
                    estimator.register(
                        K=intrinsics,
                        rgb=rgb,
                        depth=depth_m,
                        ob_mask=mask,
                        iteration=self.refine_iterations,
                    ),
                    dtype=np.float64,
                ).reshape(4, 4)
                if not np.all(np.isfinite(T_camera_object)):
                    result[name] = None
                    continue
                T_world_object = camera_to_world @ T_camera_object
                rotation = T_world_object[:3, :3]
                from scipy.spatial.transform import Rotation

                qx, qy, qz, qw = Rotation.from_matrix(rotation).as_quat()
                center = T_world_object[:3, 3]
                result[name] = {
                    "center": {"x": float(center[0]), "y": float(center[1]), "z": float(center[2])},
                    "extent": {
                        "x": float(self.half_extents[name][0]),
                        "y": float(self.half_extents[name][1]),
                        "z": float(self.half_extents[name][2]),
                    },
                    "orientation": {"w": float(qw), "x": float(qx), "y": float(qy), "z": float(qz)},
                }
        return result


@lru_cache(maxsize=2)
def get_block_localizer(
    foundationpose_root: str,
    mesh_dir: str,
    weights_dir: str,
    workspace_roi: tuple[float, float, float, float],
    min_mask_pixels: int,
) -> FoundationPoseBlockLocalizer:
    """Keep expensive CUDA model initialization alive across GaP script calls."""
    return FoundationPoseBlockLocalizer(
        foundationpose_root,
        mesh_dir,
        weights_dir,
        workspace_roi=workspace_roi,
        min_mask_pixels=min_mask_pixels,
    )
