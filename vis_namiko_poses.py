#!/usr/bin/env python3
"""
Visualize Namiko multi-object FoundationPose results by projecting 3D bbox + axis onto RGB frames.

Inputs:
  - poses_cam.csv from run_namiko_multi.py
  - rgb_left/frame_*.png
  - camera_info.json with K
  - meshes_dir/<object>.obj (used to compute bbox + to_origin)

Outputs:
  - out_dir/frame_000000.png ... (RGB images with overlays)
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import trimesh

from Utils import draw_posed_3d_box, draw_xyz_axis  # noqa: E402


_OBJECTS = ("red_block", "blue_block", "pink_block", "yellow_button", "green_button")


def _load_K(camera_info_json: Path) -> np.ndarray:
    ci = json.loads(camera_info_json.read_text(encoding="utf-8"))
    return np.asarray(ci["K"], dtype=np.float64).reshape(3, 3)


def _sorted_frames(dir_path: Path) -> List[Path]:
    frames = sorted(dir_path.glob("frame_*.png"))
    if not frames:
        raise FileNotFoundError(f"No frames under {dir_path}")
    return frames


def _read_rgb(path: Path) -> np.ndarray:
    import cv2

    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(str(path))
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _as_T(p: np.ndarray, q_xyzw: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation as R

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R.from_quat(np.asarray(q_xyzw, dtype=np.float64).reshape(4)).as_matrix()
    T[:3, 3] = np.asarray(p, dtype=np.float64).reshape(3)
    return T


def _load_poses_cam(csv_path: Path) -> Dict[Tuple[int, str], Tuple[np.ndarray, bool]]:
    poses: Dict[Tuple[int, str], Tuple[np.ndarray, bool]] = {}
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            fi = int(row["frame_idx"])
            name = str(row["object_name"])
            if name not in _OBJECTS:
                continue
            valid = str(row.get("valid", "1")).strip().lower() not in ("0", "false", "no", "nan")
            p = np.array([float(row["px"]), float(row["py"]), float(row["pz"])], dtype=np.float64)
            q = np.array([float(row["qx"]), float(row["qy"]), float(row["qz"]), float(row["qw"])], dtype=np.float64)
            poses[(fi, name)] = (_as_T(p, q), bool(valid))
    return poses


def _per_object_bbox(meshes_dir: Path) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    bbox_by_obj: Dict[str, np.ndarray] = {}
    to_origin_by_obj: Dict[str, np.ndarray] = {}
    for name in _OBJECTS:
        mesh_path = meshes_dir / f"{name}.obj"
        mesh = trimesh.load(str(mesh_path))
        to_origin, extents = trimesh.bounds.oriented_bounds(mesh)
        bbox = np.stack([-extents / 2, extents / 2], axis=0).reshape(2, 3)
        bbox_by_obj[name] = bbox
        to_origin_by_obj[name] = to_origin
    return bbox_by_obj, to_origin_by_obj


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rgb_dir", type=str, required=True)
    ap.add_argument("--camera_info_json", type=str, required=True)
    ap.add_argument("--poses_cam_csv", type=str, required=True)
    ap.add_argument("--meshes_dir", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--max_frames", type=int, default=-1)
    ap.add_argument("--frame_index", type=int, default=-1, help="If >=0, render only that frame index")
    args = ap.parse_args()

    rgb_dir = Path(args.rgb_dir).resolve()
    K = _load_K(Path(args.camera_info_json).resolve())
    poses = _load_poses_cam(Path(args.poses_cam_csv).resolve())
    meshes_dir = Path(args.meshes_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    bbox_by_obj, to_origin_by_obj = _per_object_bbox(meshes_dir)

    frames = _sorted_frames(rgb_dir)
    if int(args.frame_index) >= 0:
        fi = int(args.frame_index)
        if fi < 0 or fi >= len(frames):
            raise SystemExit(f"--frame_index must be in [0,{len(frames)-1}], got {fi}")
        frames = [frames[fi]]
    n = len(frames) if int(args.max_frames) <= 0 else min(len(frames), int(args.max_frames))
    frames = frames[:n]

    colors = {
        "red_block": (255, 0, 0),
        "blue_block": (0, 0, 255),
        "pink_block": (255, 0, 255),
        "yellow_button": (255, 255, 0),
        "green_button": (0, 255, 0),
    }

    import cv2

    for local_i, img_path in enumerate(frames):
        # When rendering a single frame, keep output filename as its true index.
        fi = int(args.frame_index) if int(args.frame_index) >= 0 else int(local_i)
        rgb = _read_rgb(img_path)
        vis = rgb.copy()
        for name in _OBJECTS:
            key = (fi, name)
            if key not in poses:
                continue
            T_cam_obj, valid = poses[key]
            if not valid:
                continue
            if not np.all(np.isfinite(T_cam_obj)):
                continue
            # Align bbox center definition with Utils.draw_* usage (same as run_demo.py).
            center_pose = T_cam_obj @ np.linalg.inv(to_origin_by_obj[name])
            if not np.all(np.isfinite(center_pose)):
                continue
            try:
                vis = draw_posed_3d_box(
                    K, img=vis, ob_in_cam=center_pose, bbox=bbox_by_obj[name], line_color=colors[name], linewidth=2
                )
                vis = draw_xyz_axis(
                    vis, ob_in_cam=center_pose, scale=0.06, K=K, thickness=2, transparency=0.0, is_input_rgb=True
                )
            except Exception:
                continue
        cv2.imwrite(str(out_dir / f"frame_{fi:06d}.png"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
        if (fi + 1) % 10 == 0:
            print(f"wrote {fi+1}/{n}")

    print(f"Wrote overlays under {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

