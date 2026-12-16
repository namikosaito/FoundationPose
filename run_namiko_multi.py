#!/usr/bin/env python3
"""
Run FoundationPose on Namiko_Calvin-like extracted left RGBD frames for multiple colored objects.

Inputs (from flower_vla_calvin extract scripts):
  - rgb_dir:   .../rgb_left/frame_000000.png
  - depth_dir: .../depth_left_uint16/frame_000000.png   (uint16, typically mm)
  - camera_info.json: has K (3x3 row-major) + width/height

Outputs:
  - poses_cam.csv with per-frame per-object pose in *camera* coordinates:
      frame_idx,object_name,px,py,pz,qx,qy,qz,qw,valid

Notes:
  - This script uses simple HSV color thresholding to get an initial object mask for `register()`.
    Tracking then runs without masks.
  - Designed for headless execution (no cv2.imshow).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

import nvdiffrast.torch as dr
import trimesh

from estimater import FoundationPose, PoseRefinePredictor, ScorePredictor  # noqa: E402


_OBJECTS = ("red_block", "blue_block", "pink_block", "yellow_button", "green_button")


def _load_easy_handeye_T_base_cam(calib_path: Path) -> np.ndarray:
    """
    Minimal loader for easy_handeye YAML:
      transform.translation.{x,y,z}
      transform.rotation.{x,y,z,w}  (xyzw)
    Returns T_base_cam (4x4).
    """
    import yaml
    from scipy.spatial.transform import Rotation as R

    d = yaml.safe_load(calib_path.read_text(encoding="utf-8"))
    t = d["transform"]["translation"]
    q = d["transform"]["rotation"]
    p = np.array([float(t["x"]), float(t["y"]), float(t["z"])], dtype=np.float64)
    quat_xyzw = np.array([float(q["x"]), float(q["y"]), float(q["z"]), float(q["w"])], dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R.from_quat(quat_xyzw).as_matrix()
    T[:3, 3] = p
    return T


def _backproject_uv_depth_to_cam(K: np.ndarray, uv: Tuple[float, float], z: float) -> np.ndarray:
    u, v = float(uv[0]), float(uv[1])
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    return np.array([x, y, z], dtype=np.float64)


def _select_component_by_expected_base_xy(
    raw_mask: np.ndarray,
    depth_m: np.ndarray,
    *,
    K: np.ndarray,
    T_base_cam: np.ndarray,
    expected_xy_m: List[Tuple[float, float]],
    min_area: int = 300,
    depth_range_m: Tuple[float, float] = (0.20, 0.90),
) -> Tuple[bool, np.ndarray]:
    """
    Choose the component whose backprojected centroid (cam->base) is closest to expected base (x,y).
    """
    import cv2

    ok, gated = _select_connected_component(
        raw_mask,
        depth_m,
        min_area=min_area,
        depth_range_m=depth_range_m,
        prefer="largest",  # we will score candidates ourselves
    )
    if not ok:
        return False, gated

    m = gated.astype(bool)
    mm = (m.astype(np.uint8) * 255)
    n, labels, stats, _centroids = cv2.connectedComponentsWithStats(mm, connectivity=8)
    if n <= 1:
        return True, m

    T_cam_base = np.linalg.inv(np.asarray(T_base_cam, dtype=np.float64).reshape(4, 4))

    best_i = -1
    best_score = float("inf")
    d = np.asarray(depth_m, dtype=np.float64)
    H, W = d.shape[:2]

    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < int(min_area):
            continue
        comp = labels == i
        ys, xs = np.where(comp)
        if xs.size == 0:
            continue
        # centroid in pixel
        u = float(np.mean(xs))
        v = float(np.mean(ys))
        # robust depth within component
        dd = d[comp]
        dd = dd[(dd > 0.001) & np.isfinite(dd)]
        if dd.size == 0:
            continue
        z = float(np.median(dd))
        # backproject -> cam -> base
        p_cam = _backproject_uv_depth_to_cam(K, (u, v), z)
        p_base = (T_cam_base @ np.array([p_cam[0], p_cam[1], p_cam[2], 1.0], dtype=np.float64))[:3]
        xb, yb = float(p_base[0]), float(p_base[1])
        # distance to nearest expected
        score = min(((xb - ex) ** 2 + (yb - ey) ** 2) ** 0.5 for ex, ey in expected_xy_m)
        if score < best_score:
            best_score = score
            best_i = i

    if best_i < 0:
        return True, m

    return True, (labels == best_i)


def _mask_from_base_xy_prior(
    depth_m: np.ndarray,
    *,
    K: np.ndarray,
    T_base_cam: np.ndarray,
    expected_xy_m: Tuple[float, float],
    radius_m: float = 0.06,
    depth_range_m: Tuple[float, float] = (0.20, 0.90),
    top_quantile: float = 0.35,
) -> np.ndarray:
    """
    Build a mask using ONLY depth + base-XY prior (robust to background colors).
    - Convert each pixel (u,v,depth) -> cam xyz -> base xyz.
    - Keep pixels whose base (x,y) is within radius of expected.
    - Optionally keep only the closest quantile in depth (top surface).
    """
    d = np.asarray(depth_m, dtype=np.float64)
    H, W = d.shape[:2]
    dmin, dmax = float(depth_range_m[0]), float(depth_range_m[1])
    valid = (d > dmin) & (d < dmax) & np.isfinite(d)

    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])

    # pixel grids
    us = (np.arange(W, dtype=np.float64)[None, :]).repeat(H, axis=0)
    vs = (np.arange(H, dtype=np.float64)[:, None]).repeat(W, axis=1)

    z = d
    x = (us - cx) * z / fx
    y = (vs - cy) * z / fy

    # cam -> base
    T_cam_base = np.linalg.inv(np.asarray(T_base_cam, dtype=np.float64).reshape(4, 4))
    R = T_cam_base[:3, :3]
    t = T_cam_base[:3, 3]

    xb = R[0, 0] * x + R[0, 1] * y + R[0, 2] * z + t[0]
    yb = R[1, 0] * x + R[1, 1] * y + R[1, 2] * z + t[1]

    ex, ey = float(expected_xy_m[0]), float(expected_xy_m[1])
    dist = np.sqrt((xb - ex) ** 2 + (yb - ey) ** 2)
    m = valid & (dist <= float(radius_m))

    if float(top_quantile) > 0 and float(top_quantile) < 1.0:
        dd = d[m]
        if dd.size > 50:
            th = float(np.quantile(dd, float(top_quantile)))
            m = m & (d <= th)

    # cleanup + thicken a bit
    import cv2

    k = np.ones((9, 9), np.uint8)
    mm = cv2.morphologyEx(m.astype(np.uint8) * 255, cv2.MORPH_CLOSE, k) > 0
    mm = cv2.dilate(mm.astype(np.uint8) * 255, np.ones((5, 5), np.uint8), iterations=1) > 0
    return mm.astype(bool)


def _union_base_xy_priors(
    depth_m: np.ndarray,
    *,
    K: np.ndarray,
    T_base_cam: np.ndarray,
    expected_candidates_xy_m: List[Tuple[float, float]],
    radius_m: float = 0.08,
    depth_range_m: Tuple[float, float] = (0.20, 0.90),
    top_quantile: float = 0.40,
) -> np.ndarray:
    m = np.zeros(depth_m.shape[:2], dtype=bool)
    for ex, ey in expected_candidates_xy_m:
        m |= _mask_from_base_xy_prior(
            depth_m,
            K=K,
            T_base_cam=T_base_cam,
            expected_xy_m=(ex, ey),
            radius_m=radius_m,
            depth_range_m=depth_range_m,
            top_quantile=top_quantile,
        )
    return m


def _button_masks_from_depth(rgb: np.ndarray, depth_m: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Derive initial masks for yellow/green buttons from depth "bump" segmentation.
    This avoids reliance on background-sensitive HSV thresholds.
    """
    import cv2

    d = np.asarray(depth_m, dtype=np.float64)
    H, W = d.shape[:2]
    valid = (d > 0.20) & (d < 1.20) & np.isfinite(d)

    # 0) Try circle detection first (buttons are near-circular).
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (9, 9), 1.5)
    roi = gray.copy()
    roi[:, int(W * 0.60) :] = 0
    roi[int(H * 0.70) :, :] = 0
    circles = cv2.HoughCircles(
        roi,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=120,
        param1=120,
        param2=28,
        minRadius=28,
        maxRadius=90,
    )
    if circles is not None:
        circles = np.round(circles[0]).astype(int)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        found: Dict[str, np.ndarray] = {}
        for (cx, cy, r) in circles[:6]:
            if cx < 60 or cy < 60:
                continue
            if cx >= int(W * 0.60) or cy >= int(H * 0.70):
                continue
            rr = int(r * 0.95)
            mask = np.zeros((H, W), dtype=np.uint8)
            cv2.circle(mask, (int(cx), int(cy)), rr, 255, -1)
            m = (mask > 0) & valid
            if m.sum() < 500:
                continue
            hh = hsv[..., 0][m]
            ss = hsv[..., 1][m]
            vv = hsv[..., 2][m]
            ok = (ss > 30) & (vv > 30)
            if ok.sum() < 80:
                continue
            hue = float(np.median(hh[ok]))
            if 18 <= hue <= 45 and "yellow_button" not in found:
                found["yellow_button"] = m
            elif 45 < hue <= 95 and "green_button" not in found:
                found["green_button"] = m
        if len(found) >= 2:
            return found

    # Estimate local table surface depth by morphological closing (fills small bumps).
    d32 = d.astype(np.float32)
    d32[~valid] = 0.0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
    table = cv2.morphologyEx(d32, cv2.MORPH_CLOSE, k)

    # Height above table: positive where object is closer than table.
    height = (table - d32)
    # Buttons are ~2cm tall; keep only modest bumps (reject tall structures like gripper/fixtures).
    bump = valid & (height > 0.003) & (height < 0.03)

    # Focus on left/top region (buttons are on left side and upper half in this setup).
    bump[:, int(W * 0.55) :] = False
    bump[: int(H * 0.05), :] = False
    bump[int(H * 0.65) :, :] = False

    # Remove blocks by masking out saturated red/blue/pink regions (rough).
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    sat = hsv[..., 1]
    val = hsv[..., 2]
    block_like = (sat > 90) & (val > 70) & (hsv[..., 0] < 175)  # keep broad; just reduces false bumps
    bump = bump & (~block_like)

    bump_u8 = (bump.astype(np.uint8) * 255)
    bump_u8 = cv2.morphologyEx(bump_u8, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bump_u8, connectivity=8)

    comps: List[Tuple[int, int, int, int, int]] = []  # (i, area, x,y,w,h)
    for i in range(1, n):
        x, y, w, h, area = [int(v) for v in stats[i].tolist()]
        if area < 1200:
            continue
        if w < 35 or h < 35:
            continue
        if w > 220 or h > 220:
            continue
        # round-ish
        ar = w / max(h, 1)
        if ar < 0.6 or ar > 1.7:
            continue
        # avoid very top-left fixture
        cx = x + w / 2.0
        cy = y + h / 2.0
        if cx < 80 or cy < 60:
            continue
        comps.append((i, area, x, y, w, h))

    # Pick up to 2 largest components.
    comps.sort(key=lambda t: t[1], reverse=True)
    comps = comps[:4]  # allow a bit more, then classify by color

    masks: Dict[str, np.ndarray] = {"yellow_button": None, "green_button": None}  # type: ignore[assignment]
    for i, _area, _x, _y, _w, _h in comps:
        m = labels == i
        # classify by hue on top pixels
        hh = hsv[..., 0][m]
        ss = hsv[..., 1][m]
        vv = hsv[..., 2][m]
        ok = (ss > 40) & (vv > 40)
        if ok.sum() < 50:
            continue
        hue = float(np.median(hh[ok]))
        # yellow ~ 20-40, green ~ 45-90
        if 18 <= hue <= 42 and masks["yellow_button"] is None:
            masks["yellow_button"] = m
        elif 42 < hue <= 95 and masks["green_button"] is None:
            masks["green_button"] = m

    # Fallback: if one missing, assign by left-right order.
    if masks["yellow_button"] is None or masks["green_button"] is None:
        # choose two largest comps and assign by x centroid (yellow is usually more left in this setup)
        cand = []
        for i, area, *_ in comps:
            m = labels == i
            ys, xs = np.where(m)
            if xs.size == 0:
                continue
            cand.append((float(xs.mean()), i, area))
        cand.sort(key=lambda t: t[0])  # left to right
        if len(cand) >= 2:
            left_i = cand[0][1]
            right_i = cand[1][1]
            if masks["yellow_button"] is None:
                masks["yellow_button"] = labels == left_i
            if masks["green_button"] is None:
                masks["green_button"] = labels == right_i

    # If we got both but they appear swapped (by left-right order), swap them.
    if (masks["yellow_button"] is not None) and (masks["green_button"] is not None):
        ys, xs = np.where(masks["yellow_button"])
        yg, xg = np.where(masks["green_button"])
        if xs.size > 0 and xg.size > 0:
            if float(xs.mean()) > float(xg.mean()):
                masks["yellow_button"], masks["green_button"] = masks["green_button"], masks["yellow_button"]

    # Ensure boolean arrays or None
    out: Dict[str, np.ndarray] = {}
    for kname, mv in masks.items():
        if mv is None:
            continue
        out[kname] = mv.astype(bool)
    return out


def _load_K(camera_info_json: Path) -> np.ndarray:
    ci = json.loads(camera_info_json.read_text(encoding="utf-8"))
    K = np.asarray(ci["K"], dtype=np.float64).reshape(3, 3)
    return K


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
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb


def _read_depth_u16(path: Path, depth_scale: float) -> np.ndarray:
    import cv2

    d = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if d is None:
        raise FileNotFoundError(str(path))
    if d.ndim != 2:
        raise ValueError(f"Depth must be HxW uint16, got {d.shape} from {path}")
    if d.dtype != np.uint16:
        # some decoders load as uint32; handle gracefully
        d = d.astype(np.uint16)
    depth_m = d.astype(np.float64) * float(depth_scale)
    return depth_m


_OBJ_SIZE_M = {
    # approximate metric sizes used in primitive mesh generator
    "red_block": 0.08,
    "blue_block": 0.08,
    "pink_block": 0.12,
    "yellow_button": 0.07,
    "green_button": 0.07,
}


def _estimate_z_from_mask(K: np.ndarray, mask: np.ndarray, obj: str) -> float:
    """
    Estimate object depth Z (meters) from apparent pixel size and known metric size.
    Uses bbox diameter in pixels and fx/fy.
    """
    ys, xs = np.where(mask.astype(bool))
    if xs.size < 50:
        return 0.6
    w = float(xs.max() - xs.min() + 1)
    h = float(ys.max() - ys.min() + 1)
    d_px = max(5.0, 0.5 * (w + h))
    size_m = float(_OBJ_SIZE_M.get(obj, 0.08))
    f = float(0.5 * (K[0, 0] + K[1, 1]))
    z = (f * size_m) / d_px
    return float(np.clip(z, 0.25, 1.20))


def _pseudo_depth_from_mask(
    K: np.ndarray,
    mask: np.ndarray,
    obj: str,
    *,
    bg_depth: float = 2.0,
) -> np.ndarray:
    """
    Construct a depth map (meters) for RGB-only fallback:
      - background = bg_depth (valid but far)
      - object mask = estimated Z (near)
    """
    H, W = mask.shape[:2]
    z = _estimate_z_from_mask(K, mask, obj)
    depth = np.full((H, W), float(bg_depth), dtype=np.float64)
    depth[mask.astype(bool)] = float(z)
    return depth


def _preprocess_rgb_for_masks(
    rgb: np.ndarray,
    *,
    mode: str,
    gamma: float,
) -> np.ndarray:
    """
    Preprocess RGB to make HSV color masks more stable across exposure/white-balance shifts.
    Intended for segmentation/mask generation only (not for the main pose network).
    """
    import cv2
    import numpy as np

    mode = str(mode).strip().lower()
    if mode in ("", "none", "off", "0"):
        return rgb

    out = rgb

    def apply_gamma(img: np.ndarray, g: float) -> np.ndarray:
        g = float(g)
        if not np.isfinite(g) or g <= 0:
            return img
        x = np.clip(img.astype(np.float32) / 255.0, 0.0, 1.0)
        y = np.power(x, 1.0 / g)
        return np.clip(y * 255.0, 0.0, 255.0).astype(np.uint8)

    if mode in ("clahe", "clahe_gamma", "auto"):
        lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB)
        L, A, B = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        L2 = clahe.apply(L)
        out = cv2.cvtColor(cv2.merge([L2, A, B]), cv2.COLOR_LAB2RGB)

    if mode in ("gamma", "clahe_gamma", "auto"):
        if mode == "auto":
            y = out.astype(np.float32)
            luma = float(0.2126 * y[..., 0].mean() + 0.7152 * y[..., 1].mean() + 0.0722 * y[..., 2].mean())
            g = 1.35 if luma < 90 else (0.85 if luma > 170 else 1.0)
        else:
            g = float(gamma)
        out = apply_gamma(out, g)

    if mode not in ("clahe", "gamma", "clahe_gamma", "auto"):
        raise ValueError(f"Unknown --rgb_mask_preprocess mode: {mode}")
    return out


def _hsv_mask(rgb: np.ndarray, obj: str) -> np.ndarray:
    import cv2

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    def in_range(lo, hi):
        lo = np.array(lo, dtype=np.uint8)
        hi = np.array(hi, dtype=np.uint8)
        return cv2.inRange(hsv, lo, hi) > 0

    # Tuned for typical brightly colored tabletop objects.
    # NOTE: red and pink HSV ranges are intentionally MUTUALLY EXCLUSIVE; the
    # previous overlap at H=170..180 caused red masks to leak onto the pink
    # block (and vice-versa), which made the per-color length prior pick the
    # wrong component or merge red+pink into a single blob and put red's pose
    # somewhere off-object. See _make_disjoint_block_masks() for the canonical
    # joint mask used at registration time.
    if obj == "red_block":
        # Pure red only; do NOT include the H≈170..180 wrap-around (that band
        # is shared with magenta/pink and is the main source of leakage).
        m = in_range((0, 100, 80), (8, 255, 255))
    elif obj == "blue_block":
        m = in_range((95, 70, 50), (135, 255, 255))
    elif obj == "pink_block":
        # Pink / magenta range; capped just below the wrap-around so it does
        # not leak into red.
        m = in_range((140, 60, 60), (170, 255, 255))
    elif obj == "yellow_button":
        m = in_range((18, 80, 80), (40, 255, 255))
    elif obj == "green_button":
        m = in_range((40, 70, 50), (90, 255, 255))
    else:
        raise KeyError(obj)

    # Cleanup
    k = np.ones((7, 7), np.uint8)
    m = cv2.morphologyEx(m.astype(np.uint8) * 255, cv2.MORPH_OPEN, k) > 0
    m = cv2.morphologyEx(m.astype(np.uint8) * 255, cv2.MORPH_CLOSE, k) > 0
    return m.astype(bool)


def _select_connected_component(
    mask: np.ndarray,
    depth_m: np.ndarray,
    *,
    min_area: int = 500,
    depth_range_m: Tuple[float, float] = (0.15, 1.25),
    prefer: str = "largest",  # "largest" | "closest"
) -> Tuple[bool, np.ndarray]:
    """
    Pick a single plausible object component from a raw color mask.
    Heuristics:
      - gate by valid depth and a reasonable working range (tabletop)
      - prefer components not touching image border (background spill)
      - choose largest remaining component
    """
    import cv2

    m = mask.astype(bool)
    if depth_m is not None:
        d = np.asarray(depth_m)
        dmin, dmax = float(depth_range_m[0]), float(depth_range_m[1])
        d_ok = (d > dmin) & (d < dmax)  # meters
        m = m & d_ok

    if int(m.sum()) < int(min_area):
        return False, m

    mm = (m.astype(np.uint8) * 255)
    n, labels, stats, _centroids = cv2.connectedComponentsWithStats(mm, connectivity=8)
    if n <= 1:
        return True, m

    H, W = m.shape[:2]
    best_i = -1
    best_area = -1
    best_depth = float("inf")
    for i in range(1, n):
        x, y, w, h, area = [int(v) for v in stats[i].tolist()]
        if area < int(min_area):
            continue
        # Reject components that touch the image border (often background).
        if x <= 0 or y <= 0 or (x + w) >= (W - 1) or (y + h) >= (H - 1):
            continue
        if prefer == "closest" and depth_m is not None:
            comp = labels == i
            dd = d[comp]
            dd = dd[(dd > 0.001) & np.isfinite(dd)]
            if dd.size == 0:
                continue
            med = float(np.median(dd))
            # Choose the closest plausible component; tie-break by area.
            if med < best_depth - 1e-6 or (abs(med - best_depth) <= 1e-6 and area > best_area):
                best_depth = med
                best_area = area
                best_i = i
        else:
            if area > best_area:
                best_area = area
                best_i = i

    if best_i < 0:
        # Fall back to the largest component if all touch borders.
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area > best_area:
                best_area = area
                best_i = i

    sel = labels == best_i
    return True, sel


def _estimate_mask_length_m(mask: np.ndarray, depth_m: np.ndarray, K: np.ndarray, *, max_pts: int = 6000) -> float:
    """
    Estimate object length (meters) from a binary mask using depth->3D backprojection.
    We take the 3D points within the mask, compute PCA first axis, and return a robust
    5-95 percentile extent along that axis.
    Returns NaN if insufficient valid points.
    """
    if depth_m is None or mask is None:
        return float("nan")
    m = mask.astype(bool)
    if int(m.sum()) < 200:
        return float("nan")
    d = np.asarray(depth_m, dtype=np.float64)
    m = m & np.isfinite(d) & (d > 0.15) & (d < 1.50)
    ys, xs = np.where(m)
    if xs.size < 300:
        return float("nan")

    # subsample for speed
    if xs.size > int(max_pts):
        idx = np.random.choice(xs.size, size=int(max_pts), replace=False)
        xs = xs[idx]
        ys = ys[idx]
    z = d[ys, xs]
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    x = (xs.astype(np.float64) - cx) * z / fx
    y = (ys.astype(np.float64) - cy) * z / fy
    pts = np.stack([x, y, z.astype(np.float64)], axis=1)
    pts -= pts.mean(axis=0, keepdims=True)
    if pts.shape[0] < 300:
        return float("nan")
    cov = (pts.T @ pts) / max(1.0, float(len(pts) - 1))
    vals, vecs = np.linalg.eigh(cov)
    v = vecs[:, int(np.argmax(vals))]
    s = pts @ v
    lo = float(np.quantile(s, 0.05))
    hi = float(np.quantile(s, 0.95))
    return float(max(0.0, hi - lo))


def _select_component_by_length_prior(
    raw_mask: np.ndarray,
    depth_m: np.ndarray,
    K: np.ndarray,
    *,
    expected_len_m: float,
    min_area: int = 900,
    depth_range_m: Tuple[float, float] = (0.20, 1.10),
) -> Tuple[bool, np.ndarray]:
    """
    If raw mask contains multiple components, choose the one whose 3D length best matches expected_len_m.
    Falls back to largest-component selection if we can't estimate length.
    """
    import cv2

    ok, gated = _select_connected_component(
        raw_mask,
        depth_m,
        min_area=min_area,
        depth_range_m=depth_range_m,
        prefer="largest",
    )
    if not ok:
        return False, gated

    m = gated.astype(bool)
    mm = (m.astype(np.uint8) * 255)
    n, labels, stats, _centroids = cv2.connectedComponentsWithStats(mm, connectivity=8)
    if n <= 1:
        return True, m

    best_i = -1
    best_score = float("inf")
    best_area = -1
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < int(min_area):
            continue
        comp = labels == i
        L = _estimate_mask_length_m(comp, depth_m, K)
        if not np.isfinite(L):
            continue
        score = abs(float(L) - float(expected_len_m))
        # prefer closest length; tie-break by area
        if score < best_score - 1e-6 or (abs(score - best_score) <= 1e-6 and area > best_area):
            best_score = score
            best_area = area
            best_i = i

    if best_i < 0:
        return True, m
    return True, (labels == best_i)


def _select_component_by_length_prior_v2(
    raw_mask: np.ndarray,
    depth_m: Optional[np.ndarray],
    K: np.ndarray,
    *,
    expected_len_m: float,
    min_area: int = 900,
    depth_range_m: Tuple[float, float] = (0.20, 1.10),
) -> Tuple[bool, np.ndarray]:
    """
    Pick the connected component (out of ALL components in `raw_mask`) whose
    backprojected 3D length best matches `expected_len_m`.

    Unlike the original `_select_component_by_length_prior`, this version does
    not collapse the mask down to "the largest component" first, so blocks
    with similar HSV (e.g. red and a leftover pink fleck) are correctly
    separated by metric length instead of by pixel area.
    """
    import cv2

    m = raw_mask.astype(bool)
    if depth_m is not None:
        d = np.asarray(depth_m)
        dmin, dmax = float(depth_range_m[0]), float(depth_range_m[1])
        m = m & (d > dmin) & (d < dmax)
    if int(m.sum()) < int(min_area):
        return False, m

    mm = (m.astype(np.uint8) * 255)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mm, connectivity=8)
    if n <= 1:
        return False, m

    H, W = m.shape[:2]
    best_i = -1
    best_score = float("inf")
    best_area = -1
    fallback_i = -1
    fallback_area = -1
    for i in range(1, n):
        x, y, w, h, area = [int(v) for v in stats[i].tolist()]
        if area < int(min_area):
            continue
        if x <= 0 or y <= 0 or (x + w) >= (W - 1) or (y + h) >= (H - 1):
            continue
        if area > fallback_area:
            fallback_area = area
            fallback_i = i
        comp = labels == i
        L = _estimate_mask_length_m(comp, depth_m, K) if depth_m is not None else float("nan")
        if not np.isfinite(L):
            continue
        score = abs(float(L) - float(expected_len_m))
        if score < best_score - 1e-6 or (abs(score - best_score) <= 1e-6 and area > best_area):
            best_score = score
            best_area = area
            best_i = i

    chosen = best_i if best_i >= 0 else fallback_i
    if chosen < 0:
        return False, m
    return True, (labels == chosen)


def _make_disjoint_block_masks(
    rgb: np.ndarray,
    depth_m: Optional[np.ndarray],
    K: np.ndarray,
    *,
    T_base_cam: Optional[np.ndarray] = None,
    workspace_image_roi_xy: Tuple[float, float, float, float] = (0.0, 0.10, 0.72, 1.0),
    workspace_base_xy_bounds: Tuple[float, float, float, float] = (-0.40, 0.50, -0.40, 0.40),
) -> Dict[str, Optional[np.ndarray]]:
    """
    Build mutually-exclusive registration masks for red/blue/pink blocks at
    the initial frame. The function:

      1. Computes tight HSV color masks (no overlap zone between red & pink).
      2. Removes a dilation of the opposing color from each red/pink raw mask,
         so leakage at the H wrap-around cannot pollute the other.
      3. For each color, selects the connected component whose 3D length best
         matches the metric expected length (red≈8cm, blue≈8cm, pink≈12cm).
      4. As a last guard, if red & pink end up as essentially the same blob,
         keeps it as the longer one (pink) and drops the shorter (red).

    Buttons are handled separately upstream (depth-bump / Hough / explicit UV).
    """
    import cv2

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    def in_range(lo, hi):
        return cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8)) > 0

    raw_red = in_range((0, 100, 80), (8, 255, 255))
    raw_pink = in_range((140, 60, 60), (170, 255, 255))
    raw_blue = in_range((95, 70, 50), (135, 255, 255))

    # Restrict block masks to the table-side workspace ROI (image plane). The
    # Franka robot base on the right side of the camera frame can occasionally
    # produce false-positive blue components on its labels/casing; the robot is
    # essentially never inside the workspace area where blocks live.
    H_img, W_img = rgb.shape[:2]
    rx0 = int(max(0, float(workspace_image_roi_xy[0]) * W_img))
    ry0 = int(max(0, float(workspace_image_roi_xy[1]) * H_img))
    rx1 = int(min(W_img, float(workspace_image_roi_xy[2]) * W_img))
    ry1 = int(min(H_img, float(workspace_image_roi_xy[3]) * H_img))
    ws_roi = np.zeros((H_img, W_img), dtype=bool)
    if rx1 > rx0 and ry1 > ry0:
        ws_roi[ry0:ry1, rx0:rx1] = True
    raw_red = raw_red & ws_roi
    raw_pink = raw_pink & ws_roi
    raw_blue = raw_blue & ws_roi

    k9 = np.ones((9, 9), np.uint8)
    pink_dil = cv2.dilate(raw_pink.astype(np.uint8) * 255, k9) > 0
    red_dil = cv2.dilate(raw_red.astype(np.uint8) * 255, k9) > 0
    raw_red = raw_red & (~pink_dil)
    raw_pink = raw_pink & (~red_dil)

    k7 = np.ones((7, 7), np.uint8)
    out: Dict[str, Optional[np.ndarray]] = {}
    for name, raw in (("red_block", raw_red), ("blue_block", raw_blue), ("pink_block", raw_pink)):
        cleaned = cv2.morphologyEx(raw.astype(np.uint8) * 255, cv2.MORPH_OPEN, k7) > 0
        cleaned = cv2.morphologyEx(cleaned.astype(np.uint8) * 255, cv2.MORPH_CLOSE, k7) > 0
        if depth_m is not None:
            ok, sel = _select_component_by_length_prior_v2(
                cleaned,
                depth_m,
                K,
                expected_len_m=float(_OBJ_SIZE_M.get(name, 0.08)),
                min_area=1000,
                depth_range_m=(0.20, 1.10),
            )
            out[name] = sel if ok else None
        else:
            out[name] = cleaned if int(cleaned.sum()) > 800 else None

    mr = out.get("red_block")
    mp = out.get("pink_block")
    if mr is not None and mp is not None:
        inter = int((mr & mp).sum())
        union = int((mr | mp).sum())
        if union > 0 and (inter / max(1, union)) > 0.30:
            Lr = _estimate_mask_length_m(mr, depth_m, K) if depth_m is not None else float("nan")
            Lp = _estimate_mask_length_m(mp, depth_m, K) if depth_m is not None else float("nan")
            if np.isfinite(Lp) and (not np.isfinite(Lr) or Lp >= Lr):
                out["red_block"] = None
            else:
                out["pink_block"] = None

    # Pink fallback: in some sessions the pink block has lower saturation/value
    # (pastel/duller pink), so the strict HSV (S>=60, V>=60) + OPEN(7x7) erodes
    # the mask away. Retry pink with a looser HSV range and a CLOSE-only cleanup,
    # then re-apply length prior. Always subtract red dilation to keep red/pink
    # mutually exclusive.
    if out.get("pink_block") is None or (
        out.get("pink_block") is not None and int(out["pink_block"].sum()) < 1500
    ):
        loose_pink = in_range((130, 30, 30), (178, 255, 255))
        loose_pink = loose_pink & (~red_dil)
        kc = np.ones((9, 9), np.uint8)
        loose_pink = cv2.morphologyEx(loose_pink.astype(np.uint8) * 255, cv2.MORPH_CLOSE, kc) > 0
        loose_pink = cv2.morphologyEx(loose_pink.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
        if depth_m is not None:
            ok2, sel2 = _select_component_by_length_prior_v2(
                loose_pink,
                depth_m,
                K,
                expected_len_m=float(_OBJ_SIZE_M.get("pink_block", 0.12)),
                min_area=800,
                depth_range_m=(0.20, 1.10),
            )
            if ok2 and sel2 is not None and int(sel2.sum()) >= 1500:
                out["pink_block"] = sel2.astype(bool)
        else:
            if int(loose_pink.sum()) > 1500:
                out["pink_block"] = loose_pink.astype(bool)

    # If pink overlaps with red after fallback, drop the smaller (likely red leak).
    mr = out.get("red_block")
    mp = out.get("pink_block")
    if mr is not None and mp is not None:
        inter = int((mr & mp).sum())
        union = int((mr | mp).sum())
        if union > 0 and (inter / max(1, union)) > 0.30:
            Lr = _estimate_mask_length_m(mr, depth_m, K) if depth_m is not None else float("nan")
            Lp = _estimate_mask_length_m(mp, depth_m, K) if depth_m is not None else float("nan")
            if np.isfinite(Lp) and (not np.isfinite(Lr) or Lp >= Lr):
                out["red_block"] = None
            else:
                out["pink_block"] = None
    return out


def _block_pose_sane_in_base(
    name: str,
    pose_cam: np.ndarray,
    *,
    T_base_cam: Optional[np.ndarray],
    z_base_min: float = -0.05,
    z_base_max: float = 0.20,
) -> bool:
    """
    Reject block poses whose translation, after cam->base transform, is far
    above/below the table. We only check when calibration is available; with
    no calib we fall back to the existing camera-frame sanity check.
    """
    if T_base_cam is None:
        return True
    p = pose_cam[:3, 3]
    if not np.all(np.isfinite(p)):
        return False
    p_h = np.array([float(p[0]), float(p[1]), float(p[2]), 1.0], dtype=np.float64)
    p_base = (np.asarray(T_base_cam, dtype=np.float64).reshape(4, 4) @ p_h)[:3]
    z = float(p_base[2])
    if not (float(z_base_min) <= z <= float(z_base_max)):
        return False
    return True


def _enforce_block_separation(
    last_pose: Dict[str, np.ndarray],
    *,
    min_dist_m: float = 0.05,
) -> List[str]:
    """
    Return the names of blocks whose 3D pose is too close to another block's,
    invalidating the lower-priority object in each conflicting pair. Priority:
    pink (most distinctive shape) > blue > red. Buttons are not checked here.
    """
    bad: List[str] = []
    pairs = [
        ("red_block", "pink_block"),
        ("red_block", "blue_block"),
        ("pink_block", "blue_block"),
    ]
    priority = {"pink_block": 0, "blue_block": 1, "red_block": 2}
    for a, b in pairs:
        if a in last_pose and b in last_pose:
            pa = last_pose[a][:3, 3]
            pb = last_pose[b][:3, 3]
            d = float(np.linalg.norm(np.asarray(pa, dtype=np.float64) - np.asarray(pb, dtype=np.float64)))
            if d < float(min_dist_m):
                worse = a if priority[a] > priority[b] else b
                if worse not in bad:
                    bad.append(worse)
    return bad


def _maybe_swap_red_pink_by_length(masks: Dict[str, np.ndarray], depth_m: np.ndarray, K: np.ndarray) -> None:
    """
    If red/pink masks overlap heavily or lengths look swapped, swap them in-place.
    This protects against occasional HSV leakage between red/pink under lighting changes.
    """
    mr = masks.get("red_block")
    mp = masks.get("pink_block")
    if mr is None or mp is None or depth_m is None:
        return
    mr = mr.astype(bool)
    mp = mp.astype(bool)
    inter = int((mr & mp).sum())
    union = int((mr | mp).sum())
    if union <= 0:
        return

    # Only act when they collide a bit.
    iou = inter / max(1, union)
    if iou < 0.08:
        return

    Lr = _estimate_mask_length_m(mr, depth_m, K)
    Lp = _estimate_mask_length_m(mp, depth_m, K)
    if not (np.isfinite(Lr) and np.isfinite(Lp)):
        return

    # Expected: pink longer than red.
    if Lr > Lp:
        masks["red_block"], masks["pink_block"] = masks["pink_block"], masks["red_block"]


def _parse_uv_int(s: str) -> Optional[Tuple[int, int]]:
    s = str(s).strip()
    if not s:
        return None
    parts = [p.strip() for p in s.split(",")]
    if len(parts) != 2:
        return None
    return int(float(parts[0])), int(float(parts[1]))


def _rect_roi_mask(H: int, W: int, u0: int, v0: int, half_u: int, half_v: int) -> np.ndarray:
    """Boolean mask: pixels inside axis-aligned rectangle around (u0,v0), clipped to image."""
    x0 = max(0, u0 - int(half_u))
    x1 = min(W, u0 + int(half_u) + 1)
    y0 = max(0, v0 - int(half_v))
    y1 = min(H, v0 + int(half_v) + 1)
    m = np.zeros((H, W), dtype=bool)
    if x1 > x0 and y1 > y0:
        m[y0:y1, x0:x1] = True
    return m


def _mask_centroid_cam(K: np.ndarray, mask: np.ndarray, depth_m: np.ndarray) -> np.ndarray:
    """Median-depth backprojection of mask pixel centroid; shape (3,). NaNs if unusable."""
    m = mask.astype(bool) & np.isfinite(depth_m) & (depth_m > 0.18) & (depth_m < 1.30)
    ys, xs = np.where(m)
    if xs.size < 30:
        return np.full(3, np.nan, dtype=np.float64)
    u = float(xs.mean())
    v = float(ys.mean())
    z = float(np.median(depth_m[m]))
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    return np.array([x, y, z], dtype=np.float64)


def _project_cam_xyz_to_uv(K: np.ndarray, p_cam: np.ndarray) -> Tuple[float, float]:
    p = np.asarray(p_cam, dtype=np.float64).reshape(3)
    x, y, z = float(p[0]), float(p[1]), float(p[2])
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    if not np.isfinite(z) or z <= 1e-9:
        return (float("nan"), float("nan"))
    u = fx * x / z + cx
    v = fy * y / z + cy
    return (float(u), float(v))


def _circle_mask_uv_depth(
    H: int,
    W: int,
    u: int,
    v: int,
    radius_px: int,
    depth_m: Optional[np.ndarray],
) -> np.ndarray:
    """Small circular mask at (u,v), optionally gated by closest depth band (button top)."""
    import cv2

    u = int(np.clip(u, 0, W - 1))
    v = int(np.clip(v, 0, H - 1))
    rr = int(max(8, radius_px))
    mm = np.zeros((H, W), dtype=np.uint8)
    cv2.circle(mm, (u, v), rr, 255, -1)
    m = mm > 0
    if depth_m is not None:
        d = np.asarray(depth_m, dtype=np.float64)
        m = m & np.isfinite(d) & (d > 0.20) & (d < 1.20)
        dd = d[m]
        if dd.size > 40:
            th = float(np.quantile(dd, 0.35))
            m = m & (d <= th)
        m = cv2.morphologyEx(m.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
        m = cv2.morphologyEx(m.astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)) > 0
    return m.astype(bool)


def _clamp_oversized_button_masks(
    button_masks: Dict[str, np.ndarray],
    *,
    yc: Tuple[int, int],
    gc: Tuple[int, int],
    H: int,
    W: int,
    depth_m: Optional[np.ndarray],
    max_area: int = 5200,
    max_side: int = 96,
    circle_r_px: int = 36,
) -> Dict[str, np.ndarray]:
    """
    Depth/Hough blobs sometimes merge with the fixture; replace huge masks with a tight circle
    at the ROI center so register() gets a sane footprint.
    """
    out: Dict[str, np.ndarray] = {}
    centers = {"yellow_button": yc, "green_button": gc}
    for bn, mv in button_masks.items():
        if mv is None:
            continue
        m = mv.astype(bool)
        ys, xs = np.where(m)
        if xs.size < 40:
            continue
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        w_box, h_box = x1 - x0 + 1, y1 - y0 + 1
        area = int(m.sum())
        if area <= max_area and w_box <= max_side and h_box <= max_side:
            out[bn] = m
            continue
        cu, cv = centers.get(bn, (int(xs.mean()), int(ys.mean())))
        out[bn] = _circle_mask_uv_depth(H, W, int(cu), int(cv), circle_r_px, depth_m)
    for bn in ("yellow_button", "green_button"):
        if bn in button_masks and bn not in out:
            out[bn] = button_masks[bn]
    return out if out else button_masks


def _try_two_button_circle_split(
    rgb: np.ndarray,
    depth_m: Optional[np.ndarray],
    *,
    W: int,
    H: int,
) -> Dict[str, np.ndarray]:
    """
    Detect two button-like circles on the left/top workspace and return masks.
    This is used as a robust fallback when yellow/green get assigned to the same
    physical blob (common in LiftP where color+depth segmentation can merge).

    Heuristics:
      - run HoughCircles in left/top region
      - build circular masks gated by depth range
      - pick two circles with the largest vertical separation (cy distance)
      - assign: upper circle -> yellow_button, lower circle -> green_button
    """
    import cv2

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (9, 9), 1.5)

    roi = gray.copy()
    roi[:, int(W * 0.65) :] = 0
    roi[int(H * 0.75) :, :] = 0

    circles = cv2.HoughCircles(
        roi,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=120,
        param1=120,
        param2=26,
        minRadius=26,
        maxRadius=95,
    )
    if circles is None:
        return {}

    circles = np.round(circles[0]).astype(int)
    cand: List[Tuple[int, int, int, np.ndarray]] = []  # (cx,cy,r,mask)
    for (cx2, cy2, r2) in circles[:10]:
        if cx2 < 60 or cy2 < 60:
            continue
        if cx2 >= int(W * 0.65) or cy2 >= int(H * 0.75):
            continue
        rr = int(max(22, int(r2 * 0.95)))
        m = _circle_mask_uv_depth(H, W, int(cx2), int(cy2), rr, depth_m)
        if int(m.sum()) < 900:
            continue
        cand.append((int(cx2), int(cy2), int(rr), m.astype(bool)))

    if len(cand) < 2:
        return {}

    # Choose the pair with maximum vertical separation.
    best = None
    best_dy = -1.0
    for i in range(len(cand)):
        for j in range(i + 1, len(cand)):
            dy = abs(float(cand[i][1] - cand[j][1]))
            if dy > best_dy:
                best_dy = dy
                best = (cand[i], cand[j])
    if best is None or best_dy < 60.0:
        return {}

    a, b = best
    # Upper circle = smaller y
    upper = a if a[1] < b[1] else b
    lower = b if a[1] < b[1] else a
    return {"yellow_button": upper[3], "green_button": lower[3]}


def _try_yellow_circle_then_green_color(
    rgb: np.ndarray,
    depth_m: Optional[np.ndarray],
    *,
    W: int,
    H: int,
) -> Dict[str, np.ndarray]:
    """
    More conservative fallback than 2-circle split:
      1) Detect ONE upper circle (yellow button tends to be upper/back).
      2) Use that as yellow_button mask.
      3) Estimate green_button from HSV green in a lower/left region, excluding the yellow mask.
    This handles scenes where HoughCircles finds the yellow button but misses the green button.
    """
    import cv2

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (9, 9), 1.5)
    roi = gray.copy()
    roi[:, int(W * 0.65) :] = 0
    roi[int(H * 0.75) :, :] = 0
    circles = cv2.HoughCircles(
        roi,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=120,
        param1=120,
        param2=26,
        minRadius=26,
        maxRadius=95,
    )
    if circles is None:
        return {}
    circles = np.round(circles[0]).astype(int)
    # Pick a circle whose interior is actually yellow-ish in HSV.
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    best = None
    best_score = -1.0
    for (cx2, cy2, r2) in circles[:10]:
        if cx2 < 60 or cy2 < 60:
            continue
        if cx2 >= int(W * 0.65) or cy2 >= int(H * 0.70):
            continue
        rr = int(max(22, int(r2 * 0.95)))
        m0 = _circle_mask_uv_depth(H, W, int(cx2), int(cy2), rr, depth_m).astype(bool)
        if int(m0.sum()) < 700:
            continue
        hh = hsv[..., 0][m0]
        ss = hsv[..., 1][m0]
        vv = hsv[..., 2][m0]
        ok = (ss > 25) & (vv > 25)
        if ok.sum() < 80:
            continue
        hue = float(np.median(hh[ok]))
        # yellow hue band
        if not (18.0 <= hue <= 45.0):
            continue
        # prefer larger radius and more pixels
        score = float(rr) + 0.0005 * float(m0.sum())
        if score > best_score:
            best_score = score
            best = (int(cx2), int(cy2), int(rr), m0)
    if best is None:
        return {}
    _cx2, _cy2, _rr, yellow = best

    # green: HSV green, lower/left region, exclude yellow neighborhood.
    green = _hsv_mask(rgb, "green_button").astype(bool)
    reg = np.zeros((H, W), dtype=bool)
    reg[int(H * 0.20) : int(H * 0.80), : int(W * 0.55)] = True
    green = green & reg
    k9 = np.ones((9, 9), np.uint8)
    yellow_d = (cv2.dilate(yellow.astype(np.uint8) * 255, k9) > 0)
    green = green & (~yellow_d)
    if depth_m is not None:
        d = np.asarray(depth_m, dtype=np.float64)
        green = green & np.isfinite(d) & (d > 0.20) & (d < 1.20)
        okg, green2 = _select_connected_component(green, d, min_area=500, depth_range_m=(0.20, 1.20), prefer="largest")
        if okg:
            green = green2
    if int(green.sum()) < 700:
        return {"yellow_button": yellow}
    return {"yellow_button": yellow, "green_button": green.astype(bool)}


def _button_snap_up_cam_from_calib_or_args(
    args: argparse.Namespace,
    T_base_cam: Optional[np.ndarray],
) -> np.ndarray:
    """
    Direction in camera frame to align cylinder local +Z with (buttons sit on table).
    If --button_up_axis_auto_from_calib and T_base_cam are set, use R_base_cam @ table_up_base
    (same convention as reports/260424_replay_in_sim.md + track_objects_2d_no_depth.py).
    Otherwise use --button_up_axis_cam (unit vector).
    """
    if int(args.button_up_axis_auto_from_calib) != 0 and T_base_cam is not None:
        bp = [float(x.strip()) for x in str(args.button_table_up_base_xyz).split(",")]
        vb = np.asarray(bp[:3], dtype=np.float64).reshape(3)
        n = float(np.linalg.norm(vb))
        if n > 1e-9:
            vb = vb / n
        else:
            vb = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        R_bc = np.asarray(T_base_cam, dtype=np.float64).reshape(4, 4)[:3, :3]
        up = (R_bc @ vb).reshape(3)
        nu = float(np.linalg.norm(up))
        if nu > 1e-9:
            return (up / nu).astype(np.float64)
    parts = [float(x.strip()) for x in str(args.button_up_axis_cam).split(",")]
    up = np.array(parts[:3], dtype=np.float64).reshape(3)
    nu = float(np.linalg.norm(up))
    if nu > 1e-9:
        return (up / nu).astype(np.float64)
    return np.array([0.0, -1.0, 0.0], dtype=np.float64)


def _registration_pose_sane(
    name: str,
    T: np.ndarray,
    *,
    K: np.ndarray,
    depth_m: Optional[np.ndarray],
    ob_mask: Optional[np.ndarray],
) -> bool:
    """Reject degenerate camera-frame poses (e.g. t=(0,0,0)) and gross depth outliers for buttons."""
    T = np.asarray(T, dtype=np.float64).reshape(4, 4)
    t = T[:3, 3]
    if not np.all(np.isfinite(t)):
        return False
    n = float(np.linalg.norm(t))
    if n < 0.07:
        return False
    z = float(t[2])
    if z < 0.26 or z > 0.92:
        return False
    if "button" in name and depth_m is not None and ob_mask is not None:
        c = _mask_centroid_cam(K, ob_mask.astype(bool), np.asarray(depth_m, dtype=np.float64))
        if np.all(np.isfinite(c)):
            if float(np.linalg.norm(c - t)) > 0.22:
                return False
    return True


def _snap_pose_align_local_axis_to_target(
    T: np.ndarray,
    *,
    local_axis: np.ndarray,
    target_axis_cam: np.ndarray,
) -> np.ndarray:
    """
    Adjust rotation only: align mesh local_axis (unit) in camera frame to target_axis_cam (unit).
    Cylinder mesh uses local +Z as symmetry axis (see generate_namiko_primitive_meshes.py).
    """
    T = np.asarray(T, dtype=np.float64).copy().reshape(4, 4)
    R = T[:3, :3]
    la = np.asarray(local_axis, dtype=np.float64).reshape(3)
    la = la / (np.linalg.norm(la) + 1e-12)
    u = R @ la
    nu = np.linalg.norm(u)
    if nu < 1e-12:
        return T
    u = u / nu
    v = np.asarray(target_axis_cam, dtype=np.float64).reshape(3)
    v = v / (np.linalg.norm(v) + 1e-12)
    if float(np.dot(u, v)) < 0.0:
        v = -v
    cross = np.cross(u, v)
    sin_t = float(np.linalg.norm(cross))
    c = float(np.clip(np.dot(u, v), -1.0, 1.0))
    if sin_t < 1e-10 and c > 0.999:
        return T
    if sin_t < 1e-10 and c < -0.999:
        # 180°: pick any axis perpendicular to u
        tmp = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(np.dot(u, tmp))) > 0.9:
            tmp = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        w = np.cross(u, tmp)
        w = w / (np.linalg.norm(w) + 1e-12)
        ang = math.pi
    else:
        w = cross / sin_t
        ang = math.atan2(sin_t, c)
    from scipy.spatial.transform import Rotation as Rsci

    Rdelta = Rsci.from_rotvec(w * ang).as_matrix()
    T[:3, :3] = Rdelta @ R
    return T


def _button_uprightify_pose_cam_keep_yaw(
    T_cam_obj: np.ndarray,
    *,
    T_base_cam: np.ndarray,
    up_base: np.ndarray = np.array([0.0, 0.0, 1.0], dtype=np.float64),
) -> np.ndarray:
    """
    Enforce "upright" button orientation in robot_base (table normal is +up_base),
    while preserving the in-plane yaw (around up_base). Returned pose is still in camera frame.

    This is more robust than relying on the mesh's local symmetry axis definition.
    """
    T_cam_obj = np.asarray(T_cam_obj, dtype=np.float64).copy().reshape(4, 4)
    T_base_cam = np.asarray(T_base_cam, dtype=np.float64).reshape(4, 4)
    R_bc = T_base_cam[:3, :3]
    R_cb = R_bc.T
    R_co = T_cam_obj[:3, :3]
    R_bo = R_bc @ R_co

    up = np.asarray(up_base, dtype=np.float64).reshape(3)
    up_n = float(np.linalg.norm(up))
    if up_n < 1e-12:
        up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        up = up / up_n

    # Estimate yaw by projecting object x-axis onto the table plane (orthogonal to up).
    x = R_bo[:, 0].reshape(3)
    x = x - up * float(np.dot(up, x))
    nx = float(np.linalg.norm(x))
    if nx < 1e-10:
        # Degenerate; fall back to base x-axis projected to plane.
        x = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        x = x - up * float(np.dot(up, x))
        nx = float(np.linalg.norm(x))
    x = x / (nx + 1e-12)
    y = np.cross(up, x)
    ny = float(np.linalg.norm(y))
    if ny < 1e-10:
        return T_cam_obj
    y = y / ny

    R_bo_upright = np.stack([x, y, up], axis=1)
    T_cam_obj[:3, :3] = (R_cb @ R_bo_upright).astype(np.float64)
    return T_cam_obj


def _disjointify_two_button_masks(
    yellow: np.ndarray,
    green: np.ndarray,
    *,
    yellow_center_uv: Tuple[int, int],
    green_center_uv: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Make yellow/green masks strictly disjoint by assigning overlap pixels to the nearer
    ROI center (in pixel space). This prevents degenerate 'same pixels' -> overlapping bboxes.
    """
    y = np.asarray(yellow, dtype=bool).copy()
    g = np.asarray(green, dtype=bool).copy()
    ov = y & g
    if int(ov.sum()) == 0:
        return y, g
    H, W = y.shape[:2]
    yu, yv = yellow_center_uv
    gu, gv = green_center_uv
    yy, xx = np.where(ov)
    # squared distance to each ROI center
    dy = (yy.astype(np.int32) - int(yv)).astype(np.int64)
    dx = (xx.astype(np.int32) - int(yu)).astype(np.int64)
    d2y = dy * dy + dx * dx
    dg = (yy.astype(np.int32) - int(gv)).astype(np.int64)
    dgx = (xx.astype(np.int32) - int(gu)).astype(np.int64)
    d2g = dg * dg + dgx * dgx
    to_y = d2y <= d2g
    # Clear overlap first
    y[ov] = False
    g[ov] = False
    # Assign
    y[yy[to_y], xx[to_y]] = True
    g[yy[~to_y], xx[~to_y]] = True
    # Safety: keep within bounds and boolean
    y = y.reshape(H, W).astype(bool)
    g = g.reshape(H, W).astype(bool)
    return y, g


def _quat_xyzw_from_T(T: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation as R

    q = R.from_matrix(T[:3, :3]).as_quat()  # xyzw
    return q.astype(np.float32)


def _write_vis(debug_dir: Path, frame_idx: int, rgb: np.ndarray, masks: Dict[str, np.ndarray]) -> None:
    import cv2

    out = debug_dir / "mask_debug"
    out.mkdir(parents=True, exist_ok=True)
    vis = rgb.copy()
    colors = {
        "red_block": (255, 0, 0),
        "blue_block": (0, 0, 255),
        "pink_block": (255, 0, 255),
        "yellow_button": (255, 255, 0),
        "green_button": (0, 255, 0),
    }
    for name, m in masks.items():
        if m is None:
            continue
        col = np.array(colors.get(name, (255, 255, 255)), dtype=np.uint8).reshape(1, 1, 3)
        overlay = np.where(m[..., None], col, vis)
        vis = (0.65 * vis + 0.35 * overlay).astype(np.uint8)
    cv2.imwrite(str(out / f"frame_{frame_idx:06d}.png"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rgb_dir", type=str, required=True)
    ap.add_argument("--depth_dir", type=str, default="", help="Optional; if omitted, use RGB-only pseudo-depth fallback")
    ap.add_argument("--camera_info_json", type=str, required=True)
    ap.add_argument("--meshes_dir", type=str, required=True, help="Directory containing <object_name>.obj files")
    ap.add_argument(
        "--objects",
        nargs="+",
        choices=_OBJECTS,
        default=_OBJECTS,
        help="Objects to register and track (default: all configured objects)",
    )
    ap.add_argument(
        "--block_workspace_roi",
        type=str,
        default="0.0,0.10,0.72,1.0",
        help="Normalized block-mask ROI as x0,y0,x1,y1 (default matches the legacy cam_left view)",
    )
    ap.add_argument("--out_csv", type=str, required=True)
    ap.add_argument("--debug_dir", type=str, default="")
    ap.add_argument("--depth_scale", type=float, default=0.001, help="Convert uint16 depth to meters (default: mm->m)")
    ap.add_argument("--est_refine_iter", type=int, default=5)
    ap.add_argument("--track_refine_iter", type=int, default=2)
    ap.add_argument("--max_frames", type=int, default=-1)
    ap.add_argument("--init_frame_index", type=int, default=0, help="Use this frame index as the initial registration frame (default: 0)")
    ap.add_argument("--calib_base_cam", type=str, default="", help="easy_handeye calib YAML (base->cam optical) for expected button XY gating")
    ap.add_argument("--yellow_uv", type=str, default="", help="Optional pixel center for yellow_button as 'u,v' on the init frame (--init_frame_index)")
    ap.add_argument("--green_uv", type=str, default="", help="Optional pixel center for green_button as 'u,v' on the init frame (--init_frame_index)")
    ap.add_argument(
        "--button_radius_px",
        type=int,
        default=40,
        help="Radius (pixels) for explicit --yellow_uv/--green_uv circular mask and register retry",
    )
    ap.add_argument(
        "--button_roi_yellow_uv",
        type=str,
        default="440,250",
        help="Search ROI center (u,v) for yellow_button; can be rough prior, e.g. 440,250",
    )
    ap.add_argument(
        "--button_roi_green_uv",
        type=str,
        default="300,325",
        help="Search ROI center (u,v) for green_button; can be rough prior, e.g. 300,325",
    )
    ap.add_argument(
        "--button_roi_half_u_px",
        type=int,
        default=80,
        help="ROI half-width in u (pixels); use 80 for strong location prior",
    )
    ap.add_argument(
        "--button_roi_half_v_px",
        type=int,
        default=80,
        help="ROI half-height in v (pixels); use 80 for strong location prior",
    )
    ap.add_argument(
        "--button_fallback_to_priors",
        type=int,
        default=1,
        help="If 1, when button masks are missing/too small at init frame, fall back to circular masks at ROI centers.",
    )
    ap.add_argument(
        "--button_snap_axis_up",
        type=int,
        default=1,
        help="If 1, after register snap rotation so cylinder +Z aligns with table-up (see --button_up_axis_* )",
    )
    ap.add_argument(
        "--button_up_axis_cam",
        type=str,
        default="0,-1,0",
        help="Manual cylinder +Z target direction in camera frame when calib auto is off or unavailable",
    )
    ap.add_argument(
        "--button_up_axis_auto_from_calib",
        type=int,
        default=1,
        help="If 1 and --calib_base_cam loads, snap axis to R*(--button_table_up_base_xyz) in camera frame (table normal)",
    )
    ap.add_argument(
        "--button_table_up_base_xyz",
        type=str,
        default="0,0,1",
        help="Unit-ish vector in robot_base for 'up' / table normal (used when --button_up_axis_auto_from_calib=1)",
    )
    ap.add_argument(
        "--button_enforce_upright_in_base",
        type=int,
        default=1,
        help="If 1 and --calib_base_cam loads, override button roll/pitch so it is always upright in robot_base (keeps yaw)",
    )
    ap.add_argument(
        "--rgb_mask_preprocess",
        type=str,
        default="auto",
        choices=("auto", "none", "clahe", "gamma", "clahe_gamma"),
        help="Preprocess RGB before HSV mask extraction. Applied only when depth is missing (RGB-only).",
    )
    ap.add_argument(
        "--rgb_mask_gamma",
        type=float,
        default=1.25,
        help="Gamma used when --rgb_mask_preprocess includes 'gamma' (ignored for 'auto').",
    )
    args = ap.parse_args()
    selected_objects = tuple(dict.fromkeys(args.objects))
    try:
        roi_values = tuple(float(part.strip()) for part in str(args.block_workspace_roi).split(","))
    except ValueError as exc:
        raise SystemExit("--block_workspace_roi must be x0,y0,x1,y1 with values in [0,1]") from exc
    if (
        len(roi_values) != 4
        or any(value < 0.0 or value > 1.0 for value in roi_values)
        or roi_values[0] >= roi_values[2]
        or roi_values[1] >= roi_values[3]
    ):
        raise SystemExit("--block_workspace_roi must be valid normalized bounds x0,y0,x1,y1")
    block_workspace_roi = (roi_values[0], roi_values[1], roi_values[2], roi_values[3])

    rgb_dir = Path(args.rgb_dir).resolve()
    depth_dir = Path(args.depth_dir).resolve() if str(args.depth_dir).strip() else None
    K = _load_K(Path(args.camera_info_json).resolve())
    meshes_dir = Path(args.meshes_dir).resolve()
    out_csv = Path(args.out_csv).resolve()
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    rgb_frames = _sorted_frames(rgb_dir)
    if depth_dir is not None:
        depth_frames = _sorted_frames(depth_dir)
        n = min(len(rgb_frames), len(depth_frames))
    else:
        depth_frames = []
        n = len(rgb_frames)
    if int(args.max_frames) > 0:
        n = min(n, int(args.max_frames))
    rgb_frames = rgb_frames[:n]
    if depth_frames:
        depth_frames = depth_frames[:n]
    print(f"frames: rgb={len(rgb_frames)} depth={(len(depth_frames) if depth_frames else 0)} -> using n={n}")

    init_idx = int(args.init_frame_index)
    if init_idx < 0 or init_idx >= n:
        raise SystemExit(f"--init_frame_index must be in [0,{n-1}], got {init_idx}")

    debug_dir = Path(args.debug_dir).resolve() if str(args.debug_dir).strip() else None
    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)

    # Initialize per-object estimators
    scorer = ScorePredictor()
    refiner = PoseRefinePredictor()
    glctx = dr.RasterizeCudaContext()

    estimators: Dict[str, FoundationPose] = {}
    to_origin_by_obj: Dict[str, np.ndarray] = {}
    bbox_by_obj: Dict[str, np.ndarray] = {}

    for name in selected_objects:
        mesh_path = meshes_dir / f"{name}.obj"
        if not mesh_path.exists():
            raise FileNotFoundError(str(mesh_path))
        mesh = trimesh.load(str(mesh_path))
        to_origin, extents = trimesh.bounds.oriented_bounds(mesh)
        bbox = np.stack([-extents / 2, extents / 2], axis=0).reshape(2, 3)
        est = FoundationPose(
            model_pts=np.asarray(mesh.vertices, dtype=np.float64),
            model_normals=np.asarray(mesh.vertex_normals, dtype=np.float64),
            mesh=mesh,
            scorer=scorer,
            refiner=refiner,
            debug_dir=str(debug_dir) if debug_dir is not None else "",
            debug=0,
            glctx=glctx,
        )
        estimators[name] = est
        to_origin_by_obj[name] = to_origin
        bbox_by_obj[name] = bbox

    # Register on init_idx using color (+ depth) masks, then track subsequent frames.
    registered = {name: False for name in selected_objects}
    last_pose: Dict[str, np.ndarray] = {}

    T_base_cam = None
    if str(args.calib_base_cam).strip():
        calib_path = Path(args.calib_base_cam).resolve()
        if calib_path.exists():
            T_base_cam = _load_easy_handeye_T_base_cam(calib_path)

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame_idx", "object_name", "px", "py", "pz", "qx", "qy", "qz", "qw", "valid"])

        for i in range(n):
            rgb = _read_rgb(rgb_frames[i])
            depth = _read_depth_u16(depth_frames[i], float(args.depth_scale)) if depth_frames else None
            rgb_for_masks = _preprocess_rgb_for_masks(
                rgb,
                mode=str(args.rgb_mask_preprocess) if depth is None else "none",
                gamma=float(args.rgb_mask_gamma),
            )

            masks: Dict[str, np.ndarray] = {}
            button_masks = {}
            roi_by_button: Dict[str, np.ndarray] = {}
            # Button init masks must be built on the same frame as registration (init_idx), not frame_000000.
            if i == init_idx:
                H, W = rgb.shape[:2]
                yc = _parse_uv_int(str(args.button_roi_yellow_uv)) or (439, 228)
                gc = _parse_uv_int(str(args.button_roi_green_uv)) or (307, 299)
                hu, hv = int(args.button_roi_half_u_px), int(args.button_roi_half_v_px)
                roi_by_button["yellow_button"] = _rect_roi_mask(H, W, yc[0], yc[1], hu, hv)
                roi_by_button["green_button"] = _rect_roi_mask(H, W, gc[0], gc[1], hu, hv)

                if depth is not None:
                    button_masks = _button_masks_from_depth(rgb, depth)
                # If user provides explicit pixel centers, override button masks deterministically.
                import cv2

                def _parse_uv(s: str):
                    s = s.strip()
                    if not s:
                        return None
                    parts = [p.strip() for p in s.split(",")]
                    if len(parts) != 2:
                        return None
                    return int(float(parts[0])), int(float(parts[1]))

                yuv = _parse_uv(str(args.yellow_uv))
                guv = _parse_uv(str(args.green_uv))
                if yuv is not None or guv is not None:
                    H, W = rgb.shape[:2]
                    rr = int(max(5, int(args.button_radius_px)))

                    def _circle_mask(uv):
                        u, v = int(uv[0]), int(uv[1])
                        u = int(np.clip(u, 0, W - 1))
                        v = int(np.clip(v, 0, H - 1))
                        mm = np.zeros((H, W), dtype=np.uint8)
                        cv2.circle(mm, (u, v), rr, 255, -1)
                        m = mm > 0
                        if depth is not None:
                            d = np.asarray(depth)
                            m = m & np.isfinite(d) & (d > 0.20) & (d < 1.20)
                            # Keep only the closest band (top surface) inside circle.
                            dd = d[m]
                            if dd.size > 50:
                                th = float(np.quantile(dd, 0.35))
                                m = m & (d <= th)
                        # Clean up
                        m = cv2.morphologyEx(m.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)) > 0
                        m = cv2.morphologyEx(m.astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0
                        return m.astype(bool)

                    if yuv is not None:
                        button_masks["yellow_button"] = _circle_mask(yuv)
                    if guv is not None:
                        button_masks["green_button"] = _circle_mask(guv)

                # Restrict button init masks to per-color pixel ROIs (reduces background confusions),
                # but LiftP/LiftH tasks may place buttons far from LiftB defaults. If ROI clipping
                # would erase the mask, keep the unclipped mask.
                button_masks_raw = {k: (v.astype(bool) if v is not None else None) for k, v in button_masks.items()}
                for bn in ("yellow_button", "green_button"):
                    if bn in button_masks and button_masks[bn] is not None:
                        clipped = button_masks[bn].astype(bool) & roi_by_button[bn]
                        # If clipping makes it too small, fallback to the raw mask.
                        if int(clipped.sum()) >= 400:
                            button_masks[bn] = clipped
                        else:
                            button_masks[bn] = button_masks_raw.get(bn)
                # Huge masks (merged bump / wrong Hough circle) blow up ICP → t≈0 or z≫table; tighten first.
                if depth is not None and button_masks:
                    button_masks = _clamp_oversized_button_masks(
                        button_masks,
                        yc=yc,
                        gc=gc,
                        H=H,
                        W=W,
                        depth_m=depth,
                    )

                # If we still miss a button (common in LiftP where the buttons are far from
                # the LiftB ROI defaults), fall back to HSV color masks in the whole image.
                # Make yellow/green mutually exclusive by subtracting a dilation of the other.
                # IMPORTANT: restrict the search region to the left/top workspace area to avoid
                # the Franka base green LED being detected as the green button.
                try:
                    import cv2

                    my = _hsv_mask(rgb_for_masks, "yellow_button")
                    mg = _hsv_mask(rgb_for_masks, "green_button")
                    # workspace region (left 60%, top 75%)
                    reg = np.zeros((H, W), dtype=bool)
                    reg[: int(H * 0.75), : int(W * 0.60)] = True
                    # Additional spatial priors: in this camera/layout, the yellow button is
                    # typically further left than the green button.
                    reg_y = reg.copy()
                    reg_y[:, int(W * 0.35) :] = False  # keep left-most area
                    reg_g = reg.copy()
                    reg_g[:, : int(W * 0.18)] = False  # avoid far-left yellow region
                    my = my & reg_y
                    mg = mg & reg_g
                    k9 = np.ones((9, 9), np.uint8)
                    my = my & (~(cv2.dilate(mg.astype(np.uint8) * 255, k9) > 0))
                    mg = mg & (~(cv2.dilate(my.astype(np.uint8) * 255, k9) > 0))
                    def _pick_by_centroid_y(m: np.ndarray, *, prefer: str) -> np.ndarray:
                        """Pick connected component by centroid y (prefer='max' or 'min')."""
                        mm = (m.astype(np.uint8) * 255)
                        n, labels, stats, cent = cv2.connectedComponentsWithStats(mm, connectivity=8)
                        if n <= 1:
                            return m.astype(bool)
                        best_i = -1
                        best_y = None
                        for i2 in range(1, n):
                            area = int(stats[i2, cv2.CC_STAT_AREA])
                            if area < 500:
                                continue
                            cy = float(cent[i2][1])
                            if best_y is None:
                                best_y = cy
                                best_i = i2
                                continue
                            if prefer == "max":
                                if cy > best_y:
                                    best_y = cy
                                    best_i = i2
                            else:
                                if cy < best_y:
                                    best_y = cy
                                    best_i = i2
                        if best_i < 0:
                            return m.astype(bool)
                        return (labels == best_i)

                    if depth is not None:
                        # Depth gate + y-ordering: yellow button sits lower (larger v) than green in this camera.
                        d = np.asarray(depth, dtype=np.float64)
                        my = my & np.isfinite(d) & (d > 0.20) & (d < 1.20)
                        mg = mg & np.isfinite(d) & (d > 0.20) & (d < 1.20)
                        my = _pick_by_centroid_y(my, prefer="max")
                        mg = _pick_by_centroid_y(mg, prefer="min")
                    # If an existing button mask is obviously on the wrong side, override it.
                    def _centroid_x(m: object) -> float | None:
                        if m is None:
                            return None
                        ys2, xs2 = np.where(np.asarray(m, dtype=bool))
                        if xs2.size < 50:
                            return None
                        return float(xs2.mean())

                    cx_y = _centroid_x(button_masks.get("yellow_button"))
                    cx_g = _centroid_x(button_masks.get("green_button"))
                    if debug_dir is not None:
                        print(f"[button-hsv-fallback] cx_yellow={cx_y} cx_green={cx_g} W={W}")
                    # yellow should be in the far-left area; if it is too far right, replace.
                    if cx_y is not None and cx_y > float(W * 0.20):
                        if int(np.asarray(my).sum()) >= 400:
                            button_masks["yellow_button"] = my.astype(bool)
                    # green should not be in the far-left yellow area; if it is too far left, replace.
                    if cx_g is not None and cx_g < float(W * 0.22):
                        if int(np.asarray(mg).sum()) >= 400:
                            button_masks["green_button"] = mg.astype(bool)
                    if ("yellow_button" not in button_masks) or (button_masks.get("yellow_button") is None) or (
                        int(np.asarray(button_masks.get("yellow_button")).sum()) < 400  # type: ignore[arg-type]
                    ):
                        if int(np.asarray(my).sum()) >= 400:
                            button_masks["yellow_button"] = my.astype(bool)
                    if ("green_button" not in button_masks) or (button_masks.get("green_button") is None) or (
                        int(np.asarray(button_masks.get("green_button")).sum()) < 400  # type: ignore[arg-type]
                    ):
                        if int(np.asarray(mg).sum()) >= 400:
                            button_masks["green_button"] = mg.astype(bool)
                except Exception:
                    pass

                # If yellow/green ended up too close (likely same physical button), try a
                # circle-based recovery. This is only used when the current estimates are
                # clearly degenerate.
                try:
                    my0 = button_masks.get("yellow_button")
                    mg0 = button_masks.get("green_button")
                    if my0 is not None and mg0 is not None:
                        ys, xs = np.where(np.asarray(my0, dtype=bool))
                        yg, xg = np.where(np.asarray(mg0, dtype=bool))
                        if xs.size > 50 and xg.size > 50:
                            dx = float(xs.mean() - xg.mean())
                            dy = float(ys.mean() - yg.mean())
                            dist = (dx * dx + dy * dy) ** 0.5
                        else:
                            dist = 1e9
                        # Attempt circle recovery when:
                        #  - centroids are too close (likely same blob), OR
                        #  - yellow appears in the lower half while a plausible upper yellow circle exists.
                        split2 = _try_yellow_circle_then_green_color(rgb_for_masks, depth, W=W, H=H)
                        cur_y = float(ys.mean()) if ys.size > 50 else float("inf")
                        if "yellow_button" in split2:
                            ys2, xs2 = np.where(np.asarray(split2["yellow_button"], dtype=bool))
                            rec_y = float(ys2.mean()) if xs2.size > 50 else float("inf")
                        else:
                            rec_y = float("inf")

                        need_recover = (dist < 80.0) or (cur_y > float(H * 0.30) and rec_y < float(H * 0.30))
                        if need_recover:
                            if debug_dir is not None:
                                print(
                                    f"[button-circle-recover] dist_px={dist:.1f} cur_y={cur_y:.1f} rec_y={rec_y:.1f} -> recover"
                                )
                            # Prefer yellow-circle + green-color recovery if it finds both buttons.
                            if "yellow_button" in split2 and "green_button" in split2:
                                if debug_dir is not None:
                                    print("[button-circle-recover] using yellow-circle + green-color recovery")
                                button_masks["yellow_button"] = split2["yellow_button"]
                                button_masks["green_button"] = split2["green_button"]
                            else:
                                split = _try_two_button_circle_split(rgb_for_masks, depth, W=W, H=H)
                                if "yellow_button" in split and "green_button" in split:
                                    if debug_dir is not None:
                                        print("[button-circle-recover] using two-circle split")
                                    button_masks["yellow_button"] = split["yellow_button"]
                                    button_masks["green_button"] = split["green_button"]
                                elif "yellow_button" in split2:
                                    if debug_dir is not None:
                                        print("[button-circle-recover] using yellow-circle recovery")
                                    button_masks["yellow_button"] = split2["yellow_button"]
                                    if "green_button" in split2:
                                        button_masks["green_button"] = split2["green_button"]
                except Exception:
                    pass

                # Final safety: strictly disjointify button masks to prevent overlapping boxes.
                try:
                    myf = button_masks.get("yellow_button")
                    mgf = button_masks.get("green_button")
                    if myf is not None and mgf is not None:
                        y2, g2 = _disjointify_two_button_masks(myf, mgf, yellow_center_uv=yc, green_center_uv=gc)
                        button_masks["yellow_button"] = y2
                        button_masks["green_button"] = g2
                except Exception:
                    pass

                # Hard fallback: if we still cannot get a plausible mask, force a small circular mask
                # at the prior centers (user-provided rough locations). This ensures we at least
                # get a reasonable translation from depth around that area.
                if int(args.button_fallback_to_priors) == 1:
                    rr = int(max(18, min(52, int(args.button_radius_px))))
                    for bn, (u0, v0) in (("yellow_button", yc), ("green_button", gc)):
                        m0 = button_masks.get(bn)
                        if m0 is None or int(np.asarray(m0, dtype=bool).sum()) < 220:
                            button_masks[bn] = _circle_mask_uv_depth(H, W, int(u0), int(v0), rr, depth)
                    # Make sure fallback does not reintroduce overlap.
                    try:
                        myf2 = button_masks.get("yellow_button")
                        mgf2 = button_masks.get("green_button")
                        if myf2 is not None and mgf2 is not None:
                            y2, g2 = _disjointify_two_button_masks(myf2, mgf2, yellow_center_uv=yc, green_center_uv=gc)
                            button_masks["yellow_button"] = y2
                            button_masks["green_button"] = g2
                    except Exception:
                        pass

            # Mutually-exclusive registration masks for red/blue/pink, built only at init.
            block_masks_init = (
                _make_disjoint_block_masks(
                    rgb_for_masks,
                    depth,
                    K,
                    T_base_cam=T_base_cam,
                    workspace_image_roi_xy=block_workspace_roi,
                )
                if i == init_idx and any("block" in name for name in selected_objects)
                else None
            )

            for name in selected_objects:
                if i == init_idx:
                    m = _hsv_mask(rgb_for_masks, name)
                    if "button" in name:
                        if name in button_masks:
                            masks[name] = button_masks[name]
                            continue
                        roi_btn = roi_by_button.get(name)
                        if (T_base_cam is not None) and (depth is not None):
                            # Depth + base-XY prior (meters). User corrected base axes; be robust by trying ±y.
                            # Candidate centers (meters): (42,-24)mm and (54,-12)mm, with y possibly flipped.
                            candidates = [
                                (0.042, -0.024),
                                (0.042, +0.024),
                                (0.054, -0.012),
                                (0.054, +0.012),
                            ]
                            prior = _union_base_xy_priors(
                                depth,
                                K=K,
                                T_base_cam=T_base_cam,
                                expected_candidates_xy_m=candidates,
                                radius_m=0.09,
                                depth_range_m=(0.20, 0.95),
                                top_quantile=0.45,
                            )
                            if roi_btn is not None:
                                # If ROI defaults do not match this task (e.g. LiftP), do not
                                # let a tiny ROI erase the prior region.
                                prior_roi = prior & roi_btn
                                if int(prior_roi.sum()) >= 400:
                                    prior = prior_roi
                            # Use color to split yellow vs green inside the prior region, but fall back to prior.
                            m_col = _hsv_mask(rgb_for_masks, name)
                            if roi_btn is not None:
                                m_col_roi = m_col & roi_btn
                                if int(m_col_roi.sum()) >= 200:
                                    m_col = m_col_roi
                            m = prior & m_col
                            ok, m = _select_connected_component(
                                m if int(m.sum()) > 200 else prior,
                                depth,
                                min_area=250,
                                depth_range_m=(0.20, 0.95),
                                prefer="largest",
                            )
                        else:
                            # Fallback: color+depth heuristic
                            ok, m = True, m
                            if roi_btn is not None:
                                m = m & roi_btn
                    else:
                        # Blocks: use the precomputed disjoint masks so red and
                        # pink cannot collapse to the same connected component.
                        sel = block_masks_init.get(name) if block_masks_init else None
                        if sel is not None and bool(np.asarray(sel).any()):
                            ok, m = True, sel.astype(bool)
                        elif depth is not None:
                            # Conservative fallback: per-color HSV + length prior over multi-component mask.
                            ok, m = _select_component_by_length_prior_v2(
                                m,
                                depth,
                                K,
                                expected_len_m=float(_OBJ_SIZE_M.get(name, 0.08)),
                                min_area=1200,
                                depth_range_m=(0.20, 1.10),
                            )
                        else:
                            ok = True
                    masks[name] = m if ok else None
                else:
                    # For RGB-only fallback, keep using color masks each frame (tracking needs some depth structure).
                    masks[name] = _hsv_mask(rgb_for_masks, name) if depth is None else None

            # Disjoint masks already enforce red≠pink; the historical swap-by-length is
            # left disabled to avoid swapping carefully-built masks back together.

            if debug_dir is not None and i == init_idx:
                _write_vis(debug_dir, i, rgb, masks)

            # Buffer init-frame writes so we can validate inter-block separation
            # in 3D after all registrations complete; non-init frames flush
            # immediately as before.
            pending_rows: List[List[object]] = []

            for name in selected_objects:
                est = estimators[name]
                valid = True
                pose = None
                try:
                    if not registered[name]:
                        # Only register on the initial frame; before that we emit invalid.
                        if i != init_idx:
                            valid = False
                            pose = None
                        else:
                            m = masks.get(name)
                            if m is None:
                                valid = False
                                pose = None
                            else:
                                depth_in = depth
                                if depth_in is None:
                                    depth_in = _pseudo_depth_from_mask(K, m.astype(bool), name)
                                H2, W2 = int(rgb.shape[0]), int(rgb.shape[1])
                                m_reg = m.astype(bool)
                                max_attempts = 2 if ("button" in name and depth_in is not None) else 1
                                pose_out: Optional[np.ndarray] = None
                                for attempt in range(max_attempts):
                                    pose_t = est.register(
                                        K=K,
                                        rgb=rgb,
                                        depth=depth_in,
                                        ob_mask=m_reg.astype(bool),
                                        iteration=int(args.est_refine_iter),
                                    )
                                    pose_np = np.asarray(pose_t, dtype=np.float64).reshape(4, 4)
                                    # Cylinder mesh: symmetry axis is local +Z; snap so it aligns with table-up in camera frame.
                                    if "button" in name and int(args.button_snap_axis_up) == 1:
                                        up = _button_snap_up_cam_from_calib_or_args(args, T_base_cam)
                                        pose_np = _snap_pose_align_local_axis_to_target(
                                            pose_np,
                                            local_axis=np.array([0.0, 0.0, 1.0], dtype=np.float64),
                                            target_axis_cam=up,
                                        )
                                        import torch

                                        mc = np.asarray(est.model_center, dtype=np.float64).reshape(3)
                                        Minv = np.eye(4, dtype=np.float64)
                                        Minv[:3, 3] = mc
                                        P_int = pose_np @ Minv
                                        est.pose_last = torch.as_tensor(P_int, dtype=torch.float32, device="cuda")
                                    if (
                                        "button" in name
                                        and int(args.button_enforce_upright_in_base) == 1
                                        and T_base_cam is not None
                                    ):
                                        # Make button always upright in robot_base; this improves 3D bbox visualization
                                        # and reduces diagonal-looking poses due to rotation ambiguity.
                                        pose_np = _button_uprightify_pose_cam_keep_yaw(pose_np, T_base_cam=T_base_cam)

                                    # If the registered button is far from its pixel prior, it likely snapped onto a block.
                                    # In that case, override translation using the depth around the prior center.
                                    if "button" in name and depth_in is not None:
                                        try:
                                            prior_uv = (yc if name == "yellow_button" else gc)
                                            u_hat, v_hat = _project_cam_xyz_to_uv(K, pose_np[:3, 3])
                                            if np.isfinite(u_hat) and np.isfinite(v_hat):
                                                du = float(u_hat - float(prior_uv[0]))
                                                dv = float(v_hat - float(prior_uv[1]))
                                                dist = (du * du + dv * dv) ** 0.5
                                            else:
                                                dist = float("inf")
                                            # Use ROI half-size as the hard tolerance (default: 80px).
                                            tol = float(max(int(args.button_roi_half_u_px), int(args.button_roi_half_v_px)))
                                            if dist > tol:
                                                H2, W2 = int(rgb.shape[0]), int(rgb.shape[1])
                                                rr = int(max(18, min(70, int(args.button_radius_px))))
                                                m_fix = _circle_mask_uv_depth(
                                                    H2, W2, int(prior_uv[0]), int(prior_uv[1]), rr, depth_in
                                                )
                                                c_fix = _mask_centroid_cam(K, m_fix.astype(bool), np.asarray(depth_in, dtype=np.float64))
                                                if np.all(np.isfinite(c_fix)):
                                                    pose_np[:3, 3] = c_fix.astype(np.float64)
                                                    if (
                                                        int(args.button_enforce_upright_in_base) == 1
                                                        and T_base_cam is not None
                                                    ):
                                                        pose_np = _button_uprightify_pose_cam_keep_yaw(
                                                            pose_np, T_base_cam=T_base_cam
                                                        )
                                                    # keep estimator state consistent for subsequent tracking
                                                    import torch

                                                    mc = np.asarray(est.model_center, dtype=np.float64).reshape(3)
                                                    Minv = np.eye(4, dtype=np.float64)
                                                    Minv[:3, 3] = mc
                                                    P_int = pose_np @ Minv
                                                    est.pose_last = torch.as_tensor(P_int, dtype=torch.float32, device="cuda")
                                        except Exception:
                                            pass
                                    dm_chk = depth if depth is not None else None
                                    sane = _registration_pose_sane(
                                        name, pose_np, K=K, depth_m=dm_chk, ob_mask=m_reg
                                    )
                                    if sane and "block" in name:
                                        # Reject blocks whose translation in robot_base is far
                                        # above/below the table surface (catches the failure mode
                                        # where mis-masked register puts the block "in mid-air").
                                        sane = _block_pose_sane_in_base(
                                            name, pose_np, T_base_cam=T_base_cam
                                        )
                                    if sane:
                                        pose_out = pose_np.astype(np.float32)
                                        break
                                    if attempt + 1 < max_attempts and "button" in name and depth_in is not None:
                                        u0, v0 = (yc if name == "yellow_button" else gc)
                                        rr = int(max(22, min(48, int(args.button_radius_px))))
                                        m_reg = _circle_mask_uv_depth(H2, W2, int(u0), int(v0), rr, depth_in)
                                if pose_out is not None:
                                    pose = pose_out
                                    registered[name] = True
                                else:
                                    valid = False
                                    pose = None
                                    registered[name] = False
                    else:
                        depth_in = depth
                        if depth_in is None:
                            m = masks.get(name)
                            if m is None:
                                valid = False
                                pose = None
                            else:
                                depth_in = _pseudo_depth_from_mask(K, m.astype(bool), name)
                        if depth_in is not None:
                            pose = est.track_one(rgb=rgb, depth=depth_in, K=K, iteration=int(args.track_refine_iter))
                    if pose is None:
                        valid = False
                except Exception as e:
                    valid = False
                    print(f"[{name}] frame={i} failed: {type(e).__name__}: {e}")

                if valid and pose is not None:
                    pose_np_out = np.asarray(pose, dtype=np.float64).reshape(4, 4)
                    if (
                        "button" in name
                        and int(args.button_enforce_upright_in_base) == 1
                        and T_base_cam is not None
                    ):
                        # Enforce upright not only at registration, but also after tracking:
                        # tracking can drift in rotation due to symmetry/ambiguity.
                        pose_np_out = _button_uprightify_pose_cam_keep_yaw(pose_np_out, T_base_cam=T_base_cam)
                    last_pose[name] = pose_np_out.astype(np.float32)
                    p = pose_np_out[:3, 3].astype(np.float32)
                    q = _quat_xyzw_from_T(pose_np_out)
                    pending_rows.append(
                        [i, name, float(p[0]), float(p[1]), float(p[2]), float(q[0]), float(q[1]), float(q[2]), float(q[3]), 1]
                    )
                else:
                    # If tracking fails after registering, keep last known pose as invalid=0 to allow downstream logic.
                    if name in last_pose:
                        pose0 = last_pose[name]
                        p = pose0[:3, 3].astype(np.float32)
                        q = _quat_xyzw_from_T(pose0)
                        pending_rows.append(
                            [i, name, float(p[0]), float(p[1]), float(p[2]), float(q[0]), float(q[1]), float(q[2]), float(q[3]), 0]
                        )
                    else:
                        pending_rows.append([i, name, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0])

            # Pairwise inter-block 3D separation check (applies only at the
            # registration frame). If two blocks ended up too close to each
            # other in camera space, drop the lower-priority one so it does
            # not poison subsequent tracking.
            if i == init_idx:
                bad = _enforce_block_separation(last_pose, min_dist_m=0.05)
                if bad:
                    print(f"[init] inter-block conflict: invalidating {bad}")
                for nm in bad:
                    registered[nm] = False
                    last_pose.pop(nm, None)
                    for k_idx in range(len(pending_rows)):
                        if pending_rows[k_idx][1] == nm:
                            pending_rows[k_idx] = [i, nm, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0]

            for row in pending_rows:
                w.writerow(row)

            if (i + 1) % 10 == 0:
                print(f"processed frame {i+1}/{n}")

    print(f"Wrote {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

