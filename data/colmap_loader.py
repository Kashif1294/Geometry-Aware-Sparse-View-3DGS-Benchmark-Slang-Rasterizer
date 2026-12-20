"""Load COLMAP or Nerfstudio scenes for GeoSlang-3DGS training."""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image


CAMERA_MODEL_PARAMS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}


@dataclass
class Frame:
    name: str
    image_path: Optional[Path]
    width: int
    height: int
    K: np.ndarray  # (3, 3)
    viewmat: np.ndarray  # (4, 4) world-to-camera, OpenCV
    c2w: np.ndarray  # (4, 4) camera-to-world, OpenCV


@dataclass
class Scene:
    frames: List[Frame]
    points: np.ndarray  # (N, 3)
    colors: np.ndarray  # (N, 3) in [0, 1]
    scene_dir: Path
    source: str


def qvec2rotmat(qvec: np.ndarray) -> np.ndarray:
    w, x, y, z = qvec
    return np.array(
        [
            [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
            [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
            [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y],
        ],
        dtype=np.float64,
    )


def _read_bytes(fid, num_bytes: int, fmt: str):
    data = fid.read(num_bytes)
    return struct.unpack("<" + fmt, data)


def _intrinsics_from_params(model: str, params: np.ndarray, width: int, height: int) -> np.ndarray:
    if model == "SIMPLE_PINHOLE" or model.startswith("SIMPLE_RADIAL"):
        fx = fy = float(params[0])
        cx, cy = float(params[1]), float(params[2])
    elif model in {"PINHOLE", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV"}:
        fx, fy, cx, cy = map(float, params[:4])
    elif model in {"RADIAL", "RADIAL_FISHEYE", "FOV"}:
        fx = fy = float(params[0])
        cx, cy = float(params[1]), float(params[2])
    else:
        fx = fy = float(params[0]) if len(params) else 0.5 * max(width, height)
        cx, cy = 0.5 * width, 0.5 * height
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    return K


def _read_cameras_binary(path: Path) -> Dict[int, dict]:
    cameras = {}
    with path.open("rb") as fid:
        n_cams = _read_bytes(fid, 8, "Q")[0]
        for _ in range(n_cams):
            camera_id, model_id, width, height = _read_bytes(fid, 24, "iiQQ")
            model_name, n_params = CAMERA_MODEL_PARAMS[model_id]
            params = np.array(_read_bytes(fid, 8 * n_params, "d" * n_params), dtype=np.float64)
            cameras[camera_id] = {
                "model": model_name,
                "width": int(width),
                "height": int(height),
                "params": params,
            }
    return cameras


def _read_cameras_text(path: Path) -> Dict[int, dict]:
    cameras = {}
    with path.open("r", encoding="utf-8") as fid:
        for line in fid:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            camera_id = int(parts[0])
            cameras[camera_id] = {
                "model": parts[1],
                "width": int(parts[2]),
                "height": int(parts[3]),
                "params": np.array(list(map(float, parts[4:])), dtype=np.float64),
            }
    return cameras


def _read_images_binary(path: Path) -> Dict[int, dict]:
    images = {}
    with path.open("rb") as fid:
        n_images = _read_bytes(fid, 8, "Q")[0]
        for _ in range(n_images):
            props = _read_bytes(fid, 64, "idddddddi")
            image_id = int(props[0])
            qvec = np.array(props[1:5], dtype=np.float64)
            tvec = np.array(props[5:8], dtype=np.float64)
            camera_id = int(props[8])
            name_chars = []
            while True:
                ch = fid.read(1)
                if ch == b"\x00":
                    break
                name_chars.append(ch.decode("utf-8"))
            n_pts = _read_bytes(fid, 8, "Q")[0]
            fid.read(24 * n_pts)
            images[image_id] = {
                "qvec": qvec,
                "tvec": tvec,
                "camera_id": camera_id,
                "name": "".join(name_chars),
            }
    return images


def _read_images_text(path: Path) -> Dict[int, dict]:
    images = {}
    with path.open("r", encoding="utf-8") as fid:
        while True:
            line = fid.readline()
            if not line:
                break
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            image_id = int(parts[0])
            images[image_id] = {
                "qvec": np.array(list(map(float, parts[1:5])), dtype=np.float64),
                "tvec": np.array(list(map(float, parts[5:8])), dtype=np.float64),
                "camera_id": int(parts[8]),
                "name": parts[9],
            }
            fid.readline()  # 2D observations
    return images


def _read_points_binary(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    xyzs, rgbs = [], []
    with path.open("rb") as fid:
        n_points = _read_bytes(fid, 8, "Q")[0]
        for _ in range(n_points):
            props = _read_bytes(fid, 43, "QdddBBBd")
            xyzs.append(props[1:4])
            rgbs.append(props[4:7])
            track_len = _read_bytes(fid, 8, "Q")[0]
            fid.read(8 * track_len)
    if not xyzs:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)
    points = np.asarray(xyzs, dtype=np.float32)
    colors = np.asarray(rgbs, dtype=np.float32) / 255.0
    return points, colors


def _read_points_text(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    xyzs, rgbs = [], []
    with path.open("r", encoding="utf-8") as fid:
        for line in fid:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            xyzs.append(list(map(float, parts[1:4])))
            rgbs.append(list(map(int, parts[4:7])))
    if not xyzs:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)
    return np.asarray(xyzs, dtype=np.float32), np.asarray(rgbs, dtype=np.float32) / 255.0


def _find_sparse_dir(scene_dir: Path) -> Path:
    candidates = [
        scene_dir / "sparse" / "0",
        scene_dir / "sparse",
        scene_dir / "colmap" / "sparse" / "0",
    ]
    for candidate in candidates:
        if (candidate / "cameras.bin").exists() or (candidate / "cameras.txt").exists():
            return candidate
    raise FileNotFoundError(f"No COLMAP sparse model found under {scene_dir}")


def _find_image_dir(scene_dir: Path) -> Path:
    for name in ("images_4", "images_2", "images_8", "images"):
        candidate = scene_dir / name
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(f"No image folder found under {scene_dir}")


def _resolve_image_path(image_dir: Path, name: str) -> Optional[Path]:
    direct = image_dir / name
    if direct.exists():
        return direct
    stem = Path(name).stem
    for ext in (".png", ".jpg", ".jpeg", ".JPG", ".PNG"):
        candidate = image_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    matches = list(image_dir.glob(f"{stem}.*"))
    return matches[0] if matches else None


def load_colmap_scene(scene_dir: str | Path) -> Scene:
    scene_dir = Path(scene_dir)
    sparse_dir = _find_sparse_dir(scene_dir)
    image_dir = _find_image_dir(scene_dir)

    if (sparse_dir / "cameras.bin").exists():
        cameras = _read_cameras_binary(sparse_dir / "cameras.bin")
        images = _read_images_binary(sparse_dir / "images.bin")
        points, colors = _read_points_binary(sparse_dir / "points3D.bin")
    else:
        cameras = _read_cameras_text(sparse_dir / "cameras.txt")
        images = _read_images_text(sparse_dir / "images.txt")
        points, colors = _read_points_text(sparse_dir / "points3D.txt")

    frames: List[Frame] = []
    for image_id in sorted(images):
        image = images[image_id]
        camera = cameras[image["camera_id"]]
        rot = qvec2rotmat(image["qvec"])
        viewmat = np.eye(4, dtype=np.float64)
        viewmat[:3, :3] = rot
        viewmat[:3, 3] = image["tvec"]
        c2w = np.linalg.inv(viewmat)
        K = _intrinsics_from_params(
            camera["model"], camera["params"], camera["width"], camera["height"]
        )
        frames.append(
            Frame(
                name=image["name"],
                image_path=_resolve_image_path(image_dir, image["name"]),
                width=camera["width"],
                height=camera["height"],
                K=K.astype(np.float32),
                viewmat=viewmat.astype(np.float32),
                c2w=c2w.astype(np.float32),
            )
        )

    return Scene(
        frames=frames,
        points=points,
        colors=colors,
        scene_dir=scene_dir,
        source="colmap",
    )


def _opengl_c2w_to_opencv(c2w_gl: np.ndarray) -> np.ndarray:
    convert = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float64)
    return c2w_gl @ convert


def load_nerfstudio_scene(scene_dir: str | Path) -> Scene:
    scene_dir = Path(scene_dir)
    transforms_path = scene_dir / "transforms.json"
    with transforms_path.open("r", encoding="utf-8") as handle:
        meta = json.load(handle)

    width = int(meta.get("w", meta.get("width", 0)))
    height = int(meta.get("h", meta.get("height", 0)))
    fx = float(meta.get("fl_x", meta.get("fx")))
    fy = float(meta.get("fl_y", meta.get("fy", fx)))
    cx = float(meta.get("cx", width * 0.5))
    cy = float(meta.get("cy", height * 0.5))
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)

    frames: List[Frame] = []
    for idx, frame_meta in enumerate(meta["frames"]):
        file_path = Path(frame_meta["file_path"])
        if not file_path.suffix:
            for ext in (".png", ".jpg", ".jpeg"):
                candidate = scene_dir / f"{file_path}{ext}"
                if candidate.exists():
                    file_path = candidate
                    break
        image_path = file_path if file_path.is_absolute() else scene_dir / file_path
        c2w_gl = np.array(frame_meta["transform_matrix"], dtype=np.float64)
        c2w = _opengl_c2w_to_opencv(c2w_gl).astype(np.float32)
        viewmat = np.linalg.inv(c2w).astype(np.float32)
        frames.append(
            Frame(
                name=image_path.name if image_path.name else f"frame_{idx:04d}",
                image_path=image_path if image_path.exists() else None,
                width=width,
                height=height,
                K=K.copy(),
                viewmat=viewmat,
                c2w=c2w,
            )
        )

    points = np.zeros((0, 3), dtype=np.float32)
    colors = np.zeros((0, 3), dtype=np.float32)
    ply_path = scene_dir / "sparse_pc.ply"
    if ply_path.exists():
        points, colors = _try_load_ply_xyzrgb(ply_path)

    return Scene(frames=frames, points=points, colors=colors, scene_dir=scene_dir, source="nerfstudio")


def _try_load_ply_xyzrgb(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    try:
        from plyfile import PlyData
    except ImportError:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)

    ply = PlyData.read(str(path))
    vertex = ply["vertex"]
    points = np.stack([vertex["x"], vertex["y"], vertex["z"]], axis=-1).astype(np.float32)
    if {"red", "green", "blue"}.issubset(vertex.data.dtype.names):
        colors = np.stack([vertex["red"], vertex["green"], vertex["blue"]], axis=-1).astype(np.float32) / 255.0
    else:
        colors = np.full_like(points, 0.5)
    return points, colors


def load_scene(scene_dir: str | Path) -> Scene:
    scene_dir = Path(scene_dir)
    if (scene_dir / "transforms.json").exists():
        return load_nerfstudio_scene(scene_dir)
    return load_colmap_scene(scene_dir)


def load_frame_image(frame: Frame, max_side: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """Return RGB image in [0, 1], scaled K, and resized width/height."""
    if frame.image_path is None or not Path(frame.image_path).exists():
        raise FileNotFoundError(f"Missing image for frame {frame.name}")

    image = Image.open(frame.image_path).convert("RGB")
    width, height = image.size
    K = frame.K.copy()
    scale_x = width / float(frame.width)
    scale_y = height / float(frame.height)
    K[0, :] *= scale_x
    K[1, :] *= scale_y

    if max_side is not None and max(width, height) > max_side:
        scale = max_side / float(max(width, height))
        new_w = max(1, int(round(width * scale)))
        new_h = max(1, int(round(height * scale)))
        image = image.resize((new_w, new_h), Image.BILINEAR)
        K[0, :] *= new_w / float(width)
        K[1, :] *= new_h / float(height)
        width, height = new_w, new_h

    rgb = np.asarray(image, dtype=np.float32) / 255.0
    return rgb, K.astype(np.float32), width, height
