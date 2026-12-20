"""Leakage-aware train/test splitting for sparse-view 3DGS evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.colmap_loader import load_scene


def compute_pose_distance_matrix(c2w_matrices: np.ndarray, rot_weight: float = 0.5) -> np.ndarray:
    """Pairwise camera distance from translation baseline and viewing-direction angle."""
    positions = c2w_matrices[:, :3, 3]
    forwards = c2w_matrices[:, :3, 2]  # OpenCV cameras look down +Z
    forwards = forwards / (np.linalg.norm(forwards, axis=-1, keepdims=True) + 1e-8)

    trans_dist = cdist(positions, positions, metric="euclidean")
    trans_scale = np.max(trans_dist) + 1e-8
    trans_dist = trans_dist / trans_scale

    cos_sim = np.clip(forwards @ forwards.T, -1.0, 1.0)
    rot_dist = np.arccos(cos_sim) / np.pi
    return (1.0 - rot_weight) * trans_dist + rot_weight * rot_dist


def frustum_overlap_proxy(
    c2w_a: np.ndarray,
    c2w_b: np.ndarray,
    fov_deg: float = 60.0,
) -> float:
    """Cheap frustum-overlap proxy in [0, 1] from baseline, look-at angle, and FoV."""
    pos_a, pos_b = c2w_a[:3, 3], c2w_b[:3, 3]
    fwd_a = c2w_a[:3, 2] / (np.linalg.norm(c2w_a[:3, 2]) + 1e-8)
    fwd_b = c2w_b[:3, 2] / (np.linalg.norm(c2w_b[:3, 2]) + 1e-8)
    baseline = np.linalg.norm(pos_a - pos_b)
    scene_scale = max(np.linalg.norm(pos_a), np.linalg.norm(pos_b), 1e-3)
    angle = np.arccos(np.clip(np.dot(fwd_a, fwd_b), -1.0, 1.0))
    fov = np.deg2rad(fov_deg)
    angular_overlap = max(0.0, 1.0 - angle / max(fov, 1e-3))
    baseline_term = np.exp(-baseline / (0.35 * scene_scale + 1e-6))
    return float(angular_overlap * baseline_term)


def naive_every_nth_split(n_views: int, holdout: int = 8) -> Tuple[List[int], List[int]]:
    test_indices = [i for i in range(n_views) if i % holdout == 0]
    train_indices = [i for i in range(n_views) if i % holdout != 0]
    return train_indices, test_indices


def farthest_point_sampling_split(
    c2w_matrices: np.ndarray,
    n_train: int,
    min_test_dist: float = 0.15,
    min_baseline: float = 0.0,
) -> Tuple[List[int], List[int]]:
    """Select spread-out training views and keep only spatially separated test views."""
    n_views = len(c2w_matrices)
    dist_matrix = compute_pose_distance_matrix(c2w_matrices)
    positions = c2w_matrices[:, :3, 3]

    train_indices = [0]
    min_dists_to_train = dist_matrix[0].copy()
    for _ in range(1, min(n_train, n_views)):
        next_idx = int(np.argmax(min_dists_to_train))
        train_indices.append(next_idx)
        min_dists_to_train = np.minimum(min_dists_to_train, dist_matrix[next_idx])

    candidate_test = [i for i in range(n_views) if i not in train_indices]
    test_indices = []
    for idx in candidate_test:
        pose_sep = float(np.min(dist_matrix[idx, train_indices]))
        baseline = float(np.min(np.linalg.norm(positions[idx] - positions[train_indices], axis=-1)))
        if pose_sep >= min_test_dist and baseline >= min_baseline:
            test_indices.append(idx)

    if not test_indices and candidate_test:
        # Keep the most isolated remaining views if the threshold is too strict.
        ranked = sorted(
            candidate_test,
            key=lambda i: float(np.min(dist_matrix[i, train_indices])),
            reverse=True,
        )
        test_indices = ranked[: max(1, len(ranked) // 5)]

    return sorted(train_indices), sorted(test_indices)


def mean_train_test_overlap(c2w_matrices: np.ndarray, train_idx: Sequence[int], test_idx: Sequence[int]) -> float:
    if not train_idx or not test_idx:
        return 0.0
    scores = [
        frustum_overlap_proxy(c2w_matrices[t], c2w_matrices[s])
        for t in test_idx
        for s in train_idx
    ]
    return float(np.mean(scores))


def write_split_manifest(
    out_json: str | Path,
    protocol: str,
    train_indices: Iterable[int],
    test_indices: Iterable[int],
    extra: dict | None = None,
) -> Path:
    train_indices = list(train_indices)
    test_indices = list(test_indices)
    manifest = {
        "protocol": protocol,
        "n_train": len(train_indices),
        "n_test": len(test_indices),
        "train_indices": train_indices,
        "test_indices": test_indices,
    }
    if extra:
        manifest.update(extra)
    out_path = Path(out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out_path


def split_scene(
    scene_dir: str | Path,
    protocol: str = "frustum",
    n_train: int = 24,
    min_dist: float = 0.12,
    min_baseline: float = 0.0,
    holdout: int = 8,
) -> dict:
    scene = load_scene(scene_dir)
    c2w = np.stack([frame.c2w for frame in scene.frames], axis=0)
    if protocol == "naive":
        train_idx, test_idx = naive_every_nth_split(len(scene.frames), holdout=holdout)
        protocol_name = f"naive_every_{holdout}"
    else:
        train_idx, test_idx = farthest_point_sampling_split(
            c2w, n_train=n_train, min_test_dist=min_dist, min_baseline=min_baseline
        )
        protocol_name = "farthest_point_disjoint"

    overlap = mean_train_test_overlap(c2w, train_idx, test_idx)
    return {
        "protocol": protocol_name,
        "n_train": len(train_idx),
        "n_test": len(test_idx),
        "min_separation_threshold": min_dist,
        "min_baseline": min_baseline,
        "mean_frustum_overlap_proxy": overlap,
        "train_indices": train_idx,
        "test_indices": test_idx,
        "n_views": len(scene.frames),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate leakage-aware 3DGS train/test splits.")
    parser.add_argument("--scene_dir", type=str, default=None, help="COLMAP or Nerfstudio scene directory")
    parser.add_argument("--poses_npy", type=str, default=None, help="Optional (N, 4, 4) c2w poses.npy")
    parser.add_argument("--protocol", choices=["frustum", "naive"], default="frustum")
    parser.add_argument("--n_train", type=int, default=24)
    parser.add_argument("--min_dist", type=float, default=0.12)
    parser.add_argument("--min_baseline", type=float, default=0.0)
    parser.add_argument("--holdout", type=int, default=8, help="Naive split stride, idx %% holdout == 0")
    parser.add_argument("--out_json", type=str, default="split_manifest.json")
    args = parser.parse_args()

    if args.scene_dir:
        manifest = split_scene(
            args.scene_dir,
            protocol=args.protocol,
            n_train=args.n_train,
            min_dist=args.min_dist,
            min_baseline=args.min_baseline,
            holdout=args.holdout,
        )
    elif args.poses_npy:
        poses = np.load(args.poses_npy)
        if args.protocol == "naive":
            train_idx, test_idx = naive_every_nth_split(len(poses), holdout=args.holdout)
            protocol_name = f"naive_every_{args.holdout}"
        else:
            train_idx, test_idx = farthest_point_sampling_split(
                poses, args.n_train, args.min_dist, args.min_baseline
            )
            protocol_name = "farthest_point_disjoint"
        manifest = {
            "protocol": protocol_name,
            "n_train": len(train_idx),
            "n_test": len(test_idx),
            "min_separation_threshold": args.min_dist,
            "min_baseline": args.min_baseline,
            "mean_frustum_overlap_proxy": mean_train_test_overlap(poses, train_idx, test_idx),
            "train_indices": train_idx,
            "test_indices": test_idx,
        }
    else:
        raise SystemExit("Provide --scene_dir or --poses_npy")

    Path(args.out_json).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"Saved {manifest['protocol']} split: "
        f"{manifest['n_train']} train / {manifest['n_test']} test views "
        f"(mean overlap proxy {manifest['mean_frustum_overlap_proxy']:.3f})"
    )


if __name__ == "__main__":
    main()
