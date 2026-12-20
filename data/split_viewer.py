import numpy as np
from scipy.spatial.distance import cdist
import json
import argparse
from pathlib import Path

def compute_pose_distance_matrix(c2w_matrices: np.ndarray, rot_weight: float = 0.5) -> np.ndarray:
    """
    Computes pairwise camera distance combining translation baseline and viewing-direction geodesic distance.
    c2w_matrices: (N, 4, 4) camera-to-world transformation matrices.
    """
    positions = c2w_matrices[:, :3, 3]
    forwards = -c2w_matrices[:, :3, 2]  # OpenGL convention (-Z forward)
    forwards = forwards / (np.linalg.norm(forwards, axis=-1, keepdims=True) + 1e-8)

    # Normalized Euclidean translation distance
    trans_dist = cdist(positions, positions, metric='euclidean')
    trans_dist /= (np.max(trans_dist) + 1e-8)

    # Angular viewing direction distance [0, 1]
    cos_sim = np.clip(forwards @ forwards.T, -1.0, 1.0)
    rot_dist = np.arccos(cos_sim) / np.pi

    return (1.0 - rot_weight) * trans_dist + rot_weight * rot_dist

def farthest_point_sampling_split(c2w_matrices: np.ndarray, n_train: int, min_test_dist: float = 0.15):
    """
    Selects well-distributed training views via Farthest Point Sampling (FPS) and ensures
    test views maintain a minimum spatial/angular separation to avoid data leakage.
    """
    N = len(c2w_matrices)
    dist_matrix = compute_pose_distance_matrix(c2w_matrices)

    # Greedy Farthest Point Sampling for training views
    train_indices = [0]
    min_dists_to_train = dist_matrix[0].copy()

    for _ in range(1, min(n_train, N)):
        next_idx = int(np.argmax(min_dists_to_train))
        train_indices.append(next_idx)
        min_dists_to_train = np.minimum(min_dists_to_train, dist_matrix[next_idx])

    # Filter test views to strictly exclude frames overlapping too closely with train views
    candidate_test = [i for i in range(N) if i not in train_indices]
    test_indices = [
        i for i in candidate_test
        if np.min(dist_matrix[i, train_indices]) >= min_test_dist
    ]

    return sorted(train_indices), sorted(test_indices)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate leakage-free 3DGS train/test splits.")
    parser.add_argument("--poses_npy", type=str, required=True, help="Path to (N, 4, 4) c2w poses.npy")
    parser.add_argument("--n_train", type=int, default=24, help="Number of sparse training views")
    parser.add_argument("--min_dist", type=float, default=0.12, help="Minimum normalized pose distance for test set")
    parser.add_argument("--out_json", type=str, default="split_manifest.json")
    args = parser.parse_args()

    poses = np.load(args.poses_npy)
    train_idx, test_idx = farthest_point_sampling_split(poses, args.n_train, args.min_dist)

    manifest = {
        "protocol": "farthest_point_disjoint",
        "n_train": len(train_idx),
        "n_test": len(test_idx),
        "min_separation_threshold": args.min_dist,
        "train_indices": train_idx,
        "test_indices": test_idx
    }

    Path(args.out_json).write_text(json.dumps(manifest, indent=2))
    print(f"Saved split manifest: {len(train_idx)} train views, {len(test_idx)} leakage-free test views.")
