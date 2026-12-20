import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization

from data.colmap_loader import load_frame_image, load_scene
from data.view_splitter import (
    farthest_point_sampling_split,
    naive_every_nth_split,
    write_split_manifest,
)
from kernels.slang_wrapper import extract_oriented_normals
from losses.geometry_losses import compute_geometry_loss
from utils.config import load_config, merge_cli_overrides


class GaussianModel(torch.nn.Module):
    def __init__(self, init_points: torch.Tensor, init_colors: torch.Tensor):
        super().__init__()
        n_points = init_points.shape[0]
        self.means = torch.nn.Parameter(init_points.clone())
        self.quats = torch.nn.Parameter(
            torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=init_points.device).repeat(n_points, 1)
        )
        self.log_scales = torch.nn.Parameter(torch.full((n_points, 3), -3.0, device=init_points.device))
        self.logit_opacities = torch.nn.Parameter(torch.full((n_points,), -1.0, device=init_points.device))
        init_colors = init_colors.clamp(1e-4, 1.0 - 1e-4)
        self.colors = torch.nn.Parameter(torch.logit(init_colors))

    @property
    def scales(self):
        return torch.exp(self.log_scales)

    @property
    def opacities(self):
        return torch.sigmoid(self.logit_opacities)

    @property
    def normalized_quats(self):
        return F.normalize(self.quats, dim=-1)

    @property
    def rgb(self):
        return torch.sigmoid(self.colors)


def render_rgb_depth(model, viewmat, K, width, height):
    renders, alphas, _ = rasterization(
        means=model.means,
        quats=model.normalized_quats,
        scales=model.scales,
        opacities=model.opacities,
        colors=model.rgb,
        viewmats=viewmat[None],
        Ks=K[None],
        width=width,
        height=height,
        render_mode="RGB+ED",
        packed=True,
    )
    pred_rgb = renders[0, ..., :3]
    pred_depth = renders[0, ..., 3:4]
    return pred_rgb, pred_depth, alphas[0]


def train_step(
    model: GaussianModel,
    optimizer: torch.optim.Optimizer,
    gt_image: torch.Tensor,
    viewmat: torch.Tensor,
    K: torch.Tensor,
    use_slang_geo: bool = True,
    lambda_normal: float = 0.05,
    lambda_scale: float = 0.01,
):
    optimizer.zero_grad()
    height, width, _ = gt_image.shape
    fx, fy = float(K[0, 0].item()), float(K[1, 1].item())
    cx, cy = float(K[0, 2].item()), float(K[1, 2].item())

    c2w = torch.linalg.inv(viewmat)
    cam_pos = c2w[:3, 3].contiguous()

    pred_rgb, pred_depth, _ = render_rgb_depth(model, viewmat, K, width, height)
    loss_rgb = F.l1_loss(pred_rgb, gt_image)
    total_loss = loss_rgb
    metrics = {"loss_rgb": loss_rgb.item()}

    if use_slang_geo:
        gaussian_normals = extract_oriented_normals(
            model.means, model.normalized_quats, model.scales, cam_pos
        )
        normal_renders, _, _ = rasterization(
            means=model.means,
            quats=model.normalized_quats,
            scales=model.scales,
            opacities=model.opacities,
            colors=gaussian_normals,
            viewmats=viewmat[None],
            Ks=K[None],
            width=width,
            height=height,
            render_mode="RGB",
            packed=True,
        )
        pred_normals = normal_renders[0]
        geo_dict = compute_geometry_loss(
            pred_normals,
            pred_depth,
            model.scales,
            fx,
            fy,
            cx=cx,
            cy=cy,
            lambda_normal=lambda_normal,
            lambda_scale=lambda_scale,
        )
        total_loss = total_loss + geo_dict["loss_geo"]
        metrics.update({k: v.item() for k, v in geo_dict.items()})

    total_loss.backward()
    optimizer.step()
    metrics["total_loss"] = total_loss.item()
    return metrics


def _subsample_points(points: np.ndarray, colors: np.ndarray, max_gaussians: int, rng: np.random.Generator):
    if len(points) == 0:
        raise RuntimeError("Scene has no SfM points to initialize Gaussians.")
    if len(points) > max_gaussians:
        choice = rng.choice(len(points), size=max_gaussians, replace=False)
        points = points[choice]
        colors = colors[choice]
    if colors.shape[0] != points.shape[0]:
        colors = np.full((len(points), 3), 0.5, dtype=np.float32)
    return points.astype(np.float32), colors.astype(np.float32)


def build_synthetic_views(n_views: int, height: int, width: int, device: torch.device):
    """Orbiting cameras looking at a colored sphere of Gaussians."""
    frames = []
    radius = 3.0
    fx = fy = 0.9 * width
    K = torch.tensor(
        [[fx, 0.0, width / 2.0], [0.0, fy, height / 2.0], [0.0, 0.0, 1.0]],
        device=device,
        dtype=torch.float32,
    )
    for i in range(n_views):
        theta = 2.0 * np.pi * i / n_views
        elev = 0.25 * np.sin(2.0 * theta)
        cam_pos = torch.tensor(
            [radius * np.cos(theta), elev, radius * np.sin(theta)],
            device=device,
            dtype=torch.float32,
        )
        forward = F.normalize(-cam_pos, dim=0)
        world_up = torch.tensor([0.0, 1.0, 0.0], device=device)
        right = F.normalize(torch.linalg.cross(world_up, forward), dim=0)
        down = torch.linalg.cross(forward, right)
        c2w = torch.eye(4, device=device)
        c2w[:3, 0] = right
        c2w[:3, 1] = down
        c2w[:3, 2] = forward
        c2w[:3, 3] = cam_pos
        viewmat = torch.linalg.inv(c2w)
        frames.append({"viewmat": viewmat, "K": K, "c2w": c2w, "name": f"synth_{i:03d}"})
    return frames


def make_synthetic_problem(n_gaussians: int, n_views: int, height: int, width: int, device: torch.device):
    rng = np.random.default_rng(0)
    dirs = rng.normal(size=(n_gaussians, 3))
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True) + 1e-8
    radii = 0.85 + 0.05 * rng.normal(size=(n_gaussians, 1))
    points = (dirs * radii).astype(np.float32)
    colors = ((dirs + 1.0) * 0.5).astype(np.float32)

    teacher = GaussianModel(
        torch.from_numpy(points).to(device),
        torch.from_numpy(colors).to(device),
    ).to(device)
    teacher.log_scales.data.fill_(-2.6)

    frames = build_synthetic_views(n_views, height, width, device)
    with torch.no_grad():
        for frame in frames:
            rgb, depth, _ = render_rgb_depth(teacher, frame["viewmat"], frame["K"], width, height)
            frame["image"] = rgb.clamp(0.0, 1.0)
            frame["depth"] = depth

    init_points = points + 0.03 * rng.normal(size=points.shape).astype(np.float32)
    init_colors = np.clip(colors + 0.05 * rng.normal(size=colors.shape).astype(np.float32), 0.0, 1.0)
    return frames, init_points, init_colors


def load_training_views(scene, indices, max_side, device):
    views = []
    for idx in indices:
        frame = scene.frames[idx]
        rgb, K, width, height = load_frame_image(frame, max_side=max_side)
        views.append(
            {
                "image": torch.from_numpy(rgb).to(device),
                "depth": None,
                "viewmat": torch.from_numpy(frame.viewmat).to(device),
                "K": torch.from_numpy(K).to(device),
                "c2w": torch.from_numpy(frame.c2w).to(device),
                "name": frame.name,
                "width": width,
                "height": height,
            }
        )
    return views


def parse_args():
    parser = argparse.ArgumentParser(description="Train GeoSlang-3DGS")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--disable_slang_geo", action="store_true")
    parser.add_argument("--split_manifest", type=str, default=None)
    parser.add_argument("--split", choices=["frustum", "naive"], default=None)
    parser.add_argument("--n_train", type=int, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--max_gaussians", type=int, default=None)
    parser.add_argument("--image_max_side", type=int, default=None)
    parser.add_argument("--synthetic", action="store_true", help="Train on the built-in synthetic sphere")
    return parser.parse_args()


def resolve_config(args) -> dict:
    config = {
        "iterations": 200,
        "data_dir": None,
        "split": "frustum",
        "n_train": 8,
        "min_dist": 0.12,
        "min_baseline": 0.0,
        "holdout": 8,
        "use_slang_geo": True,
        "lambda_normal": 0.05,
        "lambda_scale": 0.01,
        "max_gaussians": 8000,
        "image_max_side": 256,
        "output_dir": "outputs/run",
        "synthetic": True,
        "n_synth_views": 16,
        "log_every": 50,
    }
    if args.config:
        config.update(load_config(args.config))
    config = merge_cli_overrides(
        config,
        {
            "data_dir": args.data_dir,
            "iterations": args.iterations,
            "split_manifest": args.split_manifest,
            "split": args.split,
            "n_train": args.n_train,
            "output_dir": args.output_dir,
            "max_gaussians": args.max_gaussians,
            "image_max_side": args.image_max_side,
        },
    )
    if args.disable_slang_geo:
        config["use_slang_geo"] = False
    if args.synthetic:
        config["synthetic"] = True
        config["data_dir"] = None
    elif args.data_dir:
        config["synthetic"] = False
    return config


def select_split(c2w: np.ndarray, config: dict):
    if config.get("split_manifest") and Path(config["split_manifest"]).exists():
        manifest = json.loads(Path(config["split_manifest"]).read_text(encoding="utf-8"))
        return manifest["train_indices"], manifest["test_indices"], manifest

    if config.get("split", "frustum") == "naive":
        train_idx, test_idx = naive_every_nth_split(len(c2w), holdout=int(config.get("holdout", 8)))
        protocol = f"naive_every_{config.get('holdout', 8)}"
    else:
        train_idx, test_idx = farthest_point_sampling_split(
            c2w,
            n_train=int(config.get("n_train", 8)),
            min_test_dist=float(config.get("min_dist", 0.12)),
            min_baseline=float(config.get("min_baseline", 0.0)),
        )
        protocol = "farthest_point_disjoint"
    manifest = {
        "protocol": protocol,
        "n_train": len(train_idx),
        "n_test": len(test_idx),
        "train_indices": train_idx,
        "test_indices": test_idx,
    }
    return train_idx, test_idx, manifest


def main():
    args = parse_args()
    config = resolve_config(args)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU is required for gsplat and Slang kernels.")

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    if config.get("data_dir") and not config.get("synthetic", False):
        scene = load_scene(config["data_dir"])
        c2w = np.stack([frame.c2w for frame in scene.frames], axis=0)
        train_idx, test_idx, manifest = select_split(c2w, config)
        write_split_manifest(
            output_dir / "split_manifest.json",
            manifest["protocol"],
            train_idx,
            test_idx,
            extra={k: v for k, v in manifest.items() if k not in {"protocol", "train_indices", "test_indices", "n_train", "n_test"}},
        )
        train_views = load_training_views(scene, train_idx, config.get("image_max_side"), device)
        rng = np.random.default_rng(0)
        points, colors = _subsample_points(
            scene.points, scene.colors, int(config["max_gaussians"]), rng
        )
        print(
            f"Loaded {scene.source} scene with {len(scene.frames)} views; "
            f"{manifest['protocol']} split {len(train_idx)}/{len(test_idx)}."
        )
    else:
        height = width = int(config.get("image_max_side", 256))
        n_views = int(config.get("n_synth_views", 16))
        frames, points, colors = make_synthetic_problem(
            int(config["max_gaussians"]), n_views, height, width, device
        )
        c2w = torch.stack([frame["c2w"] for frame in frames]).detach().cpu().numpy()
        train_idx, test_idx, manifest = select_split(c2w, config)
        write_split_manifest(output_dir / "split_manifest.json", manifest["protocol"], train_idx, test_idx)
        train_views = [frames[i] for i in train_idx]
        print(f"Synthetic scene: {len(train_idx)} train / {len(test_idx)} test views.")

    model = GaussianModel(
        torch.from_numpy(np.asarray(points)).to(device),
        torch.from_numpy(np.asarray(colors)).to(device),
    ).to(device)

    optimizer = torch.optim.Adam(
        [
            {"params": [model.means], "lr": 1.6e-4},
            {"params": [model.quats], "lr": 1e-3},
            {"params": [model.log_scales], "lr": 5e-3},
            {"params": [model.logit_opacities], "lr": 5e-2},
            {"params": [model.colors], "lr": 2.5e-3},
        ]
    )

    iterations = int(config["iterations"])
    log_every = int(config.get("log_every", 50))
    use_slang_geo = bool(config.get("use_slang_geo", True))

    for step in range(1, iterations + 1):
        view = train_views[(step - 1) % len(train_views)]
        metrics = train_step(
            model,
            optimizer,
            view["image"],
            view["viewmat"],
            view["K"],
            use_slang_geo=use_slang_geo,
            lambda_normal=float(config.get("lambda_normal", 0.05)),
            lambda_scale=float(config.get("lambda_scale", 0.01)),
        )
        if step % log_every == 0 or step == 1:
            print(
                f"[Step {step:04d}/{iterations}] "
                + " | ".join(f"{k}: {v:.4f}" for k, v in metrics.items())
            )

    ckpt = {
        "model": model.state_dict(),
        "config": config,
        "n_gaussians": int(model.means.shape[0]),
        "train_indices": train_idx,
        "test_indices": test_idx,
    }
    torch.save(ckpt, output_dir / "ckpt.pt")
    (output_dir / "train_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Saved checkpoint to {output_dir / 'ckpt.pt'}")


if __name__ == "__main__":
    main()
