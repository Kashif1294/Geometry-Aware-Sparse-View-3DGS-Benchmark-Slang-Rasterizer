import argparse
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from gsplat import rasterization

from kernels.slang_wrapper import extract_oriented_normals
from losses.geometry_losses import compute_geometry_loss


class GaussianModel(torch.nn.Module):
    def __init__(self, init_points: torch.Tensor, init_colors: torch.Tensor):
        super().__init__()
        N = init_points.shape[0]
        self.means = torch.nn.Parameter(init_points.clone())
        self.quats = torch.nn.Parameter(
            torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=init_points.device).repeat(N, 1)
        )
        self.log_scales = torch.nn.Parameter(torch.full((N, 3), -3.0, device=init_points.device))
        self.logit_opacities = torch.nn.Parameter(torch.full((N,), -1.0, device=init_points.device))
        self.colors = torch.nn.Parameter(init_colors.clone())  # (N, 3) RGB in [0, 1]

    @property
    def scales(self):
        return torch.exp(self.log_scales)

    @property
    def opacities(self):
        return torch.sigmoid(self.logit_opacities)

    @property
    def normalized_quats(self):
        return F.normalize(self.quats, dim=-1)


def train_step(
    model: GaussianModel,
    optimizer: torch.optim.Optimizer,
    gt_image: torch.Tensor,
    viewmat: torch.Tensor,
    K: torch.Tensor,
    use_slang_geo: bool = True,
):
    optimizer.zero_grad()
    H, W, _ = gt_image.shape
    fx, fy = K[0, 0].item(), K[1, 1].item()

    # Camera world position from world-to-camera matrix
    c2w = torch.linalg.inv(viewmat)
    cam_pos = c2w[:3, 3].contiguous()

    means = model.means
    quats = model.normalized_quats
    scales = model.scales
    opacities = model.opacities

    # 1. Render RGB + Expected Depth via gsplat
    renders, alphas, _ = rasterization(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=torch.sigmoid(model.colors),
        viewmats=viewmat[None],
        Ks=K[None],
        width=W,
        height=H,
        render_mode="RGB+ED",
    )
    pred_rgb = renders[0, ..., :3]
    pred_depth = renders[0, ..., 3:4]

    loss_rgb = F.l1_loss(pred_rgb, gt_image)
    total_loss = loss_rgb
    metrics = {"loss_rgb": loss_rgb.item()}

    # 2. Compute differentiable normals in Slang & render normal map
    if use_slang_geo:
        gaussian_normals = extract_oriented_normals(means, quats, scales, cam_pos)
        normal_renders, _, _ = rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=gaussian_normals,
            viewmats=viewmat[None],
            Ks=K[None],
            width=W,
            height=H,
            render_mode="RGB",
        )
        pred_normals = normal_renders[0]
        geo_dict = compute_geometry_loss(pred_normals, pred_depth, scales, fx, fy)
        total_loss = total_loss + geo_dict["loss_geo"]
        metrics.update({k: v.item() for k, v in geo_dict.items()})

    total_loss.backward()
    optimizer.step()
    metrics["total_loss"] = total_loss.item()
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train GeoSlang-3DGS")
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--disable_slang_geo", action="store_true", help="Run vanilla 3DGS ablation")
    parser.add_argument("--split_manifest", type=str, default=None, help="Path to split_manifest.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU is required for gsplat and Slang kernels.")

    if args.split_manifest and Path(args.split_manifest).exists():
        manifest = json.loads(Path(args.split_manifest).read_text())
        print(f"Loaded {manifest['protocol']} split: {manifest['n_train']} train views.")

    # Synthetic initialization sanity check (replace with COLMAP / dataset loader)
    N = 5000
    init_pts = (torch.rand(N, 3, device=device) - 0.5) * 2.0
    init_cols = torch.zeros(N, 3, device=device)
    model = GaussianModel(init_pts, init_cols).to(device)

    optimizer = torch.optim.Adam([
        {"params": [model.means], "lr": 1.6e-4},
        {"params": [model.quats], "lr": 1e-3},
        {"params": [model.log_scales], "lr": 5e-3},
        {"params": [model.logit_opacities], "lr": 5e-2},
        {"params": [model.colors], "lr": 2.5e-3},
    ])

    H, W = 256, 256
    K = torch.tensor([[200.0, 0.0, W / 2], [0.0, 200.0, H / 2], [0.0, 0.0, 1.0]], device=device)
    viewmat = torch.eye(4, device=device)
    viewmat[2, 3] = 3.0
    gt_image = torch.rand(H, W, 3, device=device)

    for step in range(1, args.iterations + 1):
        metrics = train_step(
            model, optimizer, gt_image, viewmat, K, use_slang_geo=not args.disable_slang_geo
        )
        if step % 100 == 0 or step == 1:
            print(f"[Step {step:04d}/{args.iterations}] " + " | ".join(f"{k}: {v:.4f}" for k, v in metrics.items()))


if __name__ == "__main__":
    main()
