import torch
import torch.nn.functional as F


def depth_to_normals(depth_map: torch.Tensor, fx: float, fy: float) -> torch.Tensor:
    """
    Derives pseudo-ground-truth surface normals from a rendered expected depth map
    via spatial finite differences in camera space.
    depth_map: (H, W, 1)
    returns: (H, W, 3) unit normals
    """
    H, W, _ = depth_map.shape
    device = depth_map.device

    u = torch.arange(W, device=device, dtype=torch.float32) - (W * 0.5)
    v = torch.arange(H, device=device, dtype=torch.float32) - (H * 0.5)
    grid_u, grid_v = torch.meshgrid(u, v, indexing="xy")

    z = depth_map[..., 0]
    x = (grid_u / fx) * z
    y = (grid_v / fy) * z
    pts = torch.stack([x, y, z], dim=-1)  # (H, W, 3)

    # Central finite differences
    dx = pts[1:-1, 2:, :] - pts[1:-1, :-2, :]
    dy = pts[2:, 1:-1, :] - pts[:-2, 1:-1, :]

    normals = torch.cross(dy, dx, dim=-1)
    normals = F.normalize(normals, dim=-1, eps=1e-6)

    # Pad back to (H, W, 3)
    normals = F.pad(normals.permute(2, 0, 1), (1, 1, 1, 1), mode="replicate").permute(1, 2, 0)
    return normals


def compute_geometry_loss(
    rendered_normals: torch.Tensor,
    rendered_depth: torch.Tensor,
    scales: torch.Tensor,
    fx: float,
    fy: float,
    lambda_normal: float = 0.05,
    lambda_scale: float = 0.01,
) -> dict:
    """
    Combines multi-view depth-normal alignment and minimum-axis surfel flattening.
    """
    # 1. Align splatted normals with depth-gradient normals
    depth_normals = depth_to_normals(rendered_depth, fx, fy).detach()
    rendered_normals = F.normalize(rendered_normals, dim=-1, eps=1e-6)
    cos_align = (rendered_normals * depth_normals).sum(dim=-1)
    loss_normal = (1.0 - cos_align).mean()

    # 2. Encourage shortest ellipsoid axis to collapse onto surface (surfel prior)
    min_scales, _ = torch.min(scales, dim=-1)
    loss_scale = min_scales.mean()

    total_geo = lambda_normal * loss_normal + lambda_scale * loss_scale
    return {
        "loss_geo": total_geo,
        "loss_normal": loss_normal.detach(),
        "loss_scale": loss_scale.detach(),
    }
