import torch
import torch.nn.functional as F


def depth_to_normals(
    depth_map: torch.Tensor,
    fx: float,
    fy: float,
    cx: float | None = None,
    cy: float | None = None,
) -> torch.Tensor:
    """
    Derives pseudo-ground-truth surface normals from a rendered expected depth map
    via spatial finite differences in camera space.
    depth_map: (H, W, 1)
    returns: (H, W, 3) unit normals
    """
    height, width, _ = depth_map.shape
    device = depth_map.device
    if cx is None:
        cx = width * 0.5
    if cy is None:
        cy = height * 0.5

    u = torch.arange(width, device=device, dtype=torch.float32)
    v = torch.arange(height, device=device, dtype=torch.float32)
    grid_u, grid_v = torch.meshgrid(u, v, indexing="xy")

    z = depth_map[..., 0]
    x = ((grid_u - cx) / fx) * z
    y = ((grid_v - cy) / fy) * z
    pts = torch.stack([x, y, z], dim=-1)

    dx = pts[1:-1, 2:, :] - pts[1:-1, :-2, :]
    dy = pts[2:, 1:-1, :] - pts[:-2, 1:-1, :]

    normals = torch.cross(dy, dx, dim=-1)
    normals = F.normalize(normals, dim=-1, eps=1e-6)
    normals = F.pad(normals.permute(2, 0, 1), (1, 1, 1, 1), mode="replicate").permute(1, 2, 0)
    return normals


def compute_geometry_loss(
    rendered_normals: torch.Tensor,
    rendered_depth: torch.Tensor,
    scales: torch.Tensor,
    fx: float,
    fy: float,
    cx: float | None = None,
    cy: float | None = None,
    lambda_normal: float = 0.05,
    lambda_scale: float = 0.01,
) -> dict:
    """
    Combines multi-view depth-normal alignment and minimum-axis surfel flattening.
    """
    depth_normals = depth_to_normals(rendered_depth, fx, fy, cx=cx, cy=cy).detach()
    rendered_normals = F.normalize(rendered_normals, dim=-1, eps=1e-6)
    cos_align = (rendered_normals * depth_normals).sum(dim=-1)
    loss_normal = (1.0 - cos_align).mean()

    min_scales, _ = torch.min(scales, dim=-1)
    loss_scale = min_scales.mean()

    total_geo = lambda_normal * loss_normal + lambda_scale * loss_scale
    return {
        "loss_geo": total_geo,
        "loss_normal": loss_normal.detach(),
        "loss_scale": loss_scale.detach(),
    }
