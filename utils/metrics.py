import torch
import torch.nn.functional as F


def psnr(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """pred/target: (..., H, W, 3) or (..., 3, H, W) in [0, 1]."""
    mse = F.mse_loss(pred, target)
    return -10.0 * torch.log10(mse.clamp_min(eps))


def _gaussian_window(window_size: int, sigma: float, device, dtype) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    kernel_1d = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel_2d = torch.outer(kernel_1d, kernel_1d)
    return kernel_2d


def ssim(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    """Structural similarity for RGB images in [0, 1], channel-last or channel-first."""
    if pred.ndim == 3:
        pred = pred.unsqueeze(0)
        target = target.unsqueeze(0)
    if pred.shape[-1] == 3:
        pred = pred.permute(0, 3, 1, 2)
        target = target.permute(0, 3, 1, 2)

    channel = pred.shape[1]
    window = _gaussian_window(window_size, 1.5, pred.device, pred.dtype)
    window = window.expand(channel, 1, window_size, window_size).contiguous()

    mu_x = F.conv2d(pred, window, padding=window_size // 2, groups=channel)
    mu_y = F.conv2d(target, window, padding=window_size // 2, groups=channel)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x = F.conv2d(pred * pred, window, padding=window_size // 2, groups=channel) - mu_x2
    sigma_y = F.conv2d(target * target, window, padding=window_size // 2, groups=channel) - mu_y2
    sigma_xy = F.conv2d(pred * target, window, padding=window_size // 2, groups=channel) - mu_xy

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    numerator = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    denominator = (mu_x2 + mu_y2 + c1) * (sigma_x + sigma_y + c2)
    return (numerator / denominator.clamp_min(1e-8)).mean()


def depth_mae(pred_depth: torch.Tensor, ref_depth: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    err = (pred_depth - ref_depth).abs()
    if mask is not None:
        err = err[mask]
    return err.mean()
