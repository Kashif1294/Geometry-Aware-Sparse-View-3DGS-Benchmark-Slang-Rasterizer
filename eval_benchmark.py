import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from data.colmap_loader import load_scene
from train import (
    GaussianModel,
    load_training_views,
    make_synthetic_problem,
    render_rgb_depth,
    select_split,
)
from utils.config import load_config, merge_cli_overrides
from utils.metrics import depth_mae, psnr, ssim


def _try_lpips(pred: torch.Tensor, target: torch.Tensor):
    try:
        import lpips
    except ImportError:
        return None
    if not hasattr(_try_lpips, "_model"):
        _try_lpips._model = lpips.LPIPS(net="alex").to(pred.device).eval()
    pred_nchw = pred.permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
    target_nchw = target.permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
    with torch.no_grad():
        return float(_try_lpips._model(pred_nchw, target_nchw).item())


def load_model_from_ckpt(ckpt_path: Path, device: torch.device) -> tuple[GaussianModel, dict]:
    payload = torch.load(ckpt_path, map_location=device)
    state = payload["model"]
    n_points = state["means"].shape[0]
    dummy_pts = torch.zeros(n_points, 3, device=device)
    dummy_cols = torch.full((n_points, 3), 0.5, device=device)
    model = GaussianModel(dummy_pts, dummy_cols).to(device)
    model.load_state_dict(state)
    model.eval()
    return model, payload


@torch.no_grad()
def evaluate_views(model: GaussianModel, views: list, save_dir: Path | None = None) -> dict:
    psnrs, ssims, lpips_vals, depth_errs, times = [], [], [], [], []
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)

    for view in views:
        height, width = view["image"].shape[:2]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        pred_rgb, pred_depth, _ = render_rgb_depth(model, view["viewmat"], view["K"], width, height)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)

        pred_rgb = pred_rgb.clamp(0.0, 1.0)
        gt = view["image"]
        psnrs.append(float(psnr(pred_rgb, gt).item()))
        ssims.append(float(ssim(pred_rgb, gt).item()))
        lpips_val = _try_lpips(pred_rgb, gt)
        if lpips_val is not None:
            lpips_vals.append(lpips_val)
        if view.get("depth") is not None:
            depth_errs.append(float(depth_mae(pred_depth, view["depth"]).item()))

        if save_dir is not None:
            from PIL import Image

            rgb_u8 = (pred_rgb.clamp(0, 1).cpu().numpy() * 255.0).astype("uint8")
            Image.fromarray(rgb_u8).save(save_dir / f"{view['name']}.png")

    metrics = {
        "psnr": float(np.mean(psnrs)) if psnrs else None,
        "ssim": float(np.mean(ssims)) if ssims else None,
        "lpips": float(np.mean(lpips_vals)) if lpips_vals else None,
        "depth_mae": float(np.mean(depth_errs)) if depth_errs else None,
        "render_fps": float(1.0 / np.mean(times)) if times else None,
        "n_test": len(views),
    }
    return metrics


def build_eval_views(config: dict, payload: dict, device: torch.device):
    if config.get("data_dir") and not config.get("synthetic", False):
        scene = load_scene(config["data_dir"])
        test_idx = payload.get("test_indices")
        if test_idx is None:
            c2w = np.stack([frame.c2w for frame in scene.frames], axis=0)
            _, test_idx, _ = select_split(c2w, config)
        return load_training_views(scene, test_idx, config.get("image_max_side"), device)

    height = width = int(config.get("image_max_side", 256))
    frames, _, _ = make_synthetic_problem(
        int(payload.get("n_gaussians", config.get("max_gaussians", 8000))),
        int(config.get("n_synth_views", 16)),
        height,
        width,
        device,
    )
    test_idx = payload.get("test_indices")
    if test_idx is None:
        c2w = torch.stack([frame["c2w"] for frame in frames]).detach().cpu().numpy()
        _, test_idx, _ = select_split(c2w, config)
    return [frames[i] for i in test_idx]


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate GeoSlang-3DGS checkpoints")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--save_renders", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU is required for evaluation.")

    ckpt_path = Path(args.ckpt)
    model, payload = load_model_from_ckpt(ckpt_path, device)
    config = dict(payload.get("config", {}))
    if args.config:
        config.update(load_config(args.config))
    config = merge_cli_overrides(config, {"data_dir": args.data_dir, "output_dir": args.output_dir})

    views = build_eval_views(config, payload, device)
    output_dir = Path(config.get("output_dir") or ckpt_path.parent)
    render_dir = output_dir / "eval_renders" if args.save_renders else None
    metrics = evaluate_views(model, views, save_dir=render_dir)
    metrics_path = output_dir / "eval_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(json.dumps(metrics, indent=2))
    print(f"Wrote {metrics_path}")


if __name__ == "__main__":
    main()
