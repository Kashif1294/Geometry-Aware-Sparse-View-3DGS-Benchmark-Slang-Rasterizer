# GeoSlang-3DGS: Leakage-Free Sparse-View Evaluation & Differentiable Slang Geometry Kernels

[![PyTorch](https://shields.io)](https://pytorch.org)
[![Slang](https://shields.io)](https://shader-slang.org)
[![License: MIT](https://shields.io)](https://opensource.org)

> **TL;DR:** Standard N-th frame train/test splits in 3D Gaussian Splatting suffer from camera frustum overlap, which can hide geometric overfitting ("floaters"). This repository adds a **frustum-aware view splitting protocol** and **Slang differentiable shaders** for surface-aligned Gaussian geometry regularization.

---

## Key Contributions
1. **Leakage-aware train/test splitting (`data/view_splitter.py`):** Selects training cameras with farthest-point sampling on a combined translation + viewing-direction distance, then keeps test views that stay above a pose-separation and baseline threshold. A cheap frustum-overlap proxy is logged for each split.
2. **Differentiable Slang geometry kernels (`kernels/geo_projection.slang`):** Extracts camera-oriented surface normals from the shortest-axis covariance direction and backpropagates into Gaussian means and quaternions.
3. **Photometric and geometric evaluation:** `eval_benchmark.py` reports PSNR, SSIM, optional LPIPS, Depth MAE (when reference depth is available), and render FPS.

---

## Mathematical Formulation

To collapse 3D ellipsoids onto object surfaces without discarding view-dependent appearance, the surface normal $\mathbf{n}_i$ is aligned with the minimum-scale axis of each Gaussian:

$$\mathbf{n}_i = \mathbf{R}_i[:, \arg\min(s_x, s_y, s_z)]$$

Rendered normals $\hat{\mathbf{N}}$ are regularized against finite-difference depth gradients $\nabla \hat{D}$:

$$\mathcal{L}_{\text{geo}} = \lambda_n \left(1 - \hat{\mathbf{N}} \cdot \frac{\nabla_x \hat{D} \times \nabla_y \hat{D}}{\|\nabla_x \hat{D} \times \nabla_y \hat{D}\|}\right) + \lambda_s \sum_i \min(s_{i,x}, s_{i,y}, s_{i,z})$$

---

## Benchmark Results

Full-resolution Mip-NeRF 360 / Tanks and Temples numbers are **not reported yet**. The table below is reserved for measured results after dataset training on a larger GPU.

| Method | Split Protocol | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Depth MAE ↓ | Render FPS ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Vanilla 3DGS (`gsplat`) | Naive (`% 8`) | — | — | — | — | — |
| Vanilla 3DGS (`gsplat`) | **Frustum-disjoint** | — | — | — | — | — |
| **GeoSlang-3DGS (Ours)** | **Frustum-disjoint** | — | — | — | — | — |

Local development uses a 2 GB MX450, so the default configs train a synthetic orbit scene at `256x256` with at most 5k–8k Gaussians. Those runs are integration checks, not paper-scale benchmarks.

---

## Setup

Windows notes for this repo:
- CUDA toolkit 11.8
- Visual Studio 2022 with MSVC `14.34` (`vcvars64.bat -vcvars_ver=14.34`)
- CUDA-enabled PyTorch matching the local toolkit

```bash
# 1. Setup environment
conda env create -f environment.yml
conda activate geoslang

# If conda is not used:
pip install torch==2.7.1+cu118 torchvision==0.22.1+cu118 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

On Windows, compile/load the Slang kernel from a VS developer shell:

```bat
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" -vcvars_ver=14.34
set CUDA_HOME=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8
python kernels/slang_wrapper.py
```

---

## Quickstart

```bash
# Leakage-aware sparse split for a COLMAP / Nerfstudio scene
python data/view_splitter.py --scene_dir ./datasets/tandt/truck --n_train 24 --min_baseline 0.5

# Local synthetic sanity train (fits a 2 GB GPU)
python train.py --config configs/slang_geo_sparse.yaml --synthetic --iterations 200

# Train with Slang geometric kernels on a real scene
python train.py --config configs/slang_geo_sparse.yaml --data_dir ./datasets/tandt/truck

# Evaluate a checkpoint
python eval_benchmark.py --ckpt outputs/slang_geo_sparse/ckpt.pt --save_renders
```

`--synthetic` defaults to true when no `--data_dir` is given, so a first run does not require a downloaded dataset.

### Ablations

```bash
python train.py --config configs/baseline_3dgs.yaml
python train.py --config configs/baseline_frustum.yaml
python train.py --config configs/slang_geo_sparse.yaml
```
