import os
from pathlib import Path


def _ensure_cuda_home() -> None:
  """Point PyTorch JIT at a CUDA toolkit on Windows, Linux, or Colab."""
  if os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH"):
    return
  candidates = [
      r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8",
      "/usr/local/cuda",
      "/usr/local/cuda-13",
      "/usr/local/cuda-12",
  ]
  for path in candidates:
    if os.path.exists(path):
      os.environ["CUDA_HOME"] = path
      os.environ.setdefault("CUDA_PATH", path)
      return


_ensure_cuda_home()
import slangtorch
import torch


def _upgrade_slangtorch_cxx_standard() -> None:
  """slangtorch 1.3.22 forces C++17, but current PyTorch headers require C++20."""
  import slangtorch.slangtorch as slangtorch_impl

  original_jit_compile = slangtorch_impl.jit_compile

  def _upgrade_flags(flags):
    if not flags:
      return flags
    upgraded = []
    for flag in flags:
      upgraded.append(
          flag.replace("-std=c++17", "-std=c++20")
          .replace("--std=c++17", "--std=c++20")
          .replace("/std:c++17", "/std:c++20")
      )
    return upgraded

  def jit_compile_with_cxx20(*args, **kwargs):
    if "extra_cflags" in kwargs:
      kwargs["extra_cflags"] = _upgrade_flags(kwargs.get("extra_cflags"))
    if "extra_cuda_cflags" in kwargs:
      kwargs["extra_cuda_cflags"] = _upgrade_flags(kwargs.get("extra_cuda_cflags"))
    return original_jit_compile(*args, **kwargs)

  slangtorch_impl.jit_compile = jit_compile_with_cxx20


_upgrade_slangtorch_cxx_standard()

# Load and JIT-compile the Slang shader once at import time
_SHADER_PATH = Path(__file__).parent / "geo_projection.slang"
_slang_module = slangtorch.loadModule(str(_SHADER_PATH))


class ExtractOrientedNormals(torch.autograd.Function):
  """
    PyTorch autograd wrapper around the differentiable Slang kernel
    `extract_normals_kernel`. Computes camera-oriented surface normals
    from Gaussian parameters and backpropagates gradients into `means` and `quats`.
    """

  @staticmethod
  def forward(
      ctx,
      means: torch.Tensor,
      quats: torch.Tensor,
      scales: torch.Tensor,
      cam_pos: torch.Tensor,
  ) -> torch.Tensor:
    assert (
        means.is_cuda and quats.is_cuda and scales.is_cuda and cam_pos.is_cuda
    ), "All inputs to ExtractOrientedNormals must be CUDA tensors."

    means = means.contiguous()
    quats = quats.contiguous()
    scales = scales.contiguous()
    cam_pos = cam_pos.contiguous()

    N = means.shape[0]
    out_normals = torch.zeros((N, 3), dtype=torch.float32, device=means.device)

    block_size = 256
    grid_size = (N + block_size - 1) // block_size

    _slang_module.extract_normals_kernel(
        means=means,
        quats=quats,
        scales=scales,
        cam_pos=cam_pos,
        out_normals=out_normals,
    ).launchRaw(blockSize=(block_size, 1, 1), gridSize=(grid_size, 1, 1))

    ctx.save_for_backward(means, quats, scales, cam_pos, out_normals)
    return out_normals

  @staticmethod
  def backward(ctx, grad_out_normals: torch.Tensor):
    means, quats, scales, cam_pos, out_normals = ctx.saved_tensors
    grad_out_normals = grad_out_normals.contiguous()

    grad_means = torch.zeros_like(means)
    grad_quats = torch.zeros_like(quats)

    N = means.shape[0]
    block_size = 256
    grid_size = (N + block_size - 1) // block_size

    # Invoke Slang's auto-generated backward kernel
    _slang_module.extract_normals_kernel.bwd(
        means=(means, grad_means),
        quats=(quats, grad_quats),
        scales=scales,
        cam_pos=cam_pos,
        out_normals=(out_normals, grad_out_normals),
    ).launchRaw(blockSize=(block_size, 1, 1), gridSize=(grid_size, 1, 1))

    return grad_means, grad_quats, None, None


def extract_oriented_normals(
    means: torch.Tensor,
    quats: torch.Tensor,
    scales: torch.Tensor,
    cam_pos: torch.Tensor,
) -> torch.Tensor:
  return ExtractOrientedNormals.apply(means, quats, scales, cam_pos)


if __name__ == "__main__":
  # Quick gradient verification test
  torch.manual_seed(42)
  N = 1024
  means = torch.randn(N, 3, device="cuda", requires_grad=True)
  quats = torch.nn.functional.normalize(
      torch.randn(N, 4, device="cuda"), dim=-1
  ).requires_grad_(True)
  scales = torch.rand(N, 3, device="cuda") * 0.1 + 0.01
  cam_pos = torch.tensor([0.0, 0.0, 3.0], device="cuda")

  normals = extract_oriented_normals(means, quats, scales, cam_pos)
  loss = (normals**2).sum()
  loss.backward()

  print(f"Normals shape: {normals.shape}")
  print(f"Grad quats norm: {quats.grad.norm().item():.6f}")
  print(f"Grad means norm: {means.grad.norm().item():.6f}")
