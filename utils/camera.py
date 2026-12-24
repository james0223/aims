"""OpenCV camera conventions and ray generation adapted from LVSM."""

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from PIL import Image
from torch import Tensor


def preprocess_poses(c2ws: Tensor, scene_scale_factor: float = 1.35) -> Tensor:
    """Recenter and rescale a scene's cameras (LVSM ``Dataset.preprocess_poses``).

    The cameras are rotated/translated so the average camera sits at the origin
    looking down +z, then the whole scene is divided by
    ``scene_scale_factor * max|translation|``. Plucker coordinates are not
    scale-invariant, so this is what keeps the ray-origin term in a consistent
    numeric range across scenes of wildly different physical size.

    Args:
        c2ws: ``(V, 4, 4)`` camera-to-world matrices, OpenCV convention.
    """
    c2ws = c2ws.clone()
    center = c2ws[:, :3, 3].mean(0)
    avg_forward = F.normalize(c2ws[:, :3, 2].mean(0), dim=-1)
    avg_down = c2ws[:, :3, 1].mean(0)
    avg_right = F.normalize(torch.cross(avg_down, avg_forward, dim=-1), dim=-1)
    avg_down = F.normalize(torch.cross(avg_forward, avg_right, dim=-1), dim=-1)

    avg_pose = torch.eye(4, dtype=c2ws.dtype, device=c2ws.device)
    avg_pose[:3, :3] = torch.stack([avg_right, avg_down, avg_forward], dim=-1)
    avg_pose[:3, 3] = center
    c2ws = torch.linalg.inv(avg_pose) @ c2ws

    scene_scale = scene_scale_factor * torch.max(torch.abs(c2ws[:, :3, 3]))
    c2ws[:, :3, 3] /= scene_scale.clamp_min(1e-6)
    return c2ws


def compute_rays(c2w: Tensor, fxfycxcy: Tensor, h: int, w: int) -> tuple[Tensor, Tensor]:
    """Per-pixel ray origins and unit directions in world space.

    Intrinsics are expressed in pixels after resizing and center cropping.

    Args:
        c2w: ``(B, V, 4, 4)`` camera-to-world, OpenCV convention.
        fxfycxcy: ``(B, V, 4)``.

    Returns:
        ``ray_o, ray_d`` both ``(B, V, 3, h, w)``.
    """
    b, v = c2w.shape[:2]
    device = c2w.device
    c2w_flat = c2w.reshape(b * v, 4, 4)
    intr = fxfycxcy.reshape(b * v, 4)

    y, x = torch.meshgrid(
        torch.arange(h, device=device, dtype=c2w.dtype),
        torch.arange(w, device=device, dtype=c2w.dtype),
        indexing="ij",
    )
    x = x.reshape(1, -1).expand(b * v, -1)
    y = y.reshape(1, -1).expand(b * v, -1)
    x = (x + 0.5 - intr[:, 2:3]) / intr[:, 0:1]
    y = (y + 0.5 - intr[:, 3:4]) / intr[:, 1:2]
    z = torch.ones_like(x)

    ray_d = torch.stack([x, y, z], dim=2)  # [b*v, h*w, 3]
    ray_d = torch.bmm(ray_d, c2w_flat[:, :3, :3].transpose(1, 2))
    ray_d = ray_d / ray_d.norm(dim=2, keepdim=True).clamp_min(1e-8)
    ray_o = c2w_flat[:, :3, 3][:, None, :].expand_as(ray_d)

    ray_o = rearrange(ray_o, "(b v) (h w) c -> b v c h w", b=b, v=v, h=h, w=w)
    ray_d = rearrange(ray_d, "(b v) (h w) c -> b v c h w", b=b, v=v, h=h, w=w)
    return ray_o, ray_d


def resize_crop(source, intrinsic, image_size, patch_size):
    """Resize to a patch-aligned width, center crop, and adjust pixel intrinsics."""
    image = source.convert("RGB")
    width, height = image.size
    new_h = image_size
    new_w = max(patch_size, round(new_h / height * width / patch_size) * patch_size)
    image = image.resize((new_w, new_h), Image.Resampling.LANCZOS)
    side = min(new_w, new_h)
    left, top = (new_w - side) // 2, (new_h - side) // 2
    image = image.crop((left, top, left + side, top + side))
    adjusted = np.array(intrinsic, dtype=np.float64, copy=True)
    adjusted *= np.array([new_w / width, new_h / height] * 2)
    adjusted[2:] -= [left, top]
    pixels = (
        torch.from_numpy(np.array(image, dtype=np.float32)).permute(2, 0, 1).contiguous() / 255.0
    )
    return pixels, torch.from_numpy(adjusted.astype(np.float32))
