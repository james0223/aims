"""Quality metrics averaged over target images."""

import math

import torch
import torch.nn.functional as F
from torch import Tensor


def psnr(pred: Tensor, target: Tensor, max_value: float = 1.0) -> Tensor:
    """Mean per-image PSNR over the leading dimensions."""
    pred = pred.detach().float().clamp(0, 1).flatten(0, -4)
    target = target.detach().float().clamp(0, 1).flatten(0, -4)
    mse = ((pred - target) ** 2).flatten(1).mean(dim=1).clamp_min(1e-10)
    return (20.0 * math.log10(max_value) - 10.0 * torch.log10(mse)).mean()


def _gaussian_window(window_size: int, sigma: float, device, dtype) -> Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g = g / g.sum()
    return g[:, None] @ g[None, :]


def ssim(pred: Tensor, target: Tensor, window_size: int = 11, sigma: float = 1.5) -> Tensor:
    """Mean SSIM over ``(..., 3, H, W)`` images in ``[0, 1]``."""
    pred = pred.detach().float().clamp(0, 1).flatten(0, -4)
    target = target.detach().float().clamp(0, 1).flatten(0, -4)
    channels = pred.shape[1]

    window = _gaussian_window(window_size, sigma, pred.device, pred.dtype)
    window = window.expand(channels, 1, window_size, window_size).contiguous()
    pad = window_size // 2

    mu_p = F.conv2d(pred, window, padding=pad, groups=channels)
    mu_t = F.conv2d(target, window, padding=pad, groups=channels)
    mu_p2, mu_t2, mu_pt = mu_p * mu_p, mu_t * mu_t, mu_p * mu_t

    sigma_p2 = F.conv2d(pred * pred, window, padding=pad, groups=channels) - mu_p2
    sigma_t2 = F.conv2d(target * target, window, padding=pad, groups=channels) - mu_t2
    sigma_pt = F.conv2d(pred * target, window, padding=pad, groups=channels) - mu_pt

    c1, c2 = 0.01**2, 0.03**2
    ssim_map = ((2 * mu_pt + c1) * (2 * sigma_pt + c2)) / (
        (mu_p2 + mu_t2 + c1) * (sigma_p2 + sigma_t2 + c2)
    )
    return ssim_map.mean()
