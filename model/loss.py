"""MSE and frozen LPIPS-VGG supervision for RGB synthesis."""

import torch.nn.functional as F
from torch import nn


def lpips_vgg(device):
    import lpips

    return lpips.LPIPS(net="vgg", verbose=False).to(device).eval().requires_grad_(False)


class ReconstructionLoss(nn.Module):
    def __init__(self, lpips_weight, device):
        super().__init__()
        self.weight = lpips_weight
        self.perceptual = lpips_vgg(device) if self.weight else None

    def forward(self, prediction, target):
        # Valid target images only, each shaped [3, H, W] in [0, 1].
        prediction, target = prediction.float(), target.float()
        loss = F.mse_loss(prediction, target)
        if self.perceptual is not None:
            perceptual = self.perceptual(prediction * 2 - 1, target * 2 - 1)
            loss = loss + self.weight * perceptual.mean()
        return loss
