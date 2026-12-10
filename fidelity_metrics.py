"""GPU validation metrics with the existing 256-pixel, float RGB convention."""
import math

import torch
from torch.nn import functional as F


def gaussian11_ssim(prediction, target):
    """Per-image Gaussian11 SSIM; valid-region mean, population covariance."""
    x = prediction.float().clamp(0, 1)
    y = target.float()
    t = torch.arange(-5, 6, device=x.device, dtype=x.dtype)
    g = torch.exp(-t.square() / (2 * 1.5**2))
    g = g / g.sum()
    kernel = torch.outer(g, g).expand(3, 1, 11, 11).contiguous()
    def filt(z):
        return F.conv2d(z, kernel, groups=3)
    mx, my = filt(x), filt(y)
    vx = (filt(x*x) - mx*mx).clamp_min(0)
    vy = (filt(y*y) - my*my).clamp_min(0)
    cov = filt(x*y) - mx*my
    num = (2*mx*my + .01**2) * (2*cov + .03**2)
    den = (mx.square() + my.square() + .01**2) * (vx + vy + .03**2)
    return (num / den).mean((1, 2, 3))


@torch.inference_mode()
def validation(model, data, device, batch_size=8):
    model.eval()
    psnrs, ssims = [], []
    for start in range(0, len(data), batch_size):
        indices = list(range(start, min(start + batch_size, len(data))))
        raw, target = data.batch(indices, device)
        prediction = model(raw).float().clamp(0, 1)
        mse = (prediction-target).square().mean((1, 2, 3)).clamp_min(1e-12)
        psnrs.extend((-10*mse.log10()).tolist())
        ssims.extend(gaussian11_ssim(prediction, target).tolist())
    return {'psnr': sum(psnrs)/len(psnrs), 'ssim': sum(ssims)/len(ssims)}

