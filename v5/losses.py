"""Composite fidelity, structural, spectral, perceptual, and color losses for ORM-v5."""

from __future__ import annotations

import os
from typing import Dict, Iterable, Tuple

from .model import get_dct_matrix

import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models


class CharbonnierLoss(nn.Module):
    def __init__(self, eps: float = 1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return torch.sqrt((pred - target).square() + self.eps ** 2).mean()


def log_mse_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    return ((pred - target).square().mean(dim=(1, 2, 3)) + eps).log().mean()


def box5_ssim(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_mean = F.avg_pool2d(pred, 5, stride=1)
    target_mean = F.avg_pool2d(target, 5, stride=1)
    pred_var = (F.avg_pool2d(pred.square(), 5, stride=1) - pred_mean.square()).clamp_min(0.0)
    target_var = (F.avg_pool2d(target.square(), 5, stride=1) - target_mean.square()).clamp_min(0.0)
    covariance = F.avg_pool2d(pred * target, 5, stride=1) - pred_mean * target_mean
    numerator = (2.0 * pred_mean * target_mean + 1e-4) * (2.0 * covariance + 9e-4)
    denominator = (pred_mean.square() + target_mean.square() + 1e-4) * (pred_var + target_var + 9e-4)
    return (numerator / denominator).mean()


class Gauss11SSIM(nn.Module):
    def __init__(self):
        super().__init__()
        t = torch.arange(-5, 6, dtype=torch.float32)
        g = torch.exp(-t.square() / (2.0 * 1.5 ** 2))
        g = g / g.sum()
        kernel = torch.outer(g, g).expand(3, 1, 11, 11).contiguous()
        self.register_buffer("kernel", kernel)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        k = self.kernel.to(device=pred.device, dtype=pred.dtype)
        mx = F.conv2d(pred, k, groups=3)
        my = F.conv2d(target, k, groups=3)
        vx = (F.conv2d(pred * pred, k, groups=3) - mx * mx).clamp_min(0.0)
        vy = (F.conv2d(target * target, k, groups=3) - my * my).clamp_min(0.0)
        cov = F.conv2d(pred * target, k, groups=3) - mx * my
        num = (2.0 * mx * my + 1e-4) * (2.0 * cov + 9e-4)
        den = (mx.square() + my.square() + 1e-4) * (vx + vy + 9e-4)
        return (num / den).mean()


class DCTFreqLoss(nn.Module):
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_f = pred.float()
        targ_f = target.float()
        _, _, h, w = pred_f.shape
        dh = get_dct_matrix(h, pred_f.device, torch.float32)
        dw = get_dct_matrix(w, pred_f.device, torch.float32)
        pred_dct = dh @ pred_f @ dw.t()
        targ_dct = dh @ targ_f @ dw.t()
        return F.l1_loss(pred_dct, targ_dct)


class GradientLoss(nn.Module):
    """2-scale spatial gradient L1 loss to sharpen edges, GMSD, VIFp, and Edge-F1."""

    def _single_scale(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_dx = pred[:, :, :, 1:] - pred[:, :, :, :-1]
        pred_dy = pred[:, :, 1:, :] - pred[:, :, :-1, :]
        targ_dx = target[:, :, :, 1:] - target[:, :, :, :-1]
        targ_dy = target[:, :, 1:, :] - target[:, :, :-1, :]
        return F.l1_loss(pred_dx, targ_dx) + F.l1_loss(pred_dy, targ_dy)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        l1 = self._single_scale(pred, target)
        if pred.shape[-2] >= 32 and pred.shape[-1] >= 32:
            p2 = F.avg_pool2d(pred, 2)
            t2 = F.avg_pool2d(target, 2)
            return 0.7 * l1 + 0.3 * self._single_scale(p2, t2)
        return l1


class SpectralAngleLoss(nn.Module):
    """Cosine spectral angle distance (1 - cos) to directly optimize SAM and color fidelity."""

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = pred.float().clamp(0.0, 1.0)
        t = target.float().clamp(0.0, 1.0)
        dot = (p * t).sum(dim=1)
        norm_p = torch.sqrt((p * p).sum(dim=1).clamp_min(1e-4))
        norm_t = torch.sqrt((t * t).sum(dim=1).clamp_min(1e-4))
        cos_sim = (dot / (norm_p * norm_t)).clamp(-1.0, 1.0)
        return (1.0 - cos_sim).mean()


class LabColorLoss(nn.Module):
    """Exact differentiable sRGB -> Linear RGB -> CIE XYZ (D65) -> CIE L*a*b* L1 loss."""

    def __init__(self):
        super().__init__()
        rgb_to_xyz = torch.tensor(
            [
                [0.4124564, 0.3575761, 0.1804375],
                [0.2126729, 0.7151522, 0.0721750],
                [0.0193339, 0.1191920, 0.9503041],
            ],
            dtype=torch.float32,
        ).view(3, 3, 1, 1)
        self.register_buffer("rgb_to_xyz_mat", rgb_to_xyz)
        self.register_buffer(
            "ref_white",
            torch.tensor([0.95047, 1.0, 1.08883], dtype=torch.float32).view(1, 3, 1, 1),
        )

    def rgb_to_lab_raw(self, rgb: torch.Tensor) -> torch.Tensor:
        """Return unnormalized CIE L* in [0,100], a*, b* matching skimage.color.rgb2lab (D65)."""
        srgb = rgb.float().clamp(0.0, 1.0)
        lin = torch.where(
            srgb <= 0.04045,
            srgb / 12.92,
            torch.pow(((srgb + 0.055) / 1.055).clamp_min(1e-6), 2.4),
        )
        xyz = F.conv2d(lin, self.rgb_to_xyz_mat) / self.ref_white
        delta = 6.0 / 29.0
        t_thresh = delta ** 3  # ~0.00885645
        f_xyz = torch.where(
            xyz > t_thresh,
            torch.pow(xyz.clamp_min(t_thresh), 1.0 / 3.0),
            xyz / (3.0 * delta * delta) + 4.0 / 29.0,
        )
        l_ch = 116.0 * f_xyz[:, 1:2] - 16.0
        a_ch = 500.0 * (f_xyz[:, 0:1] - f_xyz[:, 1:2])
        b_ch = 200.0 * (f_xyz[:, 1:2] - f_xyz[:, 2:3])
        return torch.cat((l_ch, a_ch, b_ch), dim=1)

    def rgb_to_lab(self, rgb: torch.Tensor) -> torch.Tensor:
        lab = self.rgb_to_lab_raw(rgb)
        l_n = lab[:, 0:1] / 100.0
        a_n = (lab[:, 1:2] + 128.0) / 256.0
        b_n = (lab[:, 2:3] + 128.0) / 256.0
        return torch.cat((l_n, a_n, b_n), dim=1)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.l1_loss(self.rgb_to_lab(pred), self.rgb_to_lab(target))


class VGG19PerceptualLoss(nn.Module):
    """Offline VGG19 multi-layer perceptual L1 loss."""

    LAYER_MAP = {
        "relu1_1": 1,
        "relu1_2": 3,
        "relu2_1": 6,
        "relu2_2": 8,
        "relu3_1": 11,
        "relu3_2": 13,
        "relu3_3": 15,
        "relu3_4": 17,
        "relu4_1": 20,
        "relu4_2": 22,
        "relu4_3": 24,
        "relu4_4": 26,
    }

    def __init__(
        self,
        ckpt_path: str = "/home/user/pre_trained_VGG/vgg19-dcbb9e9d.pth",
        layers: Iterable[str] = ("relu2_2", "relu3_4", "relu4_4"),
    ):
        super().__init__()
        candidates = [
            ckpt_path,
            os.environ.get("ORM_VGG19_PATH", ""),
            "/home/user/orm_v5_gold/pretrained/vgg19-dcbb9e9d.pth",
            os.path.expanduser("~/.cache/torch/hub/checkpoints/vgg19-dcbb9e9d.pth"),
        ]
        found = next((p for p in candidates if p and os.path.isfile(p)), None)
        if found is not None:
            vgg = models.vgg19(weights=None)
            try:
                state = torch.load(found, map_location="cpu", weights_only=True)
            except TypeError:
                state = torch.load(found, map_location="cpu")
            vgg.load_state_dict(state, strict=True)
        else:
            vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1)
        selected = {self.LAYER_MAP[name]: name for name in layers}
        max_idx = max(selected.keys())
        self.features = nn.Sequential(*list(vgg.features.children())[: max_idx + 1]).eval()
        for p in self.features.parameters():
            p.requires_grad = False
        self.selected_indices = set(selected.keys())
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _extract(self, x: torch.Tensor):
        h = (x - self.mean) / self.std
        feats = []
        for idx, layer in enumerate(self.features):
            h = layer(h)
            if idx in self.selected_indices:
                feats.append(h)
        return feats

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(
            device_type=pred.device.type,
            dtype=torch.bfloat16,
            enabled=(pred.device.type == "cuda"),
        ):
            pred_feats = self._extract(pred)
            with torch.no_grad():
                targ_feats = self._extract(target)
        return sum(F.l1_loss(p.float(), t.float()) for p, t in zip(pred_feats, targ_feats)) / len(pred_feats)


class ORMv5Loss(nn.Module):
    """Principled 5-family loss (Charbonnier + PSNRLoss + Tail-MSE + Gauss11-SSIM + Freq/Grad + CIE Lab/SAM + VGG19).

    Uses standard HINet/NAFNet PSNRLoss (w_logmse=0.15) for high-PSNR precision alongside
    w_mse=1.5 to suppress tail-MSE outliers, with w_ssim_box5=0.0 (no metric hacking).
    """

    def __init__(
        self,
        w_charb: float = 1.0,
        w_mse: float = 1.5,
        w_logmse: float = 0.15,
        w_ssim_box5: float = 0.0,
        w_ssim_gauss11: float = 0.35,
        w_fft: float = 0.05,
        w_grad: float = 0.05,
        w_vgg: float = 0.05,
        w_lab: float = 0.05,
        w_sam: float = 0.02,
        vgg_path: str = "/home/user/pre_trained_VGG/vgg19-dcbb9e9d.pth",
        use_vgg: bool = True,
    ):
        super().__init__()
        self.charb = CharbonnierLoss(eps=1e-3)
        self.gauss11 = Gauss11SSIM()
        self.dct_loss = DCTFreqLoss()
        self.grad_loss = GradientLoss()
        self.lab_loss = LabColorLoss()
        self.sam_loss = SpectralAngleLoss()
        self.vgg = VGG19PerceptualLoss(ckpt_path=vgg_path) if (use_vgg and w_vgg > 0) else None

        self.w_charb = w_charb
        self.w_mse = w_mse
        self.w_logmse = w_logmse
        self.w_ssim_box5 = w_ssim_box5
        self.w_ssim_gauss11 = w_ssim_gauss11
        self.w_fft = w_fft
        self.w_grad = w_grad
        self.w_vgg = w_vgg
        self.w_lab = w_lab
        self.w_sam = w_sam

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        with torch.amp.autocast(device_type=pred.device.type, enabled=False):
            pred_f = pred.float()
            targ_f = target.float()
            pred_c = pred_f.clamp(0.0, 1.0)

            l_charb = self.charb(pred_f, targ_f)
            l_mse = F.mse_loss(pred_f, targ_f)
            l_logmse = log_mse_loss(pred_f, targ_f)
            l_box5 = 1.0 - box5_ssim(pred_c, targ_f)
            l_gauss11 = 1.0 - self.gauss11(pred_c, targ_f)
            l_dct = self.dct_loss(pred_c, targ_f)
            l_grad = self.grad_loss(pred_c, targ_f)
            l_lab = self.lab_loss(pred_c, targ_f)
            l_sam = self.sam_loss(pred_c, targ_f)
            l_vgg = self.vgg(pred_c, targ_f) if self.vgg is not None else pred_f.new_zeros(())

            total = (
                self.w_charb * l_charb
                + self.w_mse * l_mse
                + self.w_logmse * l_logmse
                + self.w_ssim_box5 * l_box5
                + self.w_ssim_gauss11 * l_gauss11
                + self.w_fft * l_dct
                + self.w_grad * l_grad
                + self.w_lab * l_lab
                + self.w_sam * l_sam
                + self.w_vgg * l_vgg
            )
            stats = {
                "loss": float(total.detach()),
                "charb": float(l_charb.detach()),
                "mse": float(l_mse.detach()),
                "logmse": float(l_logmse.detach()),
                "box5": float(l_box5.detach()),
                "gauss11": float(l_gauss11.detach()),
                "dct": float(l_dct.detach()),
                "grad": float(l_grad.detach()),
                "lab": float(l_lab.detach()),
                "sam": float(l_sam.detach()),
                "vgg": float(l_vgg.detach()),
            }
            return total, stats
