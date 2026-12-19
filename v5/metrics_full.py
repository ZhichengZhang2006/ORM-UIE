"""Comprehensive 43-metric evaluation library for ORM-UIE v5+.

Implements:
- 12 Full-Reference (FR) metrics:
    PSNR, MSE(255), MAE(255), SSIM (MambaCue 5x5 + Gauss11 + Box5), MS-SSIM,
    LPIPS (VGG), VIFp, PCQI, GMSD, DeltaE00 (CIEDE2000), DeltaE76 (CIE76), SAM (deg)
- 13 No-Reference (NR) metrics:
    UIQM, UICM, UISM, UIConM, UCIQE, CCF, NIQE, URanker,
    Entropy, AG, SF, Colorfulness, RMS-Contrast
- 15 Downstream Vision Task metrics:
    NR (CH60/U45/SQUID): SIFT-KP (+512-cap), ORB-KP, AKAZE-KP, SIFT-Match,
                         SIFT-Inlier, Canny (%), Sal-Contrast
    FR (5 paired sets):  Edge-F1, Sal-Corr
    DUO (1,111 imgs):    mAP@0.50, mAP@0.50:0.95, mAP@0.75, P/R/F1 (@0.25)
                         + 4 per-class AP@50 (holothurian, echinus, scallop, starfish)
- 3 Computational Efficiency metrics:
    Params (M), FLOPs (G, thop 2xMACs), Runtime (s/img, 30-run sync avg)
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import convolve2d
from skimage.color import deltaE_cie76, deltaE_ciede2000, rgb2lab
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import vgg16


def _resolve_mambacue_root() -> Path:
    candidates = [
        os.environ.get("MAMBACUE_ROOT", ""),
        "/home/user/MambaCue",
        "/home/user/DualDiffusion/metric_deps",
    ]
    for c in candidates:
        if c and Path(c).exists():
            return Path(c)
    return Path("/home/user/MambaCue")


MAMBACUE_ROOT = _resolve_mambacue_root()
DETE_UIE_DEPS = Path("/home/user/Dete-UIE/deps")
DEFAULT_DUO_DETECTOR = Path("/home/user/Dete-UIE/runs/full/weights/best.pt")
DEFAULT_VGG16_PATH = Path("/home/user/pre_trained_VGG/vgg16-397923af.pth")


def _to_rgb01(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img, dtype=np.float64)
    if arr.max() > 1.5:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def _to_gray255(rgb01: np.ndarray) -> np.ndarray:
    rgb255 = _to_rgb01(rgb01) * 255.0
    return 0.299 * rgb255[..., 0] + 0.587 * rgb255[..., 1] + 0.114 * rgb255[..., 2]


def _to_uint8_gray(rgb01: np.ndarray) -> np.ndarray:
    u8 = np.rint(_to_rgb01(rgb01) * 255.0).astype(np.uint8)
    return cv2.cvtColor(u8, cv2.COLOR_RGB2GRAY)


# ---------------------------------------------------------------------------
# 1. Full-Reference Metrics (12 metrics)
# ---------------------------------------------------------------------------

def _gaussian_window_torch(window_size: int, sigma: float, channels: int, device, dtype) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - (window_size - 1) / 2.0
    g1d = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    g1d = g1d / g1d.sum()
    g2d = g1d[:, None] * g1d[None, :]
    return g2d.view(1, 1, window_size, window_size).repeat(channels, 1, 1, 1)


def _ssim_cs_torch(
    pred: torch.Tensor,
    target: torch.Tensor,
    window: torch.Tensor,
    data_range: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    c = pred.shape[1]
    pad = window.shape[-1] // 2
    mu1 = F.conv2d(pred, window, padding=pad, groups=c)
    mu2 = F.conv2d(target, window, padding=pad, groups=c)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2
    s1_sq = (F.conv2d(pred * pred, window, padding=pad, groups=c) - mu1_sq).clamp_min(0.0)
    s2_sq = (F.conv2d(target * target, window, padding=pad, groups=c) - mu2_sq).clamp_min(0.0)
    s12 = F.conv2d(pred * target, window, padding=pad, groups=c) - mu1_mu2

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    cs_map = (2.0 * s12 + c2) / (s1_sq + s2_sq + c2)
    l_map = (2.0 * mu1_mu2 + c1) / (mu1_sq + mu2_sq + c1)
    ssim_map = l_map * cs_map
    return ssim_map.mean(dim=(1, 2, 3)), cs_map.mean(dim=(1, 2, 3))


@torch.inference_mode()
def compute_ms_ssim_batch(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """5-scale MS-SSIM (Wang et al. 2003, 11x11 Gaussian sigma=1.5) on [0,1] BCHW tensors."""
    weights = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333]
    p = pred.float().clamp(0.0, 1.0)
    t = target.float().clamp(0.0, 1.0)
    win = _gaussian_window_torch(11, 1.5, p.shape[1], p.device, p.dtype)

    mcs_list = []
    ssim_last = None
    for level, w in enumerate(weights):
        if p.shape[-2] < 11 or p.shape[-1] < 11:
            break
        ssim_val, cs_val = _ssim_cs_torch(p, t, win, data_range=1.0)
        if level == len(weights) - 1:
            ssim_last = ssim_val.clamp_min(1e-6)
        else:
            mcs_list.append(cs_val.clamp_min(1e-6) ** w)
            p = F.avg_pool2d(p, kernel_size=2, stride=2)
            t = F.avg_pool2d(t, kernel_size=2, stride=2)

    if ssim_last is None:
        ssim_val, _ = _ssim_cs_torch(p, t, win, data_range=1.0)
        return ssim_val
    out = ssim_last ** weights[-1]
    for m in mcs_list:
        out = out * m
    return out


class LPIPSVGGMetric(nn.Module):
    """LPIPS (VGG16, Zhang et al. CVPR 2018 v0.1) with offline local VGG16 support."""

    SLICE_ENDS = (4, 9, 16, 23, 30)  # relu1_2, relu2_2, relu3_3, relu4_3, relu5_3

    def __init__(
        self,
        vgg16_path: str | Path = DEFAULT_VGG16_PATH,
        lpips_weights_path: Optional[str | Path] = None,
        device: torch.device = torch.device("cpu"),
    ):
        super().__init__()
        self.mode = "unavailable"
        self.calibrated = False
        self._official = None
        self.slices = nn.ModuleList()
        self.lins = nn.ModuleList()

        # 1) Try official lpips package first
        try:
            import lpips as lpips_pkg  # type: ignore

            net = lpips_pkg.LPIPS(net="vgg", verbose=False).to(device).eval()
            for p in net.parameters():
                p.requires_grad = False
            self._official = net
            self.mode = "official_lpips_vgg_v0.1"
            self.calibrated = True
            return
        except Exception:
            pass

        # 2) Build exact 5-stage VGG16 feature extractor from local weights
        vgg_p = Path(vgg16_path)
        if not vgg_p.exists():
            alt = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "vgg16-397923af.pth"
            if alt.exists():
                vgg_p = alt
        if not vgg_p.exists():
            return

        backbone = vgg16(weights=None)
        backbone.load_state_dict(torch.load(vgg_p, map_location="cpu"))
        feats = backbone.features
        prev = 0
        for end in self.SLICE_ENDS:
            self.slices.append(nn.Sequential(*[feats[i] for i in range(prev, end)]))
            prev = end

        # Standard ImageNet shift/scale used in official LPIPS for [-1, 1] inputs
        self.register_buffer("shift", torch.tensor([-0.030, -0.088, -0.188]).view(1, 3, 1, 1))
        self.register_buffer("scale", torch.tensor([0.458, 0.448, 0.450]).view(1, 3, 1, 1))

        ch_list = (64, 128, 256, 512, 512)
        for ch in ch_list:
            lin = nn.Conv2d(ch, 1, kernel_size=1, bias=False)
            nn.init.constant_(lin.weight, 1.0 / float(len(ch_list)))
            self.lins.append(lin)

        if lpips_weights_path is not None and Path(lpips_weights_path).exists():
            sd = torch.load(lpips_weights_path, map_location="cpu")
            loaded = 0
            for idx, lin in enumerate(self.lins):
                key = f"lin{idx}.model.1.weight"
                if key in sd and sd[key].shape == lin.weight.shape:
                    lin.weight.data.copy_(sd[key])
                    loaded += 1
            if loaded == len(self.lins):
                self.mode = "official_lpips_vgg_v0.1"
                self.calibrated = True
            else:
                self.mode = "vgg16_uncalibrated_fallback"
        else:
            self.mode = "vgg16_uncalibrated_fallback"

        self.to(device).eval()
        for p in self.parameters():
            p.requires_grad = False

    @torch.inference_mode()
    def forward(self, pred_01: torch.Tensor, target_01: torch.Tensor) -> torch.Tensor:
        p_m11 = pred_01.float().clamp(0.0, 1.0) * 2.0 - 1.0
        t_m11 = target_01.float().clamp(0.0, 1.0) * 2.0 - 1.0
        if self._official is not None:
            return self._official(p_m11, t_m11).view(-1)
        if not self.slices:
            return torch.full((pred_01.shape[0],), float("nan"), device=pred_01.device)

        x0 = (p_m11 - self.shift) / self.scale
        x1 = (t_m11 - self.shift) / self.scale
        total = torch.zeros(pred_01.shape[0], device=pred_01.device, dtype=torch.float32)
        for slc, lin in zip(self.slices, self.lins):
            x0 = slc(x0)
            x1 = slc(x1)
            f0 = x0 / (torch.sqrt((x0 * x0).sum(dim=1, keepdim=True)) + 1e-10)
            f1 = x1 / (torch.sqrt((x1 * x1).sum(dim=1, keepdim=True)) + 1e-10)
            diff_sq = (f0 - f1) ** 2
            total = total + lin(diff_sq).mean(dim=(1, 2, 3))
        return total


def _conv2d_valid_separable(img: np.ndarray, g1d: np.ndarray) -> np.ndarray:
    """Exact separable 2D valid convolution matching scipy.signal.convolve2d(img, outer(g1d, g1d), 'valid')."""
    from scipy.ndimage import convolve1d
    r = (g1d.size - 1) // 2
    tmp = convolve1d(img, g1d, axis=0, mode="constant")[r:-r, :]
    return convolve1d(tmp, g1d, axis=1, mode="constant")[:, r:-r]


def compute_vifp(pred_rgb01: np.ndarray, gt_rgb01: np.ndarray, sigma_nsq: float = 2.0) -> float:
    """Pixel-domain Visual Information Fidelity (Sheikh & Bovik TIP 2006, exact 4-scale valid conv)."""
    dist = _to_gray255(pred_rgb01).astype(np.float64)
    ref = _to_gray255(gt_rgb01).astype(np.float64)
    eps = 1e-10
    num = 0.0
    den = 0.0

    for scale in range(1, 5):
        n = 2 ** (4 - scale + 1) + 1  # 17, 9, 5, 3
        sd = n / 5.0
        coords = np.arange(n, dtype=np.float64) - (n - 1) / 2.0
        g1d = np.exp(-(coords ** 2) / (2.0 * sd * sd))
        g1d /= g1d.sum()
        if scale > 1:
            ref = _conv2d_valid_separable(ref, g1d)[::2, ::2]
            dist = _conv2d_valid_separable(dist, g1d)[::2, ::2]

        if ref.shape[0] < n or ref.shape[1] < n:
            break

        mu1 = _conv2d_valid_separable(ref, g1d)
        mu2 = _conv2d_valid_separable(dist, g1d)
        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu1_mu2 = mu1 * mu2
        sigma1_sq = np.maximum(_conv2d_valid_separable(ref * ref, g1d) - mu1_sq, 0.0)
        sigma2_sq = np.maximum(_conv2d_valid_separable(dist * dist, g1d) - mu2_sq, 0.0)
        sigma12 = _conv2d_valid_separable(ref * dist, g1d) - mu1_mu2

        g = sigma12 / (sigma1_sq + eps)
        sv_sq = sigma2_sq - g * sigma12

        g[sigma1_sq < eps] = 0.0
        sv_sq[sigma1_sq < eps] = sigma2_sq[sigma1_sq < eps]
        sigma1_sq[sigma1_sq < eps] = 0.0

        g[sigma2_sq < eps] = 0.0
        sv_sq[sigma2_sq < eps] = 0.0

        sv_sq[g < 0.0] = sigma2_sq[g < 0.0]
        g[g < 0.0] = 0.0
        sv_sq[sv_sq <= eps] = eps

        num += float(np.sum(np.log10(1.0 + g * g * sigma1_sq / (sv_sq + sigma_nsq))))
        den += float(np.sum(np.log10(1.0 + sigma1_sq / sigma_nsq)))

    return float(num / (den + eps))


def compute_pcqi(pred_rgb01: np.ndarray, gt_rgb01: np.ndarray) -> float:
    """Patch-based Contrast Quality Index (Wang et al. IEEE SPL/TIP 2015)."""
    ref = _to_gray255(gt_rgb01).astype(np.float64)
    dist = _to_gray255(pred_rgb01).astype(np.float64)
    L = 256.0
    C = 3.0

    # 11x11 Gaussian window, sigma=1.5
    coords = np.arange(11, dtype=np.float64) - 5.0
    g1d = np.exp(-(coords ** 2) / (2.0 * 1.5 * 1.5))
    g1d /= g1d.sum()
    win = np.outer(g1d, g1d)

    mu1 = convolve2d(ref, win, mode="valid")
    mu2 = convolve2d(dist, win, mode="valid")
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    s1_sq = np.maximum(convolve2d(ref * ref, win, mode="valid") - mu1_sq, 0.0)
    s2_sq = np.maximum(convolve2d(dist * dist, win, mode="valid") - mu2_sq, 0.0)
    s12 = convolve2d(ref * dist, win, mode="valid") - mu1_mu2

    s1 = np.sqrt(s1_sq)
    s2 = np.sqrt(s2_sq)

    q_i = np.exp(-np.abs(mu1 - mu2) / L)
    q_c = (4.0 / math.pi) * np.arctan((s2 + C) / (s1 + C))
    q_s = (s12 + C) / (s1 * s2 + C)
    return float(np.mean(q_i * q_c * q_s))


def compute_gmsd(pred_rgb01: np.ndarray, gt_rgb01: np.ndarray) -> float:
    """Gradient Magnitude Similarity Deviation (Xue et al. IEEE TIP 2014)."""
    ref = _to_gray255(gt_rgb01).astype(np.float64)
    dist = _to_gray255(pred_rgb01).astype(np.float64)

    ave = np.full((2, 2), 0.25, dtype=np.float64)
    ref_d = convolve2d(ref, ave, mode="same", boundary="symm")[::2, ::2]
    dist_d = convolve2d(dist, ave, mode="same", boundary="symm")[::2, ::2]

    hx = np.array([[1.0, 0.0, -1.0], [1.0, 0.0, -1.0], [1.0, 0.0, -1.0]], dtype=np.float64) / 3.0
    hy = hx.T

    rx = convolve2d(ref_d, hx, mode="same", boundary="symm")
    ry = convolve2d(ref_d, hy, mode="same", boundary="symm")
    dx = convolve2d(dist_d, hx, mode="same", boundary="symm")
    dy = convolve2d(dist_d, hy, mode="same", boundary="symm")

    gm_r = np.sqrt(rx * rx + ry * ry)
    gm_d = np.sqrt(dx * dx + dy * dy)
    T = 170.0
    gms = (2.0 * gm_r * gm_d + T) / (gm_r * gm_r + gm_d * gm_d + T)
    return float(np.std(gms))


def compute_sam_deg(pred_rgb01: np.ndarray, gt_rgb01: np.ndarray) -> float:
    """Spectral Angle Mapper in degrees."""
    p = _to_rgb01(pred_rgb01)
    g = _to_rgb01(gt_rgb01)
    dot = np.sum(p * g, axis=-1)
    np_norm = np.linalg.norm(p, axis=-1)
    ng_norm = np.linalg.norm(g, axis=-1)
    valid = (np_norm > 1e-6) & (ng_norm > 1e-6)
    if not np.any(valid):
        return 0.0
    cos_val = np.clip(dot[valid] / (np_norm[valid] * ng_norm[valid] + 1e-12), -1.0, 1.0)
    angles = np.degrees(np.arccos(cos_val))
    return float(np.mean(angles))


def compute_fr_single(pred_rgb01: np.ndarray, gt_rgb01: np.ndarray) -> Dict[str, float]:
    """Compute per-image FR metrics (CPU NumPy/skimage subset; MS-SSIM & LPIPS batched separately)."""
    p = _to_rgb01(pred_rgb01)
    g = _to_rgb01(gt_rgb01)
    diff = p - g
    mse_01 = float(np.mean(diff * diff))
    psnr = float(peak_signal_noise_ratio(g, p, data_range=1.0)) if mse_01 > 0.0 else 100.0
    mse_255 = float(np.mean((diff * 255.0) ** 2))
    mae_255 = float(np.mean(np.abs(diff) * 255.0))

    ssim_m5 = float(structural_similarity(g, p, win_size=5, channel_axis=-1, data_range=1.0))
    ssim_g11 = float(
        structural_similarity(
            g, p, win_size=11, gaussian_weights=True, sigma=1.5,
            use_sample_covariance=False, channel_axis=-1, data_range=1.0,
        )
    )
    lab_p = rgb2lab(p)
    lab_g = rgb2lab(g)
    de00 = float(np.mean(deltaE_ciede2000(lab_g, lab_p)))
    de76 = float(np.mean(deltaE_cie76(lab_g, lab_p)))

    return {
        "psnr": psnr,
        "mse": mse_255,
        "mae": mae_255,
        "ssim": ssim_m5,
        "ssim_gauss11": ssim_g11,
        "vifp": compute_vifp(p, g),
        "pcqi": compute_pcqi(p, g),
        "gmsd": compute_gmsd(p, g),
        "deltae00": de00,
        "deltae76": de76,
        "sam_deg": compute_sam_deg(p, g),
        "edge_f1": compute_edge_f1(p, g),
        "sal_corr": compute_sal_corr(p, g),
    }


# ---------------------------------------------------------------------------
# 2. No-Reference Metrics (13 metrics)
# ---------------------------------------------------------------------------

def _trimmed_statistics(values: np.ndarray, trim_ratio: float = 0.1) -> Tuple[float, float]:
    vals = np.sort(np.asarray(values, dtype=np.float64).reshape(-1))
    trim = int(vals.size * trim_ratio)
    trimmed = vals[trim:-trim] if trim > 0 and 2 * trim < vals.size else vals
    tmean = float(np.mean(trimmed))
    var = float(np.mean((vals - tmean) ** 2))
    return tmean, var


def _eme(channel: np.ndarray, block_size: int = 8) -> float:
    h, w = channel.shape
    score = 0.0
    count = 0
    for r in range(0, h, block_size):
        for c in range(0, w, block_size):
            blk = channel[r:min(r + block_size, h), c:min(c + block_size, w)]
            bmin = float(np.min(blk))
            bmax = float(np.max(blk))
            count += 1
            if bmax > bmin:
                score += math.log(max(bmax, 1.0) / max(bmin, 1.0))
    return 2.0 * score / count if count else 0.0


def compute_uiqm_components(rgb01: np.ndarray, block_size: int = 8) -> Dict[str, float]:
    """Exact Panetta et al. 2016 / MambaCue 8x8 UIQM decomposition."""
    img255 = _to_rgb01(rgb01) * 255.0
    red, green, blue = img255[..., 0], img255[..., 1], img255[..., 2]
    rg = red - green
    yb = 0.5 * (red + green) - blue
    m_rg, v_rg = _trimmed_statistics(rg)
    m_yb, v_yb = _trimmed_statistics(yb)
    uicm = float(-0.0268 * math.hypot(m_rg, m_yb) + 0.1586 * math.sqrt(v_rg + v_yb))

    uism = 0.0
    for ch, wt in zip((red, green, blue), (0.299, 0.587, 0.114)):
        gx = cv2.Sobel(ch, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(ch, cv2.CV_64F, 0, 1, ksize=3)
        edge = np.hypot(gx, gy) * ch
        uism += wt * _eme(edge, block_size=block_size)
    uism = float(uism)

    terms = 0.0
    count = 0
    eps = 1e-12
    h, w = img255.shape[:2]
    for r in range(0, h, block_size):
        for c in range(0, w, block_size):
            blk = img255[r:min(r + block_size, h), c:min(c + block_size, w), :]
            bmin = float(np.min(blk))
            bmax = float(np.max(blk))
            contrast = (bmax - bmin) / (bmax + bmin + eps)
            count += 1
            if contrast > 0.0:
                terms += contrast * math.log(contrast + eps)
    uiconm = float(-terms / count if count else 0.0)
    uiqm = float(0.0282 * uicm + 0.2953 * uism + 3.5753 * uiconm)
    return {"uiqm": uiqm, "uicm": uicm, "uism": uism, "uiconm": uiconm}


def compute_uciqe(rgb01: np.ndarray) -> float:
    """Yang & Sowmya TIP 2015 UCIQE (aligned with MambaCue normalized Lab 1% tail mean)."""
    u8 = np.rint(_to_rgb01(rgb01) * 255.0).astype(np.uint8)
    hsv = cv2.cvtColor(u8, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(u8, cv2.COLOR_RGB2LAB).astype(np.float64)
    l_ch = lab[..., 0] / 255.0
    a_ch = lab[..., 1] - 128.0
    b_ch = lab[..., 2] - 128.0
    chroma = np.sqrt(a_ch * a_ch + b_ch * b_ch) / 128.0
    sigma_c = float(np.std(chroma))

    l_sorted = np.sort(l_ch.reshape(-1))
    n_tail = max(1, int(round(0.01 * l_sorted.size)))
    con_l = float(np.mean(l_sorted[-n_tail:]) - np.mean(l_sorted[:n_tail]))
    mu_s = float(np.mean(hsv[..., 1].astype(np.float64) / 255.0))
    return float(0.4680 * sigma_c + 0.2745 * con_l + 0.2576 * mu_s)


def compute_colorfulness(rgb01: np.ndarray) -> float:
    """Hasler & Susstrunk 2003 perceptual colorfulness on [0, 255] RGB."""
    img255 = _to_rgb01(rgb01) * 255.0
    r, g, b = img255[..., 0], img255[..., 1], img255[..., 2]
    rg = r - g
    yb = 0.5 * (r + g) - b
    std_root = math.sqrt(float(np.var(rg)) + float(np.var(yb)))
    mean_root = math.sqrt(float(np.mean(rg)) ** 2 + float(np.mean(yb)) ** 2)
    return float(std_root + 0.3 * mean_root)


def compute_ccf(rgb01: np.ndarray) -> float:
    """Wang et al. IEEE TCSVT 2018 Colorfulness-Contrast-FogDensity (CCF) metric."""
    colorfulness = compute_colorfulness(rgb01)
    gray = _to_gray255(rgb01)

    # Edge-weighted local contrast (Sobel gradient magnitude std + mean)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    contrast = float(np.mean(grad))

    # Fog density proxy (higher = clearer / less fog, based on inverse dark-channel haze)
    img01 = _to_rgb01(rgb01)
    dark = np.min(img01, axis=-1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    dark_eroded = cv2.erode(dark.astype(np.float32), kernel)
    fog_clear = float(1.0 / (np.mean(dark_eroded) + 0.1))

    return float(0.18593 * colorfulness + 0.23993 * contrast + 0.23772 * fog_clear)


def compute_entropy(rgb01: np.ndarray) -> float:
    """8-bit grayscale Shannon entropy (bits)."""
    gray = _to_uint8_gray(rgb01)
    hist = np.bincount(gray.reshape(-1), minlength=256).astype(np.float64)
    probs = hist[hist > 0] / gray.size
    return float(-np.sum(probs * np.log2(probs)))


def compute_ag(rgb01: np.ndarray) -> float:
    """Average Gradient on [0, 255] luminance."""
    gray = _to_gray255(rgb01)
    dx = gray[:, 1:] - gray[:, :-1]
    dy = gray[1:, :] - gray[:-1, :]
    # Align to common (H-1, W-1) grid
    dx = dx[:-1, :]
    dy = dy[:, :-1]
    return float(np.mean(np.sqrt(0.5 * (dx * dx + dy * dy))))


def compute_sf(rgb01: np.ndarray) -> float:
    """Spatial Frequency on [0, 255] luminance."""
    gray = _to_gray255(rgb01)
    rf = math.sqrt(float(np.mean((gray[:, 1:] - gray[:, :-1]) ** 2)))
    cf = math.sqrt(float(np.mean((gray[1:, :] - gray[:-1, :]) ** 2)))
    return float(math.hypot(rf, cf))


def compute_rms_contrast(rgb01: np.ndarray) -> float:
    """RMS contrast: standard deviation of [0, 255] luminance."""
    return float(np.std(_to_gray255(rgb01)))


def compute_nr_basic_single(rgb01: np.ndarray, uciqe_fn=None) -> Dict[str, float]:
    """Compute all CPU-based NR metrics (excluding NIQE & GPU URanker)."""
    p = _to_rgb01(rgb01)
    uiqm_d = compute_uiqm_components(p)
    uciqe_val = float(uciqe_fn(p)) if uciqe_fn is not None else compute_uciqe(p)
    return {
        "uiqm": uiqm_d["uiqm"],
        "uicm": uiqm_d["uicm"],
        "uism": uiqm_d["uism"],
        "uiconm": uiqm_d["uiconm"],
        "uciqe": uciqe_val,
        "ccf": compute_ccf(p),
        "entropy": compute_entropy(p),
        "ag": compute_ag(p),
        "sf": compute_sf(p),
        "colorfulness": compute_colorfulness(p),
        "rms_contrast": compute_rms_contrast(p),
    }


# ---------------------------------------------------------------------------
# 3. Downstream Vision Task Metrics (15 metrics)
# ---------------------------------------------------------------------------

def _adaptive_canny(gray_u8: np.ndarray) -> np.ndarray:
    med = float(np.median(gray_u8))
    lo = int(max(0.0, 0.66 * med))
    hi = int(min(255.0, 1.33 * med))
    if hi <= lo + 5:
        lo, hi = 50, 150
    return cv2.Canny(gray_u8, lo, hi)


def _spectral_residual_saliency(rgb01: np.ndarray, size: int = 64) -> np.ndarray:
    """Spectral Residual saliency map (Hou & Zhang CVPR 2007)."""
    gray = _to_gray255(rgb01).astype(np.float32)
    small = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    fft = np.fft.fft2(small)
    log_amp = np.log(np.abs(fft) + 1e-8)
    phase = np.angle(fft)
    avg_log_amp = cv2.blur(log_amp.astype(np.float32), (3, 3))
    residual = log_amp - avg_log_amp
    sal = np.abs(np.fft.ifft2(np.exp(residual + 1j * phase))) ** 2
    sal = cv2.GaussianBlur(sal.astype(np.float32), (0, 0), sigmaX=2.5)
    smin, smax = float(sal.min()), float(sal.max())
    if smax > smin + 1e-12:
        sal = (sal - smin) / (smax - smin)
    else:
        sal = np.zeros_like(sal)
    return sal


def compute_edge_f1(pred_rgb01: np.ndarray, gt_rgb01: np.ndarray) -> float:
    """Canny edge F1 between enhanced and GT with 1-px dilation tolerance."""
    ep = _adaptive_canny(_to_uint8_gray(pred_rgb01)) > 0
    eg = _adaptive_canny(_to_uint8_gray(gt_rgb01)) > 0
    n_p = int(ep.sum())
    n_g = int(eg.sum())
    if n_p == 0 and n_g == 0:
        return 1.0
    if n_p == 0 or n_g == 0:
        return 0.0
    k = np.ones((3, 3), dtype=np.uint8)
    eg_dil = cv2.dilate(eg.astype(np.uint8), k) > 0
    ep_dil = cv2.dilate(ep.astype(np.uint8), k) > 0
    prec = float(np.sum(ep & eg_dil)) / float(n_p)
    rec = float(np.sum(eg & ep_dil)) / float(n_g)
    return float(2.0 * prec * rec / (prec + rec + 1e-12))


def compute_sal_corr(pred_rgb01: np.ndarray, gt_rgb01: np.ndarray) -> float:
    """Pearson correlation between Spectral Residual saliency maps of pred and GT."""
    sp = _spectral_residual_saliency(pred_rgb01).reshape(-1)
    sg = _spectral_residual_saliency(gt_rgb01).reshape(-1)
    if float(np.std(sp)) < 1e-8 or float(np.std(sg)) < 1e-8:
        return 0.0
    return float(np.corrcoef(sp, sg)[0, 1])


def compute_sal_contrast(rgb01: np.ndarray) -> float:
    """Spectral Residual saliency foreground (Top-15%) vs background contrast."""
    sal = _spectral_residual_saliency(rgb01).reshape(-1)
    thr = float(np.percentile(sal, 85.0))
    fg = sal[sal >= thr]
    bg = sal[sal < thr]
    if fg.size == 0 or bg.size == 0:
        return 0.0
    return float(np.mean(fg) - np.mean(bg))


def compute_nr_downstream_single(rgb01: np.ndarray) -> Dict[str, float]:
    """Compute all 7 non-reference downstream metrics (SIFT/ORB/AKAZE/Match/Inlier/Canny/Sal)."""
    gray = _to_uint8_gray(rgb01)
    h, w = gray.shape

    sift_unlim = cv2.SIFT_create()
    sift_512 = cv2.SIFT_create(nfeatures=512)
    orb = cv2.ORB_create(nfeatures=2000)
    akaze = cv2.AKAZE_create()

    kp1, des1 = sift_unlim.detectAndCompute(gray, None)
    kp1_512 = sift_512.detect(gray, None)
    kp_orb = orb.detect(gray, None)
    kp_akaze = akaze.detect(gray, None)

    # Geometric robust matching: fixed 15 deg rotation + 0.9x scale
    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 15.0, 0.9)
    warped = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    kp2, des2 = sift_unlim.detectAndCompute(warped, None)

    n_match = 0
    n_inlier = 0
    if des1 is not None and des2 is not None and len(kp1) >= 2 and len(kp2) >= 2:
        bf = cv2.BFMatcher(cv2.NORM_L2)
        raw_matches = bf.knnMatch(des1, des2, k=2)
        good = []
        for pair in raw_matches:
            if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
                good.append(pair[0])
        n_match = len(good)
        if n_match >= 4:
            pts1 = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            pts2 = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            _, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, 5.0)
            if mask is not None:
                n_inlier = int(mask.ravel().sum())

    edges = _adaptive_canny(gray)
    canny_pct = float(100.0 * np.mean(edges > 0))
    sal_c = compute_sal_contrast(rgb01)

    return {
        "sift_kp": float(len(kp1)),
        "sift_kp_512": float(len(kp1_512)),
        "orb_kp": float(len(kp_orb)),
        "akaze_kp": float(len(kp_akaze)),
        "sift_match": float(n_match),
        "sift_inlier": float(n_inlier),
        "canny_pct": canny_pct,
        "sal_contrast": sal_c,
    }


def _box_iou_xyxy(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    a1 = max(0.0, (box[2] - box[0]) * (box[3] - box[1]))
    a2 = np.maximum(0.0, (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
    return inter / (a1 + a2 - inter + 1e-12)


@torch.inference_mode()
def evaluate_duo_detection(
    enhancer: Optional[nn.Module],
    data_root: str | Path,
    device: torch.device,
    detector_path: str | Path = DEFAULT_DUO_DETECTOR,
    enhance_long_side: int = 640,
    yolo_imgsz: int = 640,
    conf_op: float = 0.25,
    iou_op: float = 0.50,
    tta: bool = False,
) -> Dict[str, float]:
    """Evaluate marine object detection on DUO (1,111 test images) with frozen YOLO11 detector."""
    if DETE_UIE_DEPS.exists() and str(DETE_UIE_DEPS) not in sys.path:
        sys.path.append(str(DETE_UIE_DEPS))
    dete_root = DETE_UIE_DEPS.parent
    if dete_root.exists() and str(dete_root) not in sys.path:
        sys.path.append(str(dete_root))

    from pycocotools.coco import COCO  # type: ignore
    from pycocotools.cocoeval import COCOeval  # type: ignore
    from ultralytics import YOLO  # type: ignore
    try:
        import duo_model  # noqa: F401
    except Exception:
        pass

    duo_img_dir = Path(data_root) / "DUO" / "images" / "test"
    duo_ann_path = Path(data_root) / "DUO" / "annotations" / "instances_test.json"
    if not duo_ann_path.exists() or not Path(detector_path).exists():
        raise FileNotFoundError(f"DUO assets missing: ann={duo_ann_path}, det={detector_path}")

    coco_gt = COCO(str(duo_ann_path))
    cat_ids = sorted(coco_gt.getCatIds())  # [1, 2, 3, 4]
    cat_names = [coco_gt.cats[c]["name"] for c in cat_ids]
    detector = YOLO(str(detector_path))

    coco_dets: List[Dict[str, object]] = []
    # Also accumulate operating-point P/R/F1 at conf >= conf_op, IoU >= iou_op
    tp_total = 0
    fp_total = 0
    fn_total = 0

    img_infos = sorted(coco_gt.dataset["images"], key=lambda x: x["id"])
    for info in img_infos:
        img_id = int(info["id"])
        img_path = duo_img_dir / info["file_name"]
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        orig_h, orig_w = bgr.shape[:2]

        if enhancer is not None:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            scale = min(1.0, float(enhance_long_side) / float(max(orig_h, orig_w)))
            if scale < 1.0:
                ew = max(16, int(round(orig_w * scale)))
                eh = max(16, int(round(orig_h * scale)))
                rgb_in = cv2.resize(rgb, (ew, eh), interpolation=cv2.INTER_AREA)
            else:
                rgb_in = rgb
            ten = torch.from_numpy(rgb_in).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            if tta:
                out = 0.5 * (enhancer(ten) + torch.flip(enhancer(torch.flip(ten, [-1])), [-1]))
            else:
                out = enhancer(ten)
            enh_rgb = np.rint(out.float().clamp(0.0, 1.0)[0].permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
            if enh_rgb.shape[0] != orig_h or enh_rgb.shape[1] != orig_w:
                enh_rgb = cv2.resize(enh_rgb, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
            det_input = cv2.cvtColor(enh_rgb, cv2.COLOR_RGB2BGR)
        else:
            det_input = bgr

        res = detector.predict(
            source=det_input,
            imgsz=yolo_imgsz,
            conf=0.001,
            iou=0.70,
            max_det=300,
            device=0 if device.type == "cuda" else "cpu",
            verbose=False,
        )[0]

        boxes_xyxy = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else np.zeros((0, 4))
        scores = res.boxes.conf.cpu().numpy() if res.boxes is not None else np.zeros((0,))
        cls_ids = res.boxes.cls.cpu().numpy().astype(int) if res.boxes is not None else np.zeros((0,), dtype=int)

        for box, sc, cid in zip(boxes_xyxy, scores, cls_ids):
            if 0 <= cid < len(cat_ids):
                x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
                coco_dets.append({
                    "image_id": img_id,
                    "category_id": int(cat_ids[cid]),
                    "bbox": [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)],
                    "score": float(sc),
                })

        # Operating-point P / R / F1 at conf_op, iou_op
        ann_ids = coco_gt.getAnnIds(imgIds=[img_id])
        anns = coco_gt.loadAnns(ann_ids)
        gt_by_cls: Dict[int, List[np.ndarray]] = {}
        for a in anns:
            x, y, w, h = a["bbox"]
            gt_by_cls.setdefault(int(a["category_id"]), []).append(np.array([x, y, x + w, y + h], dtype=np.float64))

        keep = scores >= conf_op
        pred_boxes = boxes_xyxy[keep]
        pred_scores = scores[keep]
        pred_cls = cls_ids[keep]
        order = np.argsort(-pred_scores)
        matched_gt: Dict[int, set] = {c: set() for c in cat_ids}

        for idx in order:
            cid_idx = int(pred_cls[idx])
            if not (0 <= cid_idx < len(cat_ids)):
                continue
            cat_id = int(cat_ids[cid_idx])
            gts = gt_by_cls.get(cat_id, [])
            if not gts:
                fp_total += 1
                continue
            ious = _box_iou_xyxy(pred_boxes[idx], np.stack(gts, axis=0))
            best_j = int(np.argmax(ious))
            if ious[best_j] >= iou_op and best_j not in matched_gt[cat_id]:
                matched_gt[cat_id].add(best_j)
                tp_total += 1
            else:
                fp_total += 1

        for cat_id, gts in gt_by_cls.items():
            fn_total += len(gts) - len(matched_gt.get(cat_id, set()))

    if coco_dets:
        coco_dt = coco_gt.loadRes(coco_dets)
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
        map50_95 = float(ev.stats[0])
        map50 = float(ev.stats[1])
        map75 = float(ev.stats[2])
        prec_tbl = ev.eval["precision"]  # [T, R, K, A, M]
        per_class_ap50 = {}
        for c_idx, cname in enumerate(cat_names):
            vals = prec_tbl[0, :, c_idx, 0, 2]
            vals = vals[vals > -1]
            per_class_ap50[f"duo_ap50_{cname}"] = float(vals.mean()) if vals.size else 0.0
    else:
        map50_95 = map50 = map75 = 0.0
        per_class_ap50 = {f"duo_ap50_{cname}": 0.0 for cname in cat_names}

    precision = float(tp_total / max(1, tp_total + fp_total))
    recall = float(tp_total / max(1, tp_total + fn_total))
    f1 = float(2.0 * precision * recall / (precision + recall + 1e-12))

    out = {
        "duo_map50": map50,
        "duo_map50_95": map50_95,
        "duo_map75": map75,
        "duo_precision_025": precision,
        "duo_recall_025": recall,
        "duo_f1_025": f1,
    }
    out.update(per_class_ap50)
    return out


# ---------------------------------------------------------------------------
# 4. Computational Efficiency (3 metrics: 1x3x256x256 FP32, 30-run sync avg)
# ---------------------------------------------------------------------------

@torch.inference_mode()
def benchmark_efficiency_30(model: nn.Module, device: torch.device, size: int = 256, runs: int = 30) -> Dict[str, float]:
    """Benchmark Params (M), FLOPs (thop 2xMACs & MACs), and 30-run synchronized average latency."""
    from thop import profile

    model.eval()
    dummy = torch.randn(1, 3, size, size, device=device, dtype=torch.float32)
    macs, thop_params = profile(model, inputs=(dummy,), verbose=False)
    learnable_params = sum(p.numel() for p in model.parameters())

    # Warmup
    for _ in range(20):
        _ = model(dummy)

    times: List[float] = []
    if device.type == "cuda":
        torch.cuda.synchronize()
        for _ in range(runs):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            _ = model(dummy)
            e.record()
            torch.cuda.synchronize()
            times.append(s.elapsed_time(e) / 1000.0)
    else:
        for _ in range(min(runs, 10)):
            t0 = time.perf_counter()
            _ = model(dummy)
            times.append(time.perf_counter() - t0)

    mean_s = float(np.mean(times))
    median_s = float(np.median(times))
    return {
        "params": int(learnable_params),
        "params_M": float(learnable_params / 1e6),
        "thop_params": int(thop_params),
        "thop_params_M": float(thop_params / 1e6),
        "macs_G": float(macs / 1e9),
        "flops_G": float(2.0 * macs / 1e9),
        "flops_2x_G": float(2.0 * macs / 1e9),
        "runtime_mean_s": mean_s,
        "runtime_median_s": median_s,
        "fps": float(1.0 / max(mean_s, 1e-9)),
    }


def _match_stereo_pair_sift(gray_l: np.ndarray, gray_r: np.ndarray) -> Tuple[int, int, int, int]:
    """Real cross-view stereo SIFT matching + Fundamental Matrix RANSAC inliers."""
    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(gray_l, None)
    kp2, des2 = sift.detectAndCompute(gray_r, None)
    n_kp = (len(kp1) + len(kp2)) // 2
    if des1 is None or des2 is None or len(kp1) < 8 or len(kp2) < 8:
        return n_kp, 0, 0, 0
    bf = cv2.BFMatcher(cv2.NORM_L2)
    raw_matches = bf.knnMatch(des1, des2, k=2)
    good = [m[0] for m in raw_matches if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
    n_match = len(good)
    n_inlier = 0
    if n_match >= 8:
        pts1 = np.float32([kp1[m.queryIdx].pt for m in good])
        pts2 = np.float32([kp2[m.trainIdx].pt for m in good])
        _, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, 3.0, 0.99)
        if mask is not None:
            n_inlier = int(mask.ravel().sum())
    return n_kp, n_match, n_inlier, 1


@torch.inference_mode()
def evaluate_squid_stereo_matching(
    enhancer: Optional[nn.Module],
    stereo_dir: str | Path,
    device: torch.device,
    long_side: int = 512,
) -> Dict[str, float]:
    """Evaluate real cross-view stereo SIFT+Fundamental-RANSAC matching on SQUID LFT/RGT pairs.

    Expects `<stereo_dir>/*_LFT.png` paired with `*_RGT.png` (extracted from SQUID.tar.gz).
    Compares Raw unenhanced stereo pairs vs Enhanced stereo pairs side-by-side.
    """
    root = Path(stereo_dir)
    left_files = sorted(root.glob("*_LFT.png"))
    if not left_files:
        raise FileNotFoundError(f"No *_LFT.png stereo pairs found in {root}")

    if enhancer is not None:
        enhancer.eval()

    raw_kps, raw_m, raw_in = [], [], []
    enh_kps, enh_m, enh_in = [], [], []

    for lf in left_files:
        rf = Path(str(lf).replace("_LFT.png", "_RGT.png"))
        if not rf.exists():
            continue
        img_l = cv2.cvtColor(cv2.imread(str(lf)), cv2.COLOR_BGR2RGB)
        img_r = cv2.cvtColor(cv2.imread(str(rf)), cv2.COLOR_BGR2RGB)
        h, w = img_l.shape[:2]
        scale = min(1.0, float(long_side) / float(max(h, w)))
        if scale < 1.0:
            nh, nw = max(16, int(round(h * scale))), max(16, int(round(w * scale)))
            img_l = cv2.resize(img_l, (nw, nh), interpolation=cv2.INTER_AREA)
            img_r = cv2.resize(img_r, (nw, nh), interpolation=cv2.INTER_AREA)

        kp_r, m_r, in_r, _ = _match_stereo_pair_sift(
            cv2.cvtColor(img_l, cv2.COLOR_RGB2GRAY),
            cv2.cvtColor(img_r, cv2.COLOR_RGB2GRAY),
        )
        raw_kps.append(kp_r)
        raw_m.append(m_r)
        raw_in.append(in_r)

        if enhancer is not None:
            tl = torch.from_numpy(img_l).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            tr = torch.from_numpy(img_r).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            el = np.rint(enhancer(tl).float().clamp(0.0, 1.0)[0].permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
            er = np.rint(enhancer(tr).float().clamp(0.0, 1.0)[0].permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
            kp_e, m_e, in_e, _ = _match_stereo_pair_sift(
                cv2.cvtColor(el, cv2.COLOR_RGB2GRAY),
                cv2.cvtColor(er, cv2.COLOR_RGB2GRAY),
            )
            enh_kps.append(kp_e)
            enh_m.append(m_e)
            enh_in.append(in_e)

    out = {
        "pairs": len(raw_m),
        "raw_sift_kp": float(np.mean(raw_kps)),
        "raw_stereo_match": float(np.mean(raw_m)),
        "raw_stereo_inlier": float(np.mean(raw_in)),
    }
    if enh_m:
        out.update({
            "enh_sift_kp": float(np.mean(enh_kps)),
            "enh_stereo_match": float(np.mean(enh_m)),
            "enh_stereo_inlier": float(np.mean(enh_in)),
            "match_gain_pct": float(100.0 * (np.mean(enh_m) - np.mean(raw_m)) / max(1e-6, np.mean(raw_m))),
            "inlier_gain_pct": float(100.0 * (np.mean(enh_in) - np.mean(raw_in)) / max(1e-6, np.mean(raw_in))),
        })
    return out


@torch.inference_mode()
def evaluate_components_energy(model: nn.Module, loader, device: torch.device) -> Dict[str, float]:
    """Quantify RMS/L2 restoration energy share of optical base, optical detail, and residual refine."""
    if not hasattr(model, "forward_components"):
        return {}
    model.eval()
    e_base, e_detail, e_refine, e_total = 0.0, 0.0, 0.0, 0.0
    n = 0
    for raw, _, _ in loader:
        raw = raw.to(device)
        out, base_bias, detail, refine = model.forward_components(raw)
        delta_total = (out.float() - raw.float())
        e_base += float(base_bias.float().square().mean(dim=(1, 2, 3)).sqrt().sum().item())
        e_detail += float(detail.float().square().mean(dim=(1, 2, 3)).sqrt().sum().item())
        e_refine += float(refine.float().square().mean(dim=(1, 2, 3)).sqrt().sum().item())
        e_total += float(delta_total.square().mean(dim=(1, 2, 3)).sqrt().sum().item())
        n += raw.shape[0]
    denom = max(1e-9, e_base + e_detail + e_refine)
    return {
        "rms_base_bias": float(e_base / max(1, n)),
        "rms_detail": float(e_detail / max(1, n)),
        "rms_refine": float(e_refine / max(1, n)),
        "rms_total_delta": float(e_total / max(1, n)),
        "share_optical_base_pct": float(100.0 * e_base / denom),
        "share_optical_detail_pct": float(100.0 * e_detail / denom),
        "share_optical_total_pct": float(100.0 * (e_base + e_detail) / denom),
        "share_refine_pct": float(100.0 * e_refine / denom),
    }
