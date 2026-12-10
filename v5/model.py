"""ORM-UIE v5 lightweight multiband enhancer.

Preserves ORM's explicit low-resolution coefficient prediction, multiband
cross-channel 3x3 RGB modulation, and full-resolution optical residual
reconstruction, while upgrading:
1. 3-scale gated depthwise encoder-decoder with a global FP32 rFFT spectral
   context block at H/16.
2. Full-spectrum optical reconstruction with an explicit base-band (P8)
   3x3 cross-channel color matrix M0 in addition to the three detail matrices A_k.
3. Sub-pixel PixelShuffle(4) structural residual + tiny full-resolution polish
   head to suppress 4x4 blocking and sharpen edges/keypoints.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
from torch import nn
from torch.nn import functional as F


STRIDES = (2, 4, 8)
TILE = 4
MAX_GAIN = 1.5


def _resize(features: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
    return F.interpolate(features, size=size, mode="bilinear", align_corners=False)


class SimpleGate(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class ORMBlock(nn.Module):
    """NAFNet-style attention-free gated depthwise block."""

    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.GroupNorm(4, channels)
        self.pw1 = nn.Conv2d(channels, channels * 2, 1)
        self.dw = nn.Conv2d(channels * 2, channels * 2, 3, padding=1, groups=channels * 2)
        self.gate = SimpleGate()
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels, 1),
        )
        self.pw2 = nn.Conv2d(channels, channels, 1)
        self.beta = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = self.dw(self.pw1(h))
        h = self.gate(h)
        h = h * self.sca(h)
        h = self.pw2(h)
        return x + h * self.beta


class DepthwiseDownsample(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, 3, stride=2, padding=1, groups=in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw(x))


_DCT_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}


def get_dct_matrix(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (n, str(device), dtype)
    cached = _DCT_CACHE.get(key)
    if cached is not None:
        return cached
    k = torch.arange(n, device=device, dtype=dtype).unsqueeze(1)
    i = torch.arange(n, device=device, dtype=dtype).unsqueeze(0)
    mat = torch.cos(math.pi * (2.0 * i + 1.0) * k / (2.0 * n))
    mat[0, :] *= math.sqrt(1.0 / n)
    if n > 1:
        mat[1:, :] *= math.sqrt(2.0 / n)
    _DCT_CACHE[key] = mat
    return mat


class SpectralContextBlock(nn.Module):
    """Resolution-agnostic global 2D DCT-II spectral mixing in FP32."""

    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.GroupNorm(4, channels)
        self.conv1 = nn.Conv2d(channels, channels, 1)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        orig_dtype = x.dtype
        _, _, height, width = h.shape
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            h_fp32 = h.float()
            dh = get_dct_matrix(height, h_fp32.device, torch.float32)
            dw = get_dct_matrix(width, h_fp32.device, torch.float32)
            dct = dh @ h_fp32 @ dw.t()
            delta = self.conv2(self.act(self.conv1(dct)))
            spatial = dh.t() @ delta @ dw
        return x + spatial.to(orig_dtype)


class FullResPolish(nn.Module):
    """Tiny full-resolution residual polish head to remove 4x4 tiling artifacts."""

    def __init__(self, hidden: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(6, hidden, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, 3, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, raw: torch.Tensor, coarse_out: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat((raw, coarse_out), dim=1))


class ORMv5Enhancer(nn.Module):
    """Lightweight multiband full-spectrum enhancer."""

    def __init__(
        self,
        widths: Tuple[int, int, int] = (48, 72, 96),
        blocks: Tuple[int, int, int] = (2, 2, 2),
        polish_hidden: int = 16,
    ):
        super().__init__()
        c1, c2, c3 = widths
        b1, b2, b3 = blocks
        in_ch = 3 * TILE * TILE + 6  # 48 packed + 3 global mean + 3 global std = 54

        self.stem = nn.Conv2d(in_ch, c1, 3, padding=1)
        self.enc1 = nn.Sequential(*[ORMBlock(c1) for _ in range(b1)])
        self.ds1 = DepthwiseDownsample(c1, c2)
        self.enc2 = nn.Sequential(*[ORMBlock(c2) for _ in range(b2)])
        self.ds2 = DepthwiseDownsample(c2, c3)
        self.bottleneck = nn.Sequential(
            *[ORMBlock(c3) for _ in range(b3)],
            SpectralContextBlock(c3),
        )

        self.dec2_merge = nn.Conv2d(c3 + c2, c2, 1)
        self.dec2 = nn.Sequential(*[ORMBlock(c2) for _ in range(b2)])
        self.dec1_merge = nn.Conv2d(c2 + c1, c1, 1)
        self.dec1 = nn.Sequential(*[ORMBlock(c1) for _ in range(b1)])

        # 39 optical channels: 3 bias O + 9 base M0 + 27 detail A_k (3 bands x 3x3)
        self.opt_head = nn.Conv2d(c1, 3 + 9 + 9 * len(STRIDES), 1)
        nn.init.zeros_(self.opt_head.weight)
        nn.init.zeros_(self.opt_head.bias)

        # Sub-pixel structural residual head (48 -> 3 x 4 x 4)
        self.sub_head = nn.Conv2d(c1, 3 * TILE * TILE, 1)
        nn.init.zeros_(self.sub_head.weight)
        nn.init.zeros_(self.sub_head.bias)

        self.polish = FullResPolish(hidden=polish_hidden)

    def _pad_to_16(self, image: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        _, _, h, w = image.shape
        pad_h = (16 - h % 16) % 16
        pad_w = (16 - w % 16) % 16
        if pad_h == 0 and pad_w == 0:
            return image, h, w
        mode = "reflect" if (h > pad_h and w > pad_w) else "replicate"
        return F.pad(image, (0, pad_w, 0, pad_h), mode=mode), h, w

    def forward_components(self, image: torch.Tensor):
        padded, orig_h, orig_w = self._pad_to_16(image)
        packed = F.pixel_unshuffle(padded, TILE)
        tile_mean = packed.unflatten(1, (3, TILE * TILE)).mean(dim=2)
        scene_mean = tile_mean.mean(dim=(-2, -1), keepdim=True).expand_as(tile_mean)
        scene_std = padded.std(dim=(-2, -1), keepdim=True, unbiased=False).expand_as(tile_mean)

        stem_in = torch.cat((2.0 * packed - 1.0, 2.0 * scene_mean - 1.0, scene_std), dim=1)
        f1 = self.enc1(self.stem(stem_in))
        f2 = self.enc2(self.ds1(f1))
        f3 = self.bottleneck(self.ds2(f2))

        d2 = self.dec2(self.dec2_merge(torch.cat((_resize(f3, f2.shape[-2:]), f2), dim=1)))
        d1 = self.dec1(self.dec1_merge(torch.cat((_resize(d2, f1.shape[-2:]), f1), dim=1)))

        opt_coeff = self.opt_head(d1).float()
        sub_res = F.pixel_shuffle(self.sub_head(d1).float(), TILE)

        with torch.amp.autocast(device_type=image.device.type, enabled=False):
            img32 = padded.float()
            size = img32.shape[-2:]
            p2 = _resize(F.avg_pool2d(img32, 2), size)
            p4 = _resize(F.avg_pool2d(img32, 4), size)
            p8 = _resize(F.avg_pool2d(img32, 8), size)
            bands = (img32 - p2, p2 - p4, p4 - p8)

            bias = _resize(opt_coeff[:, :3], size)
            m0 = (MAX_GAIN * _resize(opt_coeff[:, 3:12], size).tanh()).unflatten(1, (3, 3))
            base_corr = (m0 * p8[:, None]).sum(dim=2)

            detail = torch.zeros_like(img32)
            for band, weights in zip(bands, opt_coeff[:, 12:].split(9, dim=1)):
                mat = (MAX_GAIN * _resize(weights, size).tanh()).unflatten(1, (3, 3))
                detail = detail + (mat * band[:, None]).sum(dim=2)

            coarse = img32 + base_corr + bias + detail + sub_res
            polish = self.polish(img32, coarse.clamp(-0.5, 1.5)).float()
            out = coarse + polish

        out = out[..., :orig_h, :orig_w]
        return out, base_corr[..., :orig_h, :orig_w] + bias[..., :orig_h, :orig_w], detail[..., :orig_h, :orig_w], sub_res[..., :orig_h, :orig_w] + polish[..., :orig_h, :orig_w]

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        out, _, _, _ = self.forward_components(image)
        return out


def build_v5_model(variant: str = "v5_base") -> ORMv5Enhancer:
    if variant == "v5_base":
        return ORMv5Enhancer(widths=(48, 72, 96), blocks=(2, 2, 2), polish_hidden=16)
    if variant == "v5_wide":
        return ORMv5Enhancer(widths=(52, 80, 104), blocks=(2, 2, 2), polish_hidden=16)
    raise ValueError(f"Unknown v5 variant: {variant}")
