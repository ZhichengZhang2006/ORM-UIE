"""ORM-UIE v5/v5_gold lightweight multiband optical-residual enhancer.

Preserves ORM's explicit low-resolution coefficient prediction, multiband
cross-channel 3x3 RGB modulation, and full-resolution optical residual
reconstruction, while upgrading:
1. 3-scale SwiGLU multi-scale depthwise encoder-decoder with a global FP32
   2D DCT-II spectral context block at H/16 (cuFFT-free).
2. Full-spectrum physics-guided optical reconstruction with GlobalToneHead +
   explicit base-band (P8) 3x3 matrix M0 + three detail matrices A_k.
3. Single bounded high-frequency refinement head (HalfResRefine + FullResPolish)
   in ORMv5GoldEnhancer (v5_gold) with clean ablation switches.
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


class HalfInstanceNorm(nn.Module):
    """Apply InstanceNorm2d to half the channels while preserving absolute luminance in the other half."""

    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.InstanceNorm2d(channels // 2, affine=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return torch.cat((self.norm(x1), x2), dim=1)


class ORMBlock(nn.Module):
    """NAFNet-style attention-free gated depthwise block."""

    def __init__(self, channels: int, use_hin: bool = False):
        super().__init__()
        self.norm = HalfInstanceNorm(channels) if use_hin else nn.GroupNorm(4, channels)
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


class FastResBlock(nn.Module):
    """Lightweight cuDNN-friendly residual block for full-resolution stages."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.beta = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(self.act(self.conv1(x))) * self.beta


class ORMv6Enhancer(nn.Module):
    """Physics-prior hybrid-resolution multiband optical U-Net."""

    def __init__(
        self,
        widths: Tuple[int, int, int, int] = (20, 44, 76, 112),
        enc_blocks: Tuple[int, int, int, int] = (1, 2, 2, 2),
        dec_blocks: Tuple[int, int, int] = (2, 2, 1),
    ):
        super().__init__()
        c0, c1, c2, c3 = widths
        eb0, eb1, eb2, eb3 = enc_blocks
        db2, db1, db0 = dec_blocks

        # 11-ch physics-guided input: I (3) + min_c (1) + range_c (1) + P8 (3) + (I - P8) (3)
        self.stem = nn.Conv2d(11, c0, 3, padding=1)
        self.enc0 = nn.Sequential(*[FastResBlock(c0) for _ in range(eb0)])
        self.ds1 = DepthwiseDownsample(c0, c1)
        self.enc1 = nn.Sequential(*[ORMBlock(c1) for _ in range(eb1)])
        self.ds2 = DepthwiseDownsample(c1, c2)
        self.enc2 = nn.Sequential(*[ORMBlock(c2) for _ in range(eb2)])
        self.ds3 = DepthwiseDownsample(c2, c3)
        self.bottleneck = nn.Sequential(
            *[ORMBlock(c3) for _ in range(eb3)],
            SpectralContextBlock(c3),
        )

        self.dec2_merge = nn.Conv2d(c3 + c2, c2, 1)
        self.dec2 = nn.Sequential(*[ORMBlock(c2) for _ in range(db2)])

        # Explicit full-spectrum optical head at H/4: 3 bias O + 9 M0 + 27 A_1..3
        self.opt_head = nn.Conv2d(c2, 3 + 9 + 9 * len(STRIDES), 1)
        nn.init.zeros_(self.opt_head.weight)
        nn.init.zeros_(self.opt_head.bias)

        self.dec1_merge = nn.Conv2d(c2 + c1, c1, 1)
        self.dec1 = nn.Sequential(*[ORMBlock(c1) for _ in range(db1)])

        # Full-res skip merge includes dec1 upsampled + enc0 + optical reconstruction Y_opt (3 ch)
        self.dec0_merge = nn.Conv2d(c1 + c0 + 3, c0, 1)
        self.dec0 = nn.Sequential(*[FastResBlock(c0) for _ in range(db0)])
        self.out_head = nn.Conv2d(c0, 3, 3, padding=1)
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)

    def _pad_to_8(self, image: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        _, _, h, w = image.shape
        pad_h = (8 - h % 8) % 8
        pad_w = (8 - w % 8) % 8
        if pad_h == 0 and pad_w == 0:
            return image, h, w
        mode = "reflect" if (h > pad_h and w > pad_w) else "replicate"
        return F.pad(image, (0, pad_w, 0, pad_h), mode=mode), h, w

    def _physics_input(self, padded: torch.Tensor) -> torch.Tensor:
        dark = padded.min(dim=1, keepdim=True).values
        bright = padded.max(dim=1, keepdim=True).values
        span = bright - dark
        blur8 = _resize(F.avg_pool2d(padded, 8), padded.shape[-2:])
        local_contrast = padded - blur8
        return torch.cat((padded, dark, span, blur8, local_contrast), dim=1)

    def forward_components(self, image: torch.Tensor):
        padded, orig_h, orig_w = self._pad_to_8(image)
        phys_in = self._physics_input(padded)

        f0 = self.enc0(self.stem(phys_in))
        f1 = self.enc1(self.ds1(f0))
        f2 = self.enc2(self.ds2(f1))
        f3 = self.bottleneck(self.ds3(f2))

        d2 = self.dec2(self.dec2_merge(torch.cat((_resize(f3, f2.shape[-2:]), f2), dim=1)))
        opt_coeff = self.opt_head(d2).float()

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

            y_opt = img32 + base_corr + bias + detail

        d1 = self.dec1(self.dec1_merge(torch.cat((_resize(d2, f1.shape[-2:]), f1), dim=1)))
        y_opt_feat = y_opt.clamp(-0.5, 1.5).to(d1.dtype)
        d0 = self.dec0(self.dec0_merge(torch.cat((_resize(d1, f0.shape[-2:]), f0, y_opt_feat), dim=1)))
        r_fine = self.out_head(d0).float()
        out = y_opt + r_fine

        return (
            out[..., :orig_h, :orig_w],
            (base_corr + bias)[..., :orig_h, :orig_w],
            detail[..., :orig_h, :orig_w],
            r_fine[..., :orig_h, :orig_w],
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        out, _, _, _ = self.forward_components(image)
        return out


class GlobalToneHead(nn.Module):
    """Per-image global exposure gamma, 3x3 color matrix, and bias predictor."""

    def __init__(self, bottleneck_ch: int):
        super().__init__()
        in_dim = bottleneck_ch * 2 + 8
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 13),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, f3: torch.Tensor, padded: torch.Tensor):
        gap = f3.mean(dim=(-2, -1))
        gmp = f3.amax(dim=(-2, -1))
        s_mean = padded.mean(dim=(-2, -1))
        s_std = padded.std(dim=(-2, -1), unbiased=False)
        dark_m = padded.amin(dim=1, keepdim=True).mean(dim=(-2, -1))
        bright_m = padded.amax(dim=1, keepdim=True).mean(dim=(-2, -1))
        desc = torch.cat((gap, gmp, s_mean, s_std, dark_m, bright_m), dim=1).float()
        raw = self.mlp(desc)
        d_mg = (0.8 * raw[:, :9].tanh()).view(-1, 3, 3, 1, 1)
        gamma = torch.exp(0.5 * raw[:, 9:10].tanh()).view(-1, 1, 1, 1)
        b_g = (0.3 * raw[:, 10:13].tanh()).view(-1, 3, 1, 1)
        return d_mg, gamma, b_g


class ORMv5HINEnhancer(nn.Module):
    """Half-Instance Norm ORM enhancer with GlobalToneHead and HalfResRefine."""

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
        self.enc1 = nn.Sequential(*[ORMBlock(c1, use_hin=True) for _ in range(b1)])
        self.ds1 = DepthwiseDownsample(c1, c2)
        self.enc2 = nn.Sequential(*[ORMBlock(c2, use_hin=True) for _ in range(b2)])
        self.ds2 = DepthwiseDownsample(c2, c3)
        self.bottleneck = nn.Sequential(
            *[ORMBlock(c3, use_hin=True) for _ in range(b3)],
            SpectralContextBlock(c3),
        )
        self.global_tone = GlobalToneHead(c3)

        self.dec2_merge = nn.Conv2d(c3 + c2, c2, 1)
        self.dec2 = nn.Sequential(*[ORMBlock(c2, use_hin=True) for _ in range(b2)])
        self.dec1_merge = nn.Conv2d(c2 + c1, c1, 1)
        self.dec1 = nn.Sequential(*[ORMBlock(c1, use_hin=True) for _ in range(b1)])

        # 39 optical channels: 3 bias O + 9 base M0 + 27 detail A_k
        self.opt_head = nn.Conv2d(c1, 3 + 9 + 9 * len(STRIDES), 1)
        nn.init.zeros_(self.opt_head.weight)
        nn.init.zeros_(self.opt_head.bias)

        # Half-resolution (H/2) detail refinement branch -> PixelShuffle(2)
        self.half_shallow = nn.Conv2d(3, 24, 3, stride=2, padding=1)
        self.half_merge = nn.Conv2d(c1 + 24, 24, 1)
        self.half_block = ORMBlock(24, use_hin=True)
        self.half_head = nn.Conv2d(24, 12, 1)
        nn.init.zeros_(self.half_head.weight)
        nn.init.zeros_(self.half_head.bias)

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

        d_mg, gamma, b_g = self.global_tone(f3, padded)

        d2 = self.dec2(self.dec2_merge(torch.cat((_resize(f3, f2.shape[-2:]), f2), dim=1)))
        d1 = self.dec1(self.dec1_merge(torch.cat((_resize(d2, f1.shape[-2:]), f1), dim=1)))

        opt_coeff = self.opt_head(d1).float()

        h_feat = self.half_shallow(padded)
        h_fused = self.half_block(self.half_merge(torch.cat((_resize(d1, h_feat.shape[-2:]), h_feat), dim=1)))
        r_half = F.pixel_shuffle(self.half_head(h_fused).float(), 2)

        with torch.amp.autocast(device_type=image.device.type, enabled=False):
            img32 = padded.float()
            size = img32.shape[-2:]
            p2 = _resize(F.avg_pool2d(img32, 2), size)
            p4 = _resize(F.avg_pool2d(img32, 4), size)
            p8 = _resize(F.avg_pool2d(img32, 8), size)
            bands = (img32 - p2, p2 - p4, p4 - p8)

            p8_c = p8.clamp(1e-4, 1.0)
            p8_tone = p8 + (p8_c.pow(gamma) - p8_c) + (d_mg * p8[:, None]).sum(dim=2) + b_g

            bias = _resize(opt_coeff[:, :3], size)
            m0 = (MAX_GAIN * _resize(opt_coeff[:, 3:12], size).tanh()).unflatten(1, (3, 3))
            base_corr = (p8_tone - p8) + (m0 * p8_tone[:, None]).sum(dim=2)

            detail = torch.zeros_like(img32)
            for band, weights in zip(bands, opt_coeff[:, 12:].split(9, dim=1)):
                mat = (MAX_GAIN * _resize(weights, size).tanh()).unflatten(1, (3, 3))
                detail = detail + (mat * band[:, None]).sum(dim=2)

            coarse = img32 + base_corr + bias + detail + r_half
            polish = self.polish(img32, coarse.clamp(-0.5, 1.5)).float()
            out = coarse + polish

        return (
            out[..., :orig_h, :orig_w],
            (base_corr + bias)[..., :orig_h, :orig_w],
            detail[..., :orig_h, :orig_w],
            (r_half + polish)[..., :orig_h, :orig_w],
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        out, _, _, _ = self.forward_components(image)
        return out


class MSORMBlock(nn.Module):
    """Multi-scale SimpleGate depthwise ORM block (GroupNorm-only, BF16-safe, LayerScale)."""

    def __init__(self, channels: int, expand: float = 1.25):
        super().__init__()
        hidden = max(channels, int(round(channels * expand)))
        groups = 4 if channels % 4 == 0 else (2 if channels % 2 == 0 else 1)
        self.norm1 = nn.GroupNorm(groups, channels)
        self.pw1 = nn.Conv2d(channels, channels * 2, 1)
        self.dw3 = nn.Conv2d(channels * 2, channels * 2, 3, padding=1, groups=channels * 2)
        self.dw5_dil = nn.Conv2d(channels * 2, channels * 2, 3, padding=2, dilation=2, groups=channels * 2)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, max(8, channels // 4), 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(max(8, channels // 4), channels, 1),
            nn.Sigmoid(),
        )
        self.pw2 = nn.Conv2d(channels, channels, 1)
        self.gamma1 = nn.Parameter(torch.full((1, channels, 1, 1), 1e-2))

        self.norm2 = nn.GroupNorm(groups, channels)
        self.ffn1 = nn.Conv2d(channels, hidden * 2, 1)
        self.ffn2 = nn.Conv2d(hidden, channels, 1)
        self.gamma2 = nn.Parameter(torch.full((1, channels, 1, 1), 1e-2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pw1(self.norm1(x))
        ms = self.dw3(h) + self.dw5_dil(h)
        u, v = ms.chunk(2, dim=1)
        h = u * F.silu(v)
        h = self.pw2(h * self.se(h))
        x = x + self.gamma1 * h

        f1, f2 = self.ffn1(self.norm2(x)).chunk(2, dim=1)
        x = x + self.gamma2 * self.ffn2(f1 * F.silu(f2))
        return x


class ORMv5PlusEnhancer(nn.Module):
    """Flagship lightweight ORM-UIE v5.1 enhancer (<0.38M params, <2.0G 2xMACs FLOPs).

    Combines:
    - BF16-safe GroupNorm Multi-Scale Gated Depthwise ORM blocks (MSORMBlock)
    - Bottleneck 2D DCT-II SpectralContextBlock (cuFFT-free global mixing)
    - Safe FP32 GlobalToneHead (per-image gamma + 3x3 global color matrix + bias)
    - 4-band physics-grounded optical pyramid (O, M0, A_1..A_3)
    - Half-resolution (H/2) detail refinement branch + Full-resolution residual polish
    """

    def __init__(
        self,
        widths: Tuple[int, int, int] = (36, 56, 80),
        blocks: Tuple[int, int, int] = (2, 2, 3),
        half_ch: int = 20,
        polish_hidden: int = 16,
    ):
        super().__init__()
        c1, c2, c3 = widths
        b1, b2, b3 = blocks
        in_ch = 3 * TILE * TILE + 6  # 48 packed + 3 global mean + 3 global std = 54

        self.stem = nn.Conv2d(in_ch, c1, 3, padding=1)
        self.enc1 = nn.Sequential(*[MSORMBlock(c1, expand=1.25) for _ in range(b1)])
        self.ds1 = DepthwiseDownsample(c1, c2)
        self.enc2 = nn.Sequential(*[MSORMBlock(c2, expand=1.25) for _ in range(b2)])
        self.ds2 = DepthwiseDownsample(c2, c3)
        self.bottleneck = nn.Sequential(
            *[MSORMBlock(c3, expand=1.25) for _ in range(b3)],
            SpectralContextBlock(c3),
        )
        self.global_tone = GlobalToneHead(c3)

        self.dec2_merge = nn.Conv2d(c3 + c2, c2, 1)
        self.dec2 = nn.Sequential(*[MSORMBlock(c2, expand=1.25) for _ in range(b2)])
        self.dec1_merge = nn.Conv2d(c2 + c1, c1, 1)
        self.dec1 = nn.Sequential(*[MSORMBlock(c1, expand=1.25) for _ in range(b1)])

        # 39 optical channels: 3 bias O + 9 base M0 + 27 detail A_k (3 bands x 3x3)
        self.opt_head = nn.Conv2d(c1, 3 + 9 + 9 * len(STRIDES), 1)
        nn.init.zeros_(self.opt_head.weight)
        nn.init.zeros_(self.opt_head.bias)

        # Sub-pixel structural residual head (48 -> 3 x 4 x 4)
        self.sub_head = nn.Conv2d(c1, 3 * TILE * TILE, 1)
        nn.init.zeros_(self.sub_head.weight)
        nn.init.zeros_(self.sub_head.bias)

        # Half-resolution (H/2) detail refinement branch -> PixelShuffle(2)
        self.half_shallow = nn.Sequential(
            nn.Conv2d(3, half_ch, 3, stride=2, padding=1),
            nn.SiLU(inplace=True),
        )
        self.half_merge = nn.Conv2d(c1 + half_ch, half_ch, 1)
        self.half_block = MSORMBlock(half_ch, expand=1.25)
        self.half_head = nn.Conv2d(half_ch, 12, 1)
        nn.init.zeros_(self.half_head.weight)
        nn.init.zeros_(self.half_head.bias)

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

        d_mg, gamma, b_g = self.global_tone(f3, padded)

        d2 = self.dec2(self.dec2_merge(torch.cat((_resize(f3, f2.shape[-2:]), f2), dim=1)))
        d1 = self.dec1(self.dec1_merge(torch.cat((_resize(d2, f1.shape[-2:]), f1), dim=1)))

        opt_coeff = self.opt_head(d1).float()
        r_sub = F.pixel_shuffle(self.sub_head(d1).float(), TILE)

        h_feat = self.half_shallow(padded)
        h_fused = self.half_block(self.half_merge(torch.cat((_resize(d1, h_feat.shape[-2:]), h_feat), dim=1)))
        r_half = F.pixel_shuffle(self.half_head(h_fused).float(), 2)

        with torch.amp.autocast(device_type=image.device.type, enabled=False):
            img32 = padded.float()
            size = img32.shape[-2:]
            p2 = _resize(F.avg_pool2d(img32, 2), size)
            p4 = _resize(F.avg_pool2d(img32, 4), size)
            p8 = _resize(F.avg_pool2d(img32, 8), size)
            bands = (img32 - p2, p2 - p4, p4 - p8)

            # Safe global exposure & color pre-correction on low-frequency base band
            p8_c = p8.clamp(1e-3, 1.0)
            gamma_safe = gamma.clamp(0.55, 1.80)
            p8_tone = p8 + (p8_c.pow(gamma_safe) - p8_c) + (d_mg * p8[:, None]).sum(dim=2) + b_g

            bias = _resize(opt_coeff[:, :3], size)
            m0 = (MAX_GAIN * _resize(opt_coeff[:, 3:12], size).tanh()).unflatten(1, (3, 3))
            base_corr = (p8_tone - p8) + (m0 * p8_tone[:, None]).sum(dim=2)

            detail = torch.zeros_like(img32)
            for band, weights in zip(bands, opt_coeff[:, 12:].split(9, dim=1)):
                mat = (MAX_GAIN * _resize(weights, size).tanh()).unflatten(1, (3, 3))
                detail = detail + (mat * band[:, None]).sum(dim=2)

            coarse = img32 + base_corr + bias + detail + r_sub + r_half
            polish = self.polish(img32, coarse.clamp(-0.5, 1.5)).float()
            out = coarse + polish

        return (
            out[..., :orig_h, :orig_w],
            (base_corr + bias)[..., :orig_h, :orig_w],
            detail[..., :orig_h, :orig_w],
            (r_sub + r_half + polish)[..., :orig_h, :orig_w],
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        out, _, _, _ = self.forward_components(image)
        return out


class FastMSBlock(nn.Module):
    """Fast channel-split multi-scale SwiGLU depthwise block (BF16-safe GroupNorm + LayerScale).

    Splits channels into local 3x3 and dilated 3x3 (d=2) depthwise paths (or pure 3x3 when
    use_multiscale=False) to match wide receptive fields with ~2x lower kernel-launch overhead.
    """

    def __init__(self, channels: int, expand: float = 2.0, use_multiscale: bool = True):
        super().__init__()
        hidden = max(channels, int(round(channels * expand)))
        # Ensure hidden is even for channel split
        hidden = hidden + (hidden % 2)
        groups = 4 if channels % 4 == 0 else (2 if channels % 2 == 0 else 1)
        self.use_multiscale = use_multiscale
        self.norm = nn.GroupNorm(groups, channels)
        self.pw_in = nn.Conv2d(channels, hidden * 2, 1)
        if use_multiscale:
            half = hidden
            self.dw_local = nn.Conv2d(half, half, 3, padding=1, groups=half)
            self.dw_wide = nn.Conv2d(half, half, 3, padding=2, dilation=2, groups=half)
        else:
            self.dw_single = nn.Conv2d(hidden * 2, hidden * 2, 3, padding=1, groups=hidden * 2)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(hidden, max(8, hidden // 4), 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(max(8, hidden // 4), hidden, 1),
            nn.Sigmoid(),
        )
        self.pw_out = nn.Conv2d(hidden, channels, 1)
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), 1e-2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pw_in(self.norm(x))
        if self.use_multiscale:
            u, v = h.chunk(2, dim=1)
            u = self.dw_local(u)
            v = self.dw_wide(v)
            h = u * F.silu(v)
        else:
            u, v = self.dw_single(h).chunk(2, dim=1)
            h = u * F.silu(v)
        h = self.pw_out(h * self.se(h))
        return x + self.gamma * h


class ORMv5GoldEnhancer(nn.Module):
    """Gold-standard physics-dominant ORM-UIE enhancer (<0.38M params, <1.4G 2xMACs, ~5ms A100).

    Explicit reconstruction equation:
        Y = T_global(P8) + M0 * T_global(P8) + O
            + sum_{k=1..3} A_k * B_k(I)
            + R_refine(I, Y_opt)    [single bounded high-frequency residual polish, |R| <= 0.25]

    Supports clean single-factor ablation switches for Reviewer-proof attribution:
        use_optical, use_global_tone, use_spectral, use_multiscale, use_refine
    """

    def __init__(
        self,
        widths: Tuple[int, int, int] = (40, 64, 92),
        blocks: Tuple[int, int, int] = (2, 2, 3),
        half_ch: int = 20,
        polish_hidden: int = 16,
        use_optical: bool = True,
        use_global_tone: bool = True,
        use_spectral: bool = True,
        use_multiscale: bool = True,
        use_refine: bool = True,
        refine_bound: float = 0.25,
    ):
        super().__init__()
        c1, c2, c3 = widths
        b1, b2, b3 = blocks
        self.use_optical = use_optical
        self.use_global_tone = use_global_tone and use_optical
        self.use_spectral = use_spectral
        self.use_multiscale = use_multiscale
        self.use_refine = use_refine
        self.refine_bound = float(refine_bound)

        in_ch = 3 * TILE * TILE + 6  # 48 packed + 3 global mean + 3 global std = 54
        self.stem = nn.Conv2d(in_ch, c1, 3, padding=1)
        self.enc1 = nn.Sequential(*[FastMSBlock(c1, expand=1.5, use_multiscale=use_multiscale) for _ in range(b1)])
        self.ds1 = DepthwiseDownsample(c1, c2)
        self.enc2 = nn.Sequential(*[FastMSBlock(c2, expand=1.5, use_multiscale=use_multiscale) for _ in range(b2)])
        self.ds2 = DepthwiseDownsample(c2, c3)

        bneck_layers = [FastMSBlock(c3, expand=1.5, use_multiscale=use_multiscale) for _ in range(b3)]
        if use_spectral:
            bneck_layers.append(SpectralContextBlock(c3))
        self.bottleneck = nn.Sequential(*bneck_layers)

        self.global_tone = GlobalToneHead(c3) if self.use_global_tone else None

        self.dec2_merge = nn.Conv2d(c3 + c2, c2, 1)
        self.dec2 = nn.Sequential(*[FastMSBlock(c2, expand=1.5, use_multiscale=use_multiscale) for _ in range(b2)])
        self.dec1_merge = nn.Conv2d(c2 + c1, c1, 1)
        self.dec1 = nn.Sequential(*[FastMSBlock(c1, expand=1.5, use_multiscale=use_multiscale) for _ in range(b1)])

        if use_optical:
            # 39 optical channels: 3 bias O + 9 base M0 + 27 detail A_k (3 bands x 3x3)
            self.opt_head = nn.Conv2d(c1, 3 + 9 + 9 * len(STRIDES), 1)
            nn.init.zeros_(self.opt_head.weight)
            nn.init.zeros_(self.opt_head.bias)
            self.direct_head = None
        else:
            # Ablation A0: pure U-Net pixel residual head (PixelShuffle(4)) without optical pyramid
            self.opt_head = None
            self.direct_head = nn.Conv2d(c1, 3 * TILE * TILE, 1)
            nn.init.zeros_(self.direct_head.weight)
            nn.init.zeros_(self.direct_head.bias)

        if use_refine:
            # Single unified bounded high-frequency refinement head: H/2 shallow fuse -> full-res polish
            self.half_shallow = nn.Sequential(
                nn.Conv2d(3, half_ch, 3, stride=2, padding=1),
                nn.SiLU(inplace=True),
            )
            self.half_merge = nn.Conv2d(c1 + half_ch, half_ch, 1)
            self.half_block = FastMSBlock(half_ch, expand=1.5, use_multiscale=use_multiscale)
            self.half_head = nn.Conv2d(half_ch, 12, 1)
            nn.init.zeros_(self.half_head.weight)
            nn.init.zeros_(self.half_head.bias)
            self.polish = FullResPolish(hidden=polish_hidden)
        else:
            self.half_shallow = None
            self.half_merge = None
            self.half_block = None
            self.half_head = None
            self.polish = None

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

        with torch.amp.autocast(device_type=image.device.type, enabled=False):
            img32 = padded.float()
            size = img32.shape[-2:]

            if self.use_optical:
                opt_coeff = self.opt_head(d1).float()
                p2 = _resize(F.avg_pool2d(img32, 2), size)
                p4 = _resize(F.avg_pool2d(img32, 4), size)
                p8 = _resize(F.avg_pool2d(img32, 8), size)
                bands = (img32 - p2, p2 - p4, p4 - p8)

                if self.global_tone is not None:
                    d_mg, gamma, b_g = self.global_tone(f3, padded)
                    p8_c = p8.clamp(1e-3, 1.0)
                    gamma_safe = gamma.clamp(0.55, 1.80)
                    p8_tone = p8 + (p8_c.pow(gamma_safe) - p8_c) + (d_mg * p8[:, None]).sum(dim=2) + b_g
                else:
                    p8_tone = p8

                bias = _resize(opt_coeff[:, :3], size)
                m0 = (MAX_GAIN * _resize(opt_coeff[:, 3:12], size).tanh()).unflatten(1, (3, 3))
                base_corr = (p8_tone - p8) + (m0 * p8_tone[:, None]).sum(dim=2)

                detail = torch.zeros_like(img32)
                for band, weights in zip(bands, opt_coeff[:, 12:].split(9, dim=1)):
                    mat = (MAX_GAIN * _resize(weights, size).tanh()).unflatten(1, (3, 3))
                    detail = detail + (mat * band[:, None]).sum(dim=2)

                y_opt = img32 + base_corr + bias + detail
            else:
                direct_res = F.pixel_shuffle(self.direct_head(d1).float(), TILE)
                base_corr = direct_res
                bias = torch.zeros_like(img32)
                detail = torch.zeros_like(img32)
                y_opt = img32 + direct_res

            if self.use_refine:
                h_feat = self.half_shallow(padded)
                h_fused = self.half_block(self.half_merge(torch.cat((_resize(d1, h_feat.shape[-2:]), h_feat), dim=1)))
                r_half = F.pixel_shuffle(self.half_head(h_fused).float(), 2)
                r_polish = self.polish(img32, (y_opt + r_half).clamp(-0.5, 1.5)).float()
                r_refine = self.refine_bound * torch.tanh((r_half + r_polish) / self.refine_bound)
            else:
                r_refine = torch.zeros_like(img32)

            out = y_opt + r_refine

        return (
            out[..., :orig_h, :orig_w],
            (base_corr + bias)[..., :orig_h, :orig_w],
            detail[..., :orig_h, :orig_w],
            r_refine[..., :orig_h, :orig_w],
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        out, _, _, _ = self.forward_components(image)
        return out


def build_v5_model(variant: str = "v5_gold", **kwargs) -> nn.Module:
    if variant == "v5_base":
        return ORMv5Enhancer(widths=(48, 72, 96), blocks=(2, 2, 2), polish_hidden=16)
    if variant == "v5_wide":
        return ORMv5Enhancer(widths=(52, 80, 104), blocks=(2, 2, 2), polish_hidden=16)
    if variant == "v5_hin":
        return ORMv5HINEnhancer(widths=(48, 72, 96), blocks=(2, 2, 2), polish_hidden=16)
    if variant == "v5_plus":
        return ORMv5PlusEnhancer(widths=(36, 56, 80), blocks=(2, 2, 3), half_ch=20, polish_hidden=16)
    if variant == "v5_gold":
        return ORMv5GoldEnhancer(widths=(40, 64, 92), blocks=(2, 2, 3), half_ch=20, polish_hidden=16, **kwargs)
    if variant == "v6_pro":
        return ORMv6Enhancer(widths=(20, 44, 76, 112), enc_blocks=(1, 2, 2, 2), dec_blocks=(2, 2, 1))
    raise ValueError(f"Unknown v5/v6 variant: {variant}")
