"""A0 with an optional stationary RGB pyramid and diagnostic component access."""
import math

import torch
from torch.nn import functional as F

from original_model import MAX_GAIN, STRIDES, TILE, WIDTH, ConvBlock, MultibandEnhancer, resize
from orm_model import pad_grid


def stationary_bands(image):
    kernel = image.new_tensor([1, 4, 6, 4, 1]) / 16
    previous = image
    for dilation in (1, 2, 4):
        radius = 2 * dilation
        horizontal = F.conv2d(F.pad(previous, (radius, radius, 0, 0), mode="replicate"),
                              kernel.view(1, 1, 1, 5).expand(3, -1, -1, -1),
                              groups=3, dilation=(1, dilation))
        blur = F.conv2d(F.pad(horizontal, (0, 0, radius, radius), mode="replicate"),
                        kernel.view(1, 1, 5, 1).expand(3, -1, -1, -1),
                        groups=3, dilation=(dilation, 1))
        yield previous - blur
        previous = blur


def pooled_bands(image):
    previous = image
    for stride in STRIDES:
        blur = resize(F.avg_pool2d(image, stride), image.shape[-2:])
        yield previous - blur
        previous = blur


class Enhancer(MultibandEnhancer):
    def __init__(self, stationary=False, capacity_control=False):
        super().__init__()
        self.stationary = stationary
        if capacity_control:
            extra = ConvBlock(WIDTH)
            torch.nn.init.zeros_(extra.mix.weight)
            torch.nn.init.zeros_(extra.mix.bias)
            self.local.append(extra)

    def coefficients(self, image):
        packed = F.pixel_unshuffle(image, TILE)
        scene = packed.unflatten(1, (3, TILE ** 2)).mean(dim=2)
        scene = scene.mean(dim=(-2, -1), keepdim=True).expand_as(scene)
        local = self.local(self.stem(torch.cat((2 * packed - 1, 2 * scene - 1), dim=1)))
        context = self.context(self.down(local))
        context = context + self.summary(context)
        return self.head(torch.cat((local, resize(context, local.shape[-2:])), dim=1))

    def decode(self, image, fields, bands=None):
        color, matrices = fields[:, :3], fields[:, 3:]
        if bands is None:
            bands = stationary_bands(image) if self.stationary else pooled_bands(image)
        detail = torch.zeros_like(image)
        for band, matrix in zip(bands, matrices.split(9, dim=1)):
            detail = detail + (matrix.unflatten(1, (3, 3)) * band[:, None]).sum(dim=2)
        return color, detail

    def fields(self, image):
        coarse = self.coefficients(image)
        with torch.autocast(image.device.type, enabled=False):
            fine = resize(coarse.float(), image.shape[-2:])
            return torch.cat((fine[:, :3], MAX_GAIN * fine[:, 3:].tanh()), dim=1)

    def corrections(self, image):
        fields = self.fields(image)
        with torch.autocast(image.device.type, enabled=False):
            return self.decode(image.float(), fields)


def components(model, image, variant):
    """Frozen D0 correction components and matching full-resolution coefficient fields."""
    height, width = image.shape[-2:]
    raw = pad_grid(image)
    if variant == "A0":
        fields = model.fields(raw)
        color, detail = model.decode(raw, fields)
        reference = model(raw)
    else:
        saved = []
        with model.head.register_forward_hook(lambda module, inputs, output: saved.append(output)):
            reference = model(raw)
        fine = resize(saved[0].float(), raw.shape[-2:])
        gain, offset = fine[:, :6].chunk(2, dim=1)
        gain = torch.exp(math.log(model.gmax) * gain.tanh())
        adjusted = gain * raw + offset
        color, detail = adjusted - raw, reference - adjusted
        fields = torch.cat((gain, offset, MAX_GAIN * fine[:, 6:].tanh()), dim=1)
    return tuple(value[..., :height, :width] for value in (reference, color, detail, fields))


def shift(image, dy, dx):
    """Integer shift with replicated edges and no wrapped coordinates."""
    height, width = image.shape[-2:]
    y = (torch.arange(height, device=image.device) - dy).clamp(0, height - 1)
    x = (torch.arange(width, device=image.device) - dx).clamp(0, width - 1)
    return image.index_select(-2, y).index_select(-1, x)


def overlap(reference, shifted, dy, dx, trim=0):
    if reference.shape != shifted.shape:
        raise ValueError("Shift comparison requires equal tensor shapes")
    height, width = reference.shape[-2:]
    y0, y1 = max(0, -dy) + trim, height - max(0, dy) - trim
    x0, x1 = max(0, -dx) + trim, width - max(0, dx) - trim
    if y1 <= y0 or x1 <= x0:
        raise ValueError("Empty valid overlap")
    return reference[..., y0:y1, x0:x1], shifted[..., y0+dy:y1+dy, x0+dx:x1+dx]


def equivariance(reference, shifted, dy, dx, trim=0):
    first, second = overlap(reference, shifted, dy, dx, trim)
    return (first - second).abs().mean()

