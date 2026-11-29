"""Untrained minimal fidelity-oriented patch for the uploaded Multiband model.
Keep coefficient backbone and original input bands; add affine gain and a learned
full-resolution residual via pixel shuffle. No performance improvement claimed.
"""
from __future__ import annotations
import copy
import math
from typing import Mapping
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from original_model import MultibandEnhancer, resize, TILE, STRIDES, MAX_GAIN


class CompactFidelityEnhancer(MultibandEnhancer):
    def __init__(self, affine: bool=True, residual: bool=True, gmax: float=4.0):
        super().__init__()
        if gmax <= 1 or not math.isfinite(gmax):
            raise ValueError('gmax must be finite and >1')
        self.affine, self.residual, self.gmax = affine,residual,gmax
        channels = 30 + 3*int(affine) + 48*int(residual)
        self.head[-1] = nn.Conv2d(64,channels,1)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def corrections(self, image: Tensor):
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError('Expected NCHW RGB input')
        if min(image.shape[-2:]) < 8 or any(s%4 for s in image.shape[-2:]):
            raise ValueError('H,W must be >=8 and divisible by 4')
        packed = F.pixel_unshuffle(image,TILE)
        mean = packed.unflatten(1,(3,TILE*TILE)).mean(2)
        scene = mean.mean((-2,-1),keepdim=True).expand_as(mean)
        local = self.local(self.stem(torch.cat((2*packed-1,2*scene-1),1)))
        context = self.context(self.down(local))
        context = context + self.summary(context)
        coeff = self.head(torch.cat((local,resize(context,local.shape[-2:])),1)).float()
        size = image.shape[-2:]
        color = resize(coeff[:,:3],size)
        detail = torch.zeros_like(image)
        fine = image
        for stride,w in zip(STRIDES,coeff[:,3:30].split(9,1)):
            blur = resize(F.avg_pool2d(image,stride),size)
            band = fine-blur
            matrix = (MAX_GAIN*resize(w,size).tanh()).unflatten(1,(3,3))
            detail = detail+(matrix*band[:,None]).sum(2)
            fine = blur
        cursor = 30
        if self.affine:
            log_gain = math.log(self.gmax)*resize(coeff[:,cursor:cursor+3],size).tanh()
            color = color+log_gain.exp().sub(1)*image
            cursor += 3
        if self.residual:
            # Reordering, not high-resolution 48-channel convolution.
            detail = detail+F.pixel_shuffle(coeff[:,cursor:cursor+48],4)
        return color,detail

    def load_archived(self, state: Mapping[str,Tensor]):
        migrated = dict(state)
        for suffix in ('weight','bias'):
            key='head.2.'+suffix
            old=state[key]
            new=torch.zeros_like(self.state_dict()[key])
            new[:30]=old
            migrated[key]=new
        return self.load_state_dict(migrated,strict=True)


class RepDepthwise(nn.Module):
    """Parallel LINEAR depthwise branches BEFORE the original GN/SiLU.
    Exact fusion keeps the original 3x3 convolution's dilation and groups.
    """
    def __init__(self, old: nn.Conv2d):
        super().__init__()
        if old.groups != old.in_channels or old.out_channels != old.in_channels:
            raise ValueError('Expected channel-preserving depthwise convolution')
        if old.kernel_size != (3,3) or old.stride != (1,1):
            raise ValueError('Expected stride-1 3x3 depthwise convolution')
        self.conv3=copy.deepcopy(old)
        self.conv1=nn.Conv2d(old.in_channels,old.out_channels,1,groups=old.groups,
                             device=old.weight.device,dtype=old.weight.dtype)
        nn.init.zeros_(self.conv1.weight); nn.init.zeros_(self.conv1.bias)
        # main+identity matches old at insertion, even for pretrained weights.
        with torch.no_grad():
            self.conv3.weight[:,:,1,1].sub_(1)

    def forward(self,x):
        return self.conv3(x)+self.conv1(x)+x

    @torch.no_grad()
    def fused(self):
        conv=copy.deepcopy(self.conv3)
        conv.weight[:,:,1,1].add_(self.conv1.weight[:,:,0,0]+1)
        conv.bias.add_(self.conv1.bias)
        return conv


def add_training_reparam(model: nn.Module):
    for branch in (model.local,model.context):
        for block in branch:
            if isinstance(block.depth,nn.Conv2d):
                block.depth=RepDepthwise(block.depth)
    return model


def fuse_for_deployment(model: nn.Module):
    output=copy.deepcopy(model)
    for branch in (output.local,output.context):
        for block in branch:
            if isinstance(block.depth,RepDepthwise):
                block.depth=block.depth.fused()
    return output.eval()

