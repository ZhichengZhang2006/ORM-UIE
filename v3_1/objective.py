"""The registered v3.1 training recipes and shared-head gradient budget."""
import math

import torch
from torch.nn import functional as F

from fidelity_objective import AdaptiveFidelityLoss
from original_loss import local_ssim


def gradients(pixel, structural, shared):
    p, s = [torch.autograd.grad(term, shared, retain_graph=True)[0].detach().float().flatten()
            for term in (pixel, structural)]
    gp, gs = p.norm().item(), s.norm().item()
    if not (math.isfinite(gp) and math.isfinite(gs)):
        return None, None, None
    cosine = (torch.dot(p / gp, s / gs).item() if min(gp, gs) > 1e-12 else None)
    return gp, gs, cosine


def structural_loss(prediction, target):
    prediction = prediction.clamp(0, 1)
    scales = [(prediction, target)]
    scales.extend((F.avg_pool2d(prediction, s), F.avg_pool2d(target, s)) for s in (2, 4))
    return 1 - torch.stack([local_ssim(p, t) for p, t in scales]).mean()


class Recipe:
    def __init__(self, name, scratch):
        self.name = name
        self.start, self.end = (5000, 15000) if scratch else (1000, 3000)
        self.legacy = AdaptiveFidelityLoss() if name == 'E0' else None
        self.pixel_ema = self.structure_ema = None
        self.weight, self.invalid = 0., 0

    def state_dict(self):
        return {'legacy': self.legacy.state_dict() if self.legacy else None,
                'pixel_ema': self.pixel_ema, 'structure_ema': self.structure_ema,
                'weight': self.weight, 'invalid': self.invalid}

    def load_state_dict(self, state):
        if self.legacy:
            self.legacy.load_state_dict(state['legacy'])
        self.pixel_ema, self.structure_ema = state['pixel_ema'], state['structure_ema']
        self.weight, self.invalid = state['weight'], state['invalid']

    def __call__(self, prediction, target, shared, step, first):
        prediction, target = prediction.float(), target.float()
        mse = (prediction - target).square().mean((1, 2, 3))
        stat = first and step % 100 == 0
        details = {}
        if self.legacy:
            # Do not alter the archived objective/refresh cadence.
            loss, terms = self.legacy(prediction, target, shared, step - 1)
            if stat:
                gp, gs, cosine = gradients((mse + 1e-6).log().mean(),
                                           1 - local_ssim(prediction.clamp(0, 1), target), shared)
                details.update(gp=gp, gs=gs, cosine=cosine,
                               weighted_ratio=terms['ssim_weight'] * gs / gp if gp and gs else None)
            return loss, mse.detach().mean(), {**terms, **details}
        pixel = mse.mean() if self.name == 'E2' else (mse + 1e-4).log().mean()
        if self.name == 'E1':
            return pixel, mse.detach().mean(), {'weight': 0.}
        rho = .25 * max(0., min(1., (step - self.start) / (self.end - self.start)))
        structural = structural_loss(prediction, target) if rho or stat else None
        if stat:
            gp, gs, cosine = gradients(pixel, structural, shared)
            valid = gp is not None and min(gp, gs) > 1e-12
            if valid:
                self.pixel_ema = gp if self.pixel_ema is None else .95 * self.pixel_ema + .05 * gp
                self.structure_ema = gs if self.structure_ema is None else .95 * self.structure_ema + .05 * gs
                self.invalid = 0
            elif rho:
                self.invalid += 1
                if self.invalid >= 3:
                    raise FloatingPointError(f'Three invalid balancing probes through update {step}')
            self.weight = rho * self.pixel_ema / (self.structure_ema + 1e-12) if valid else 0.
            details.update(gp=gp, gs=gs, cosine=cosine,
                           weighted_ratio=self.weight * gs / gp if valid else None)
        weight = self.weight if rho else 0.
        if not math.isfinite(weight):
            raise FloatingPointError(f'Nonfinite structural weight at update {step}')
        term = weight * structural if weight else 0.
        return pixel + term, mse.detach().mean(), {
            **details, 'weight': weight, 'rho': rho,
            'pixel': float(pixel.detach()),
            'structure': float(structural.detach()) if structural is not None else None}
