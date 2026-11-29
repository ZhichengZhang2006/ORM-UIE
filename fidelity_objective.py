"""V3 loss choices. P0-P3 retain the archived objective exactly."""
import torch

from original_loss import local_ssim, training_loss


class AdaptiveFidelityLoss:
    """Bound SSIM's gradient contribution to 25% of log-MSE at initialization.

    A detached EMA of shared-head gradient norms sets the scalar weight. The
    first step and every 20th later step refresh the estimate. The cap keeps
    near-zero SSIM gradients from producing an unbounded scalar.
    """
    def __init__(self, fraction=.25, max_weight=1.0, ema=.95, interval=20):
        self.fraction, self.max_weight = fraction, max_weight
        self.ema, self.interval = ema, interval
        self.pixel_norm = None
        self.ssim_norm = None
        self.weight = 0.0

    def state_dict(self):
        return dict(pixel_norm=self.pixel_norm, ssim_norm=self.ssim_norm,
                    weight=self.weight)

    def load_state_dict(self, state):
        self.pixel_norm = state['pixel_norm']
        self.ssim_norm = state['ssim_norm']
        self.weight = state['weight']

    def __call__(self, prediction, target, shared, step):
        error = prediction.float() - target.float()
        pixel = (error.square().mean((1, 2, 3)) + 1e-6).log().mean()
        ssim = 1 - local_ssim(prediction.float().clamp(0, 1), target.float())
        if step == 0 or step % self.interval == 0:
            gp = torch.autograd.grad(pixel, shared, retain_graph=True)[0].detach().float().norm().item()
            gs = torch.autograd.grad(ssim, shared, retain_graph=True)[0].detach().float().norm().item()
            self.pixel_norm = gp if self.pixel_norm is None else self.ema*self.pixel_norm + (1-self.ema)*gp
            self.ssim_norm = gs if self.ssim_norm is None else self.ema*self.ssim_norm + (1-self.ema)*gs
            self.weight = min(self.max_weight, self.fraction*self.pixel_norm/max(self.ssim_norm, 1e-12))
        loss = pixel + self.weight*ssim
        return loss, {'log_mse': float(pixel.detach()), 'one_minus_ssim': float(ssim.detach()),
                      'ssim_weight': self.weight, 'pixel_grad_ema': self.pixel_norm,
                      'ssim_grad_ema': self.ssim_norm}


def objective(prediction, target, raw, variant, balancer, shared, step):
    if variant == 'P4':
        return balancer(prediction, target, shared, step)
    value = training_loss(prediction.float(), target.float(), raw.float())
    return value, {'original_loss': float(value.detach())}

