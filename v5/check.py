"""Self-check for ORM-UIE v5 architecture, zero-init identity, gradients, and complexity."""

from __future__ import annotations

import time
import torch

from .losses import ORMv5Loss
from .model import build_v5_model


def check_variant(variant: str, device: torch.device) -> None:
    model = build_v5_model(variant).to(device)
    params = sum(p.numel() for p in model.parameters())
    assert params < 400_000, f"{variant} exceeds 0.40M params: {params}"

    # 1. Zero-init identity check on multiple resolutions (including non-multiple of 16)
    for shape in [(2, 3, 256, 256), (1, 3, 240, 320), (1, 3, 256, 341)]:
        x = torch.rand(shape, device=device)
        with torch.no_grad():
            y = model(x)
        assert y.shape == x.shape, f"Shape mismatch: {y.shape} vs {x.shape}"
        diff = (y - x).abs().max().item()
        assert diff < 1e-5, f"Zero-init identity failed for {shape}: max diff={diff}"

    # 2. Backward gradient check (no VGG for offline CPU/GPU check)
    loss_fn = ORMv5Loss(use_vgg=False).to(device)
    x = torch.rand(2, 3, 256, 256, device=device)
    target = torch.rand(2, 3, 256, 256, device=device)
    pred = model(x)
    loss, stats = loss_fn(pred, target)
    loss.backward()
    zero_grad_params = [n for n, p in model.named_parameters() if p.grad is None]
    assert not zero_grad_params, f"Parameters missing gradient: {zero_grad_params}"

    # 3. thop FLOPs check
    flops_msg = "thop_unavailable"
    try:
        from thop import profile

        model.eval()
        dummy = torch.randn(1, 3, 256, 256, device=device)
        macs, thop_params = profile(model, inputs=(dummy,), verbose=False)
        assert macs / 1e9 < 2.5, f"FLOPs exceed 2.5G: {macs / 1e9:.3f}G"
        flops_msg = f"thop_params={thop_params/1e6:.4f}M, MACs={macs/1e9:.4f}G (2x={2*macs/1e9:.4f}G)"
    except ImportError:
        pass

    # 4. Timing if CUDA
    time_msg = ""
    if device.type == "cuda":
        model.eval()
        dummy = torch.randn(1, 3, 256, 256, device=device)
        with torch.no_grad():
            for _ in range(20):
                _ = model(dummy)
            torch.cuda.synchronize()
            times = []
            for _ in range(50):
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                _ = model(dummy)
                e.record()
                torch.cuda.synchronize()
                times.append(s.elapsed_time(e))
        med = sorted(times)[len(times) // 2]
        assert med < 10.0, f"Latency exceeds 10ms: {med:.3f}ms"
        time_msg = f", latency_p50={med:.3f}ms"

    print(f"[PASS] {variant}: params={params:,} ({params/1e6:.4f}M), {flops_msg}{time_msg}, loss={stats['loss']:.4f}")


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running v5 self-check on {device}")
    for variant in ("v5_base", "v5_wide", "v5_hin", "v6_pro"):
        check_variant(variant, device)


if __name__ == "__main__":
    main()
