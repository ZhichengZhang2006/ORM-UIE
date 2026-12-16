"""Self-check for ORM-UIE v5+ models, losses, and 43-metric evaluation suite."""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch
from skimage.color import rgb2lab
from thop import profile

from .losses import LabColorLoss, ORMv5Loss
from .metrics_full import (
    compute_fr_single,
    compute_ms_ssim_batch,
    compute_nr_basic_single,
    compute_nr_downstream_single,
)
from .model import build_v5_model


def check_variant(variant: str, device: torch.device) -> None:
    model = build_v5_model(variant).to(device).eval()
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params < 400_000, f"{variant} exceeds 0.40M params: {n_params}"

    dummy = torch.randn(1, 3, 256, 256, device=device)
    macs, thop_params = profile(model, inputs=(dummy,), verbose=False)
    macs_g = macs / 1e9
    flops_2x_g = 2.0 * macs_g
    assert macs_g < 2.5, f"{variant} exceeds 2.5G MACs: {macs_g:.3f}G"
    if variant in ("v5_plus", "v5_gold"):
        assert flops_2x_g < 2.5, f"{variant} exceeds 2.5G (2xMACs) FLOPs: {flops_2x_g:.3f}G"

    # Shape invariance check (256x256 and non-square 240x320)
    with torch.inference_mode():
        for h, w in [(256, 256), (240, 320)]:
            x = torch.rand(1, 3, h, w, device=device)
            y = model(x)
            assert y.shape == (1, 3, h, w), f"Bad output shape for {(h, w)}: {y.shape}"
            assert torch.isfinite(y).all(), f"Non-finite output on {variant}"

    # Timing check
    with torch.inference_mode():
        for _ in range(5):
            _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
            times = []
            for _ in range(30):
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                _ = model(dummy)
                e.record()
                torch.cuda.synchronize()
                times.append(s.elapsed_time(e))
            lat_ms = float(np.mean(times))
        else:
            t0 = time.perf_counter()
            for _ in range(3):
                _ = model(dummy)
            lat_ms = (time.perf_counter() - t0) * 1000.0 / 3.0

    # Forward + backward sanity check
    model.train()
    crit = ORMv5Loss(use_vgg=False).to(device)
    x = torch.rand(2, 3, 256, 256, device=device)
    t = torch.rand(2, 3, 256, 256, device=device)
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        pred = model(x)
    loss, stats = crit(pred, t)
    assert torch.isfinite(loss), f"Non-finite loss on {variant}: {stats}"
    loss.backward()
    for name, p in model.named_parameters():
        if p.requires_grad and p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {variant}.{name}"

    print(
        f"[PASS] {variant}: params={n_params:,} ({n_params/1e6:.4f}M), "
        f"thop_params={thop_params/1e6:.4f}M, MACs={macs_g:.4f}G (2xFLOPs={flops_2x_g:.4f}G), "
        f"latency={lat_ms:.2f}ms, loss={stats['loss']:.4f}",
        flush=True,
    )


def check_metrics_cpu() -> None:
    """Verify all FR/NR/Downstream metric functions on synthetic 256x256 RGB images."""
    rng = np.random.default_rng(42)
    # Create structured synthetic pattern (non-trivial gradients/edges/keypoints)
    yy, xx = np.mgrid[0:256, 0:256].astype(np.float64) / 255.0
    gt = np.stack(
        [
            0.5 + 0.35 * np.sin(12.0 * xx) * np.cos(8.0 * yy),
            0.5 + 0.30 * np.cos(10.0 * xx + 6.0 * yy),
            0.45 + 0.35 * np.sin(15.0 * yy),
        ],
        axis=-1,
    )
    gt = np.clip(gt + 0.05 * rng.standard_normal(gt.shape), 0.0, 1.0)
    pred = np.clip(gt + 0.03 * rng.standard_normal(gt.shape), 0.0, 1.0)

    fr = compute_fr_single(pred, gt)
    fr_ident = compute_fr_single(gt, gt)
    assert fr_ident["gmsd"] < 1e-6, f"Expected GMSD=0 on identical images, got {fr_ident['gmsd']}"
    assert abs(fr_ident["pcqi"] - 1.0) < 1e-4, f"Expected PCQI~1 on identical images, got {fr_ident['pcqi']}"
    assert fr_ident["sam_deg"] < 1e-4, f"Expected SAM=0 on identical images, got {fr_ident['sam_deg']}"
    assert fr_ident["edge_f1"] > 0.99, f"Expected Edge-F1=1 on identical images, got {fr_ident['edge_f1']}"
    assert fr_ident["sal_corr"] > 0.99, f"Expected Sal-Corr=1 on identical images, got {fr_ident['sal_corr']}"

    p_t = torch.from_numpy(pred).permute(2, 0, 1).unsqueeze(0).float()
    g_t = torch.from_numpy(gt).permute(2, 0, 1).unsqueeze(0).float()
    ms_ssim_val = float(compute_ms_ssim_batch(p_t, g_t).item())
    assert 0.0 <= ms_ssim_val <= 1.0 + 1e-5, f"Out-of-range MS-SSIM: {ms_ssim_val}"

    nr = compute_nr_basic_single(pred)
    ds = compute_nr_downstream_single(pred)
    for group_name, d in [("FR", fr), ("NR", nr), ("Downstream", ds)]:
        for k, v in d.items():
            assert np.isfinite(v), f"Non-finite {group_name} metric {k}={v}"

    print(
        f"[PASS] metrics_full (CPU 256x256): PSNR={fr['psnr']:.2f} SSIM={fr['ssim']:.4f} "
        f"MS-SSIM={ms_ssim_val:.4f} VIFp={fr['vifp']:.4f} PCQI={fr['pcqi']:.4f} GMSD={fr['gmsd']:.4f} "
        f"dE00={fr['deltae00']:.2f} SAM={fr['sam_deg']:.2f} UIQM={nr['uiqm']:.3f} "
        f"CCF={nr['ccf']:.2f} SIFT={ds['sift_kp']:.0f} Inlier={ds['sift_inlier']:.0f}",
        flush=True,
    )

    # Exact CIE D65 Lab parity check vs skimage.color.rgb2lab
    lab_loss = LabColorLoss()
    lab_torch = lab_loss.rgb_to_lab_raw(g_t)[0].permute(1, 2, 0).numpy()
    lab_sk = rgb2lab(gt)
    max_lab_err = float(np.max(np.abs(lab_torch - lab_sk)))
    assert max_lab_err < 1e-2, f"LabColorLoss mismatch vs skimage rgb2lab: max_err={max_lab_err}"
    print(f"[PASS] LabColorLoss exact CIE D65 parity vs skimage: max_abs_err={max_lab_err:.6f}", flush=True)


def check_v5_gold_ablations(device: torch.device) -> None:
    """Verify all 5 v5_gold ablation switches build and run cleanly."""
    x = torch.rand(1, 3, 256, 256, device=device)
    for flag in ["use_optical", "use_global_tone", "use_spectral", "use_multiscale", "use_refine"]:
        m = build_v5_model("v5_gold", **{flag: False}).to(device).eval()
        with torch.inference_mode():
            y, b, d, r = m.forward_components(x)
        assert y.shape == x.shape and torch.isfinite(y).all(), f"Ablation {flag}=False failed"
    print("[PASS] v5_gold all 5 ablation switches verified", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify ORM-UIE v5/v5_gold models and metrics")
    parser.add_argument("--cpu", action="store_true", help="Force CPU-only check (no GPU usage)")
    parser.add_argument("--variants", nargs="+", default=["v5_base", "v5_plus", "v5_gold"])
    args = parser.parse_args()

    device = torch.device("cpu" if (args.cpu or not torch.cuda.is_available()) else "cuda")
    if device.type == "cpu":
        torch.set_num_threads(4)
    print(f"Running v5_gold self-check on {device}", flush=True)
    for var in args.variants:
        check_variant(var, device)
    if "v5_gold" in args.variants:
        check_v5_gold_ablations(device)
    check_metrics_cpu()


if __name__ == "__main__":
    main()
