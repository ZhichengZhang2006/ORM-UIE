"""Training entry point for ORM-UIE v5."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from torch import nn

from .data import build_loaders
from .losses import ORMv5Loss, box5_ssim
from .model import build_v5_model


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    for ema_p, p in zip(ema_model.parameters(), model.parameters()):
        ema_p.mul_(decay).add_(p.detach(), alpha=1.0 - decay)
    for ema_b, b in zip(ema_model.buffers(), model.buffers()):
        ema_b.copy_(b)


@torch.inference_mode()
def validate(model: nn.Module, loader, device: torch.device) -> Dict[str, float]:
    model.eval()
    psnrs = []
    ssims = []
    mses = []
    for raw, target, _ in loader:
        raw = raw.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        pred = model(raw).float().clamp(0.0, 1.0)
        target_f = target.float()
        mse_per_img = (pred - target_f).square().mean(dim=(1, 2, 3)).clamp_min(1e-12)
        psnrs.extend((-10.0 * mse_per_img.log10()).tolist())
        mses.extend(((pred - target_f) * 255.0).square().mean(dim=(1, 2, 3)).tolist())
        # Compute per-batch box5_ssim
        ssims.append(float(box5_ssim(pred, target_f).item()) * raw.shape[0])
    n = len(psnrs)
    return {
        "psnr": float(sum(psnrs) / n),
        "ssim_box5": float(sum(ssims) / n),
        "mse_255": float(sum(mses) / n),
    }


def apply_paired_cutmix(raw: torch.Tensor, target: torch.Tensor):
    """Paired rectangular CutMix preserving exact local underwater optics."""
    b, _, h, w = raw.shape
    if b < 2:
        return raw, target
    perm = torch.randperm(b, device=raw.device)
    cut_ratio = math.sqrt(random.uniform(0.15, 0.45))
    ch = max(16, int(round(h * cut_ratio)))
    cw = max(16, int(round(w * cut_ratio)))
    y0 = random.randint(0, h - ch)
    x0 = random.randint(0, w - cw)
    raw_m = raw.clone()
    targ_m = target.clone()
    raw_m[:, :, y0:y0 + ch, x0:x0 + cw] = raw[perm, :, y0:y0 + ch, x0:x0 + cw]
    targ_m[:, :, y0:y0 + ch, x0:x0 + cw] = target[perm, :, y0:y0 + ch, x0:x0 + cw]
    return raw_m, targ_m


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ORM-UIE v5 / v5_gold")
    parser.add_argument("--dataset", required=True, choices=["UIEB", "LSUI", "UFO", "EUVP-s", "EUVP-d"])
    parser.add_argument("--variant", default="v5_gold", choices=["v5_base", "v5_wide", "v5_hin", "v5_plus", "v5_gold", "v6_pro"])
    parser.add_argument("--data-root", default="/home/user/UnderWaterDataset")
    parser.add_argument("--vgg-path", default="/home/user/pre_trained_VGG/vgg19-dcbb9e9d.pth")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=2e-4)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--cutmix-prob", type=float, default=0.25)
    parser.add_argument("--clean-tail-ratio", type=float, default=0.15)
    parser.add_argument("--val-every", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    # Clean 5-family loss defaults (no box5_ssim metric-hacking; balanced w_mse=0.5 for tail MSE)
    parser.add_argument("--w-charb", type=float, default=1.0)
    parser.add_argument("--w-mse", type=float, default=0.5)
    parser.add_argument("--w-logmse", type=float, default=0.0)
    parser.add_argument("--w-ssim-box5", type=float, default=0.0)
    parser.add_argument("--w-ssim-gauss11", type=float, default=0.35)
    parser.add_argument("--w-fft", type=float, default=0.05)
    parser.add_argument("--w-grad", type=float, default=0.05)
    parser.add_argument("--w-vgg", type=float, default=0.05)
    parser.add_argument("--w-lab", type=float, default=0.05)
    parser.add_argument("--w-sam", type=float, default=0.02)
    # Clean single-factor ablation switches (v5_gold)
    parser.add_argument("--no-optical", action="store_true")
    parser.add_argument("--no-global-tone", action="store_true")
    parser.add_argument("--no-spectral", action="store_true")
    parser.add_argument("--no-multiscale", action="store_true")
    parser.add_argument("--no-refine", action="store_true")
    parser.add_argument("--no-preload", action="store_true")
    parser.add_argument("--init-ckpt", type=Path, default=None)
    args = parser.parse_args()

    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.run_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader = build_loaders(
        args.data_root,
        args.dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        preload=not args.no_preload,
    )

    model_kwargs = {}
    if args.variant == "v5_gold":
        model_kwargs = {
            "use_optical": not args.no_optical,
            "use_global_tone": not args.no_global_tone,
            "use_spectral": not args.no_spectral,
            "use_multiscale": not args.no_multiscale,
            "use_refine": not args.no_refine,
        }
    model = build_v5_model(args.variant, **model_kwargs).to(device)
    if args.init_ckpt is not None:
        ckpt = torch.load(args.init_ckpt, map_location="cpu")
        state = ckpt["ema_model"] if "ema_model" in ckpt else ckpt.get("model", ckpt)
        model.load_state_dict(state, strict=True)

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad = False

    criterion = ORMv5Loss(
        w_charb=args.w_charb,
        w_mse=args.w_mse,
        w_logmse=args.w_logmse,
        w_ssim_box5=args.w_ssim_box5,
        w_ssim_gauss11=args.w_ssim_gauss11,
        w_fft=args.w_fft,
        w_grad=args.w_grad,
        w_vgg=args.w_vgg,
        w_lab=args.w_lab,
        w_sam=args.w_sam,
        vgg_path=args.vgg_path,
        use_vgg=(args.w_vgg > 0),
    ).to(device)

    total_steps = args.epochs * len(train_loader)
    warmup_steps = max(100, int(args.warmup_ratio * total_steps))
    clean_tail_epoch = int(round(args.epochs * (1.0 - max(0.0, min(0.5, args.clean_tail_ratio)))))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        min_ratio = args.min_lr / args.lr
        return min_ratio + (1.0 - min_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    start_epoch = 0
    global_step = 0
    best_psnr = -1e9
    best_combo = -1e9
    best_psnr_epoch = 0
    best_combo_epoch = 0
    history = []

    last_path = args.run_dir / "last.pt"
    if last_path.exists():
        ckpt = torch.load(last_path, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        ema_model.load_state_dict(ckpt["ema_model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"]
        global_step = ckpt["global_step"]
        best_psnr = ckpt["best_psnr"]
        best_combo = ckpt["best_combo"]
        best_psnr_epoch = ckpt["best_psnr_epoch"]
        best_combo_epoch = ckpt["best_combo_epoch"]
        history = ckpt["history"]
        print(f"Resumed {args.dataset} from epoch {start_epoch}, best_psnr={best_psnr:.4f}@{best_psnr_epoch}", flush=True)

    n_params = sum(p.numel() for p in model.parameters())
    meta = {
        "dataset": args.dataset,
        "variant": args.variant,
        "parameters": n_params,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "train_count": len(train_loader.dataset),
        "val_count": len(val_loader.dataset),
        "lr": args.lr,
        "min_lr": args.min_lr,
        "loss_weights": {
            "charb": args.w_charb,
            "mse": args.w_mse,
            "logmse": args.w_logmse,
            "ssim_box5": args.w_ssim_box5,
            "ssim_gauss11": args.w_ssim_gauss11,
            "fft": args.w_fft,
            "grad": args.w_grad,
            "vgg": args.w_vgg,
            "lab": args.w_lab,
            "sam": args.w_sam,
        },
        "cutmix_prob": args.cutmix_prob,
        "clean_tail_ratio": args.clean_tail_ratio,
        "model_kwargs": model_kwargs,
        "seed": args.seed,
    }
    (args.run_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    for epoch in range(start_epoch, args.epochs):
        t0 = time.perf_counter()
        model.train()
        in_clean_tail = epoch >= clean_tail_epoch
        if hasattr(train_loader.dataset, "set_clean_mode"):
            train_loader.dataset.set_clean_mode(in_clean_tail)
        running = {}
        steps_in_epoch = 0

        for raw, target, _ in train_loader:
            raw = raw.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            if (not in_clean_tail) and args.cutmix_prob > 0.0 and random.random() < args.cutmix_prob:
                raw, target = apply_paired_cutmix(raw, target)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pred = model(raw)
            loss, stats = criterion(pred, target)
            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                continue
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            if not torch.isfinite(grad_norm):
                optimizer.zero_grad(set_to_none=True)
                continue
            optimizer.step()
            scheduler.step()
            global_step += 1
            eff_decay = min(args.ema_decay, float(1 + global_step) / float(10 + global_step))
            update_ema(ema_model, model, eff_decay)

            steps_in_epoch += 1
            for k, v in stats.items():
                running[k] = running.get(k, 0.0) + v

        train_sec = time.perf_counter() - t0
        avg_stats = {k: v / max(1, steps_in_epoch) for k, v in running.items()}

        should_val = (
            ((epoch + 1) % args.val_every == 0)
            or (epoch + 1 >= args.epochs - 10)
            or (epoch == 0)
        )
        if should_val:
            val_raw = validate(model, val_loader, device)
            val_ema = validate(ema_model, val_loader, device)
            # Pick best across raw and ema for diagnostic visibility, save EMA primary checkpoints
            combo_ema = val_ema["psnr"] + 10.0 * val_ema["ssim_box5"]
            row = {
                "epoch": epoch + 1,
                "step": global_step,
                "lr": optimizer.param_groups[0]["lr"],
                **avg_stats,
                "val_raw_psnr": val_raw["psnr"],
                "val_raw_ssim": val_raw["ssim_box5"],
                "val_ema_psnr": val_ema["psnr"],
                "val_ema_ssim": val_ema["ssim_box5"],
                "val_ema_mse": val_ema["mse_255"],
                "train_sec": train_sec,
            }
            history.append(row)

            ckpt_payload = {
                "model": model.state_dict(),
                "ema_model": ema_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch + 1,
                "global_step": global_step,
                "best_psnr": best_psnr,
                "best_combo": best_combo,
                "best_psnr_epoch": best_psnr_epoch,
                "best_combo_epoch": best_combo_epoch,
                "history": history,
                "variant": args.variant,
                "model_kwargs": model_kwargs,
                "dataset": args.dataset,
            }

            if val_ema["psnr"] > best_psnr:
                best_psnr = val_ema["psnr"]
                best_psnr_epoch = epoch + 1
                ckpt_payload["best_psnr"] = best_psnr
                ckpt_payload["best_psnr_epoch"] = best_psnr_epoch
                torch.save(ckpt_payload, args.run_dir / "best_ema_psnr.pt")

            if combo_ema > best_combo:
                best_combo = combo_ema
                best_combo_epoch = epoch + 1
                ckpt_payload["best_combo"] = best_combo
                ckpt_payload["best_combo_epoch"] = best_combo_epoch
                torch.save(ckpt_payload, args.run_dir / "best_ema.pt")

            torch.save(ckpt_payload, last_path)
            with (args.run_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
                writer.writeheader()
                writer.writerows(history)

            print(
                f"[{args.dataset}/{args.variant}] ep {epoch+1}/{args.epochs} "
                f"loss={avg_stats['loss']:.4f} val_ema={val_ema['psnr']:.4f}/{val_ema['ssim_box5']:.4f} "
                f"val_raw={val_raw['psnr']:.4f} best_psnr={best_psnr:.4f}@{best_psnr_epoch} "
                f"best_combo={best_combo_epoch} ({train_sec:.1f}s)",
                flush=True,
            )
        elif (epoch + 1) % max(1, args.val_every // 2) == 0:
            print(
                f"[{args.dataset}/{args.variant}] ep {epoch+1}/{args.epochs} loss={avg_stats['loss']:.4f} ({train_sec:.1f}s)",
                flush=True,
            )

    summary = {
        "dataset": args.dataset,
        "variant": args.variant,
        "parameters": n_params,
        "epochs": args.epochs,
        "best_ema_psnr": best_psnr,
        "best_ema_psnr_epoch": best_psnr_epoch,
        "best_ema_combo_epoch": best_combo_epoch,
        "best_ema_sha256": file_sha256(args.run_dir / "best_ema.pt"),
        "best_ema_psnr_sha256": file_sha256(args.run_dir / "best_ema_psnr.pt"),
    }
    (args.run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Training complete:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
