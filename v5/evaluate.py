"""Unified 43-metric evaluation & benchmark scorecard for ORM-UIE v5+.

Evaluates under unified 256x256 RGB [0,1] protocol:
- 5 Full-Reference datasets: UIEB (89), LSUI (428), UFO (120), EUVP-s (219), EUVP-d (555)
  -> 12 FR metrics + 13 NR metrics + 2 FR downstream metrics (Edge-F1, Sal-Corr)
- 3 No-Reference datasets: CH60 (60), U45 (45), SQUID (221)
  -> 13 NR metrics + 7 NR downstream metrics (SIFT/ORB/AKAZE/Match/Inlier/Canny/Sal-Contrast)
- Optional DUO marine object detection (1,111 test images, frozen YOLO11 detector)
  -> mAP@0.50, mAP@0.50:0.95, mAP@0.75, P/R/F1 (@0.25) + 4 per-class AP@50
- 3 Computational Efficiency metrics:
  -> Params (M), FLOPs (G, thop 2xMACs), Runtime (s/img, 1x3x256x256 FP32 30-run sync avg)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import NonRefUnderwaterDataset, PairedUnderwaterDataset
from .losses import box5_ssim
from .metrics_full import (
    DEFAULT_DUO_DETECTOR,
    DEFAULT_VGG16_PATH,
    LPIPSVGGMetric,
    MAMBACUE_ROOT,
    benchmark_efficiency_30,
    compute_fr_single,
    compute_ms_ssim_batch,
    compute_nr_basic_single,
    compute_nr_downstream_single,
    evaluate_components_energy,
    evaluate_duo_detection,
    evaluate_squid_stereo_matching,
)
from .model import build_v5_model


# Full 33-metric peer benchmark table extracted from UIE-data.xlsx (Sheet1, Sheet2, Sheet4, Sheet6)
BENCHMARK_TABLE = {
    # Sheet 1: UIEB
    "UIEB_SSIM": (True, {"WWE-UIE": 0.9159, "Phaseformer": 0.9133, "CDF-UIE": 0.817281, "SS-UIE": 0.8603, "AquaClarity": 0.912, "CCL-Net": 0.866301, "FDCE-Net": 0.900528, "WaterNet": 0.8902, "SFG-Net": 0.6476, "MambaCue": 0.9245}),
    "UIEB_PSNR": (True, {"WWE-UIE": 24.3306, "Phaseformer": 24.085, "CDF-UIE": 20.194892, "SS-UIE": 21.3307, "AquaClarity": 23.3939, "CCL-Net": 21.1274, "FDCE-Net": 22.688131, "WaterNet": 23.2669414, "SFG-Net": 18.3235, "MambaCue": 24.3785}),
    "UIEB_MSE": (False, {"WWE-UIE": 431.041656, "Phaseformer": 456.6, "CDF-UIE": 1122.43, "SS-UIE": 697.2631, "AquaClarity": 457.776, "CCL-Net": 690.081, "FDCE-Net": 568.28952, "WaterNet": 671.01486, "SFG-Net": 1373.7104, "MambaCue": 366.432793}),
    # Sheet 1: LSUI
    "LSUI_SSIM": (True, {"WWE-UIE": 0.9287, "Phaseformer": 0.9055, "CDF-UIE": 0.846999, "SS-UIE": 0.9072, "AquaClarity": 0.9405, "CCL-Net": 0.874615, "FDCE-Net": 0.918709, "WaterNet": 0.8931, "SFG-Net": 0.8099, "MambaCue": 0.9359}),
    "LSUI_PSNR": (True, {"WWE-UIE": 30.7335, "Phaseformer": 29.2322, "CDF-UIE": 22.689833, "SS-UIE": 27.1613, "AquaClarity": 30.1496, "CCL-Net": 25.6013, "FDCE-Net": 26.177544, "WaterNet": 24.3388, "SFG-Net": 23.5932, "MambaCue": 31.4088}),
    "LSUI_MSE": (False, {"WWE-UIE": 108.66, "Phaseformer": 118.759, "CDF-UIE": 549.650432, "SS-UIE": 189.938, "AquaClarity": 102.934575, "CCL-Net": 250.8015, "FDCE-Net": 218.5959, "WaterNet": 355.292, "SFG-Net": 413.2225, "MambaCue": 98.340062}),
    # Sheet 1: UFO-120
    "UFO_SSIM": (True, {"WWE-UIE": 0.8646, "Phaseformer": 0.8635, "CDF-UIE": 0.725072, "SS-UIE": 0.8086, "AquaClarity": 0.866, "CCL-Net": 0.7951, "FDCE-Net": 0.82717, "WaterNet": 0.781, "SFG-Net": 0.8424, "MambaCue": 0.8794}),
    "UFO_PSNR": (True, {"WWE-UIE": 28.3005, "Phaseformer": 27.9119, "CDF-UIE": 23.053718, "SS-UIE": 25.339, "AquaClarity": 27.6985, "CCL-Net": 24.3623, "FDCE-Net": 24.002, "WaterNet": 24.6429, "SFG-Net": 25.9477, "MambaCue": 28.6144}),
    "UFO_MSE": (False, {"WWE-UIE": 115.043864, "Phaseformer": 138.075, "CDF-UIE": 365.953024, "SS-UIE": 234.4151, "AquaClarity": 140.9742, "CCL-Net": 278.232, "FDCE-Net": 318.9578, "WaterNet": 261.8554, "SFG-Net": 205.1879, "MambaCue": 112.8465}),
    # Sheet 1: EUVP-s
    "EUVP-s_SSIM": (True, {"WWE-UIE": 0.8455, "Phaseformer": 0.8336, "CDF-UIE": 0.8873, "SS-UIE": 0.76222, "AquaClarity": 0.8899, "CCL-Net": 0.9157, "FDCE-Net": 0.833828, "WaterNet": 0.830356, "SFG-Net": 0.87334, "MambaCue": 0.8400}),
    "EUVP-s_PSNR": (True, {"WWE-UIE": 27.4393, "Phaseformer": 27.0297, "CDF-UIE": 28.6237, "SS-UIE": 23.348071, "AquaClarity": 27.958, "CCL-Net": 30.0251, "FDCE-Net": 24.9187, "WaterNet": 24.814, "SFG-Net": 26.6357, "MambaCue": 25.7496}),
    "EUVP-s_MSE": (False, {"WWE-UIE": 145.39512, "CDF-UIE": 105.415, "SS-UIE": 337.969152, "AquaClarity": 124.0677, "CCL-Net": 79.72065, "FDCE-Net": 240.5662, "WaterNet": 256.45744128, "SFG-Net": 160.937, "MambaCue": 202.9509}),
    "EUVP-s_UIQM": (True, {"WWE-UIE": 3.2708, "Phaseformer": 3.4707, "CDF-UIE": 2.7395, "SS-UIE": 3.110226, "AquaClarity": 2.6606, "CCL-Net": 3.5764, "FDCE-Net": 1.823026, "WaterNet": 3.702539, "SFG-Net": 3.1329, "MambaCue": 3.1083}),
    # Note: FDCE-Net UCIQE (27.62/27.97) in source sheet is a 100x scale outlier and excluded from peer UCIQE ranking.
    "EUVP-s_UCIQE": (True, {"WWE-UIE": 0.3895, "Phaseformer": 0.4252, "CDF-UIE": 0.3877, "SS-UIE": 0.469637, "AquaClarity": 0.2725, "CCL-Net": 0.3693, "WaterNet": 0.335687, "MambaCue": 0.3435}),
    # Sheet 1: EUVP-d
    "EUVP-d_SSIM": (True, {"WWE-UIE": 0.9117, "Phaseformer": 0.9025, "CDF-UIE": 0.8943, "SS-UIE": 0.84155, "AquaClarity": 0.8992, "CCL-Net": 0.9168, "FDCE-Net": 0.897491, "WaterNet": 0.913074, "SFG-Net": 0.8958, "MambaCue": 0.9112}),
    "EUVP-d_PSNR": (True, {"WWE-UIE": 22.4881, "Phaseformer": 22.1492, "CDF-UIE": 21.9788, "SS-UIE": 21.470608, "AquaClarity": 22.0318, "CCL-Net": 22.8616, "FDCE-Net": 21.7573, "WaterNet": 22.543, "SFG-Net": 21.8709, "MambaCue": 22.6687}),
    "EUVP-d_MSE": (False, {"WWE-UIE": 568.251565, "CDF-UIE": 579.221, "SS-UIE": 628.883456, "AquaClarity": 605.5778, "CCL-Net": 497.96145, "FDCE-Net": 626.0012, "WaterNet": 554.06166, "MambaCue": 540.9587}),
    "EUVP-d_UIQM": (True, {"WWE-UIE": 3.3239, "Phaseformer": 3.5567, "CDF-UIE": 2.8883, "SS-UIE": 3.335136, "AquaClarity": 2.7845, "CCL-Net": 3.4114, "FDCE-Net": 1.694986, "WaterNet": 3.613147, "MambaCue": 3.1516}),
    "EUVP-d_UCIQE": (True, {"WWE-UIE": 0.337, "Phaseformer": 0.4017, "CDF-UIE": 0.3587, "SS-UIE": 0.347061, "AquaClarity": 0.2637, "CCL-Net": 0.3243, "WaterNet": 0.300836, "MambaCue": 0.311}),
    # Sheet 2: C60
    "C60_UCIQE": (True, {"WWE-UIE": 0.3278, "Phaseformer": 0.38242, "CDF-UIE": 0.501892, "SS-UIE": 0.369044, "AquaClarity": 0.3681, "CCL-Net": 0.3537, "FDCE-Net": 0.296195, "WaterNet": 0.3807, "SFG-Net": 0.32596, "MambaCue": 0.3675}),
    "C60_NIQE": (False, {"WWE-UIE": 5.0298, "Phaseformer": 5.742169, "CDF-UIE": 6.071212, "SS-UIE": 6.2518, "AquaClarity": 6.5793, "CCL-Net": 5.6975, "FDCE-Net": 7.299627, "WaterNet": 6.6411, "SFG-Net": 6.6736, "MambaCue": 5.1944}),
    "C60_Uranker": (True, {"WWE-UIE": 1.3833, "Phaseformer": 1.508487, "CDF-UIE": 0.485514, "SS-UIE": 1.357738, "AquaClarity": 1.6102, "CCL-Net": 1.4269, "FDCE-Net": 0.992099, "WaterNet": 1.3249, "SFG-Net": 0.339618, "MambaCue": 1.5467}),
    "C60_Entropy": (True, {"WWE-UIE": 7.2933, "Phaseformer": 7.292724, "CDF-UIE": 7.06783, "SS-UIE": 7.229112, "AquaClarity": 7.39, "CCL-Net": 7.2908, "FDCE-Net": 7.124192, "WaterNet": 7.2373, "SFG-Net": 7.045478, "MambaCue": 7.3471}),
    "C60_UIQM": (True, {"WWE-UIE": 3.5334, "Phaseformer": 2.628398, "CDF-UIE": 3.01311, "SS-UIE": 2.258189, "AquaClarity": 3.4576, "CCL-Net": 2.0528, "FDCE-Net": 3.603594, "WaterNet": 4.1013, "SFG-Net": 2.004258, "MambaCue": 3.5132}),
    # Sheet 2: U45
    "U45_UCIQE": (True, {"WWE-UIE": 0.3424, "Phaseformer": 0.380623, "CDF-UIE": 0.390272, "SS-UIE": 0.38539, "AquaClarity": 0.3732, "CCL-Net": 0.3591, "FDCE-Net": 0.306809, "WaterNet": 0.3794, "SFG-Net": 0.355771, "MambaCue": 0.3889}),
    "U45_NIQE": (False, {"WWE-UIE": 4.3083, "Phaseformer": 4.207488, "CDF-UIE": 4.596929, "SS-UIE": 4.4273, "AquaClarity": 4.2946, "CCL-Net": 4.5442, "FDCE-Net": 4.311607, "WaterNet": 4.7478, "SFG-Net": 4.336, "MambaCue": 4.144}),
    "U45_Uranker": (True, {"WWE-UIE": 1.5943, "Phaseformer": 1.647074, "CDF-UIE": 1.493804, "SS-UIE": 1.233016, "AquaClarity": 1.5969, "CCL-Net": 1.6146, "FDCE-Net": 1.580233, "WaterNet": 1.4091, "SFG-Net": 1.129005, "MambaCue": 1.9722}),
    "U45_Entropy": (True, {"WWE-UIE": 7.4331, "Phaseformer": 7.444003, "CDF-UIE": 7.334572, "SS-UIE": 7.323116, "AquaClarity": 7.4156, "CCL-Net": 7.3719, "FDCE-Net": 7.327762, "WaterNet": 7.3669, "SFG-Net": 7.290223, "MambaCue": 7.5508}),
    "U45_UIQM": (True, {"WWE-UIE": 3.4547, "Phaseformer": 2.628398, "CDF-UIE": 3.446189, "SS-UIE": 2.589618, "AquaClarity": 3.4553, "CCL-Net": 1.6712, "FDCE-Net": 3.599741, "WaterNet": 3.5468, "SFG-Net": 3.003643, "MambaCue": 3.4487}),
    # Sheet 4: Efficiency
    "Params_M": (False, {"WWE-UIE": 0.734, "Phaseformer": 1.779, "CDF-UIE": 15.902, "SS-UIE": 2.644, "AquaClarity": 40.378, "CCL-Net": 0.452, "FDCE-Net": 16.866, "WaterNet": 1.091, "SFG-Net": 1.298, "MambaCue": 1.866}),
    "FLOPs_G": (False, {"WWE-UIE": 6.251, "Phaseformer": 13.041, "CDF-UIE": 57.457, "SS-UIE": 12.443, "AquaClarity": 71.708, "CCL-Net": 107.170, "FDCE-Net": 46.880, "WaterNet": 71.423, "SFG-Net": 81.575, "MambaCue": 18.335}),
    "Runtime_s": (False, {"WWE-UIE": 0.0176, "Phaseformer": 1.2104, "CDF-UIE": 0.0387, "SS-UIE": 0.0888, "AquaClarity": 0.5337, "CCL-Net": 0.0421, "FDCE-Net": 0.2638, "WaterNet": 0.0338, "SFG-Net": 0.0351, "MambaCue": 0.0589}),
    # Sheet 6: Keypoints
    "Keypoints": (True, {"WWE-UIE": 380.8, "Phaseformer": 362.58, "CDF-UIE": 358.12, "SS-UIE": 372.3, "AquaClarity": 371.58, "CCL-Net": 367.98, "FDCE-Net": 328.6, "WaterNet": 341.18, "SFG-Net": 343.18, "MambaCue": 350.67}),
}


def _try_import_mambacue():
    if not MAMBACUE_ROOT.exists():
        return None, None, None, None, None
    if str(MAMBACUE_ROOT) not in sys.path:
        sys.path.insert(0, str(MAMBACUE_ROOT))
    try:
        from utils.metrics import calculate_niqe, get_uciqe, preprocessing  # type: ignore
        from utils.uranker.uranker_utils import build_model as build_uranker, get_option  # type: ignore
        return calculate_niqe, get_uciqe, preprocessing, build_uranker, get_option
    except Exception:
        return None, None, None, None, None


class MambaCueNRContext:
    """Lazy loader for MambaCue's NIQE, UCIQE, and GPU URanker."""

    def __init__(self, device: torch.device):
        self.device = device
        (
            self.calculate_niqe,
            self.get_uciqe,
            self.uranker_preprocess,
            build_uranker,
            get_option,
        ) = _try_import_mambacue()
        self.uranker = None
        if build_uranker is not None and get_option is not None and device.type == "cuda":
            orig_cwd = os.getcwd()
            try:
                os.chdir(str(MAMBACUE_ROOT))
                options = get_option(str(MAMBACUE_ROOT / "utils/uranker/URanker.yaml"))
                options["model"]["resume_ckpt_path"] = str(MAMBACUE_ROOT / "utils/uranker/URanker_ckpt.pth")
                self.uranker = build_uranker(options["model"]).to(device).eval()
                for p in self.uranker.parameters():
                    p.requires_grad = False
            finally:
                os.chdir(orig_cwd)

    def niqe_single(self, rgb01: np.ndarray) -> float:
        if self.calculate_niqe is None:
            return float("nan")
        orig_cwd = os.getcwd()
        try:
            os.chdir(str(MAMBACUE_ROOT))
            bgr255 = rgb01[:, :, ::-1] * 255.0
            val = float(self.calculate_niqe(bgr255))
            return val if np.isfinite(val) else float("nan")
        except Exception:
            return float("nan")
        finally:
            os.chdir(orig_cwd)

    @torch.inference_mode()
    def uranker_single(self, pred_chw: torch.Tensor) -> float:
        if self.uranker is None or self.uranker_preprocess is None:
            return float("nan")
        batch = pred_chw.unsqueeze(0).to(self.device)
        ur_in = self.uranker_preprocess(batch)
        return float(self.uranker(**ur_in)["final_result"].squeeze(-1).squeeze(-1).sum().item())


def load_v5_checkpoint(ckpt_path: Path, variant: Optional[str] = None, use_raw: bool = False):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    var = variant or ckpt.get("variant", "v5_gold")
    model_kwargs = ckpt.get("model_kwargs", {}) if isinstance(ckpt, dict) else {}
    model = build_v5_model(var, **model_kwargs) if model_kwargs else build_v5_model(var)
    if use_raw and "model" in ckpt:
        state = ckpt["model"]
    elif "ema_model" in ckpt:
        state = ckpt["ema_model"]
    elif "model" in ckpt:
        state = ckpt["model"]
    else:
        state = ckpt
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, var


@torch.inference_mode()
def _forward_with_tta(model: torch.nn.Module, raw: torch.Tensor, tta: bool = False) -> torch.Tensor:
    if not tta:
        return model(raw).float().clamp(0.0, 1.0)
    preds = []
    for k in range(4):
        rot = torch.rot90(raw, k, dims=(-2, -1))
        out = model(rot).float()
        preds.append(torch.rot90(out, -k, dims=(-2, -1)))
        rot_f = torch.flip(rot, dims=(-1,))
        out_f = model(rot_f).float()
        preds.append(torch.rot90(torch.flip(out_f, dims=(-1,)), -k, dims=(-2, -1)))
    return torch.stack(preds, dim=0).mean(dim=0).clamp(0.0, 1.0)


@torch.inference_mode()
def evaluate_fr_full(
    model: torch.nn.Module,
    data_root: Path,
    dataset: str,
    device: torch.device,
    lpips_metric: LPIPSVGGMetric,
    nr_ctx: MambaCueNRContext,
    tta: bool = False,
    eval_mode: str = "unified256",
    compute_components: bool = False,
) -> Dict[str, object]:
    """Evaluate 12 FR + 13 NR + 2 FR-Downstream metrics (+ optional component energy & worst MSE)."""
    resize_flag = True if eval_mode == "unified256" else False
    ds = PairedUnderwaterDataset(data_root, dataset, "test", train=False, preload=False, resize_override=resize_flag)
    bs = 8 if resize_flag else 1
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=2)

    accum: Dict[str, float] = {}
    counts: Dict[str, int] = {}
    per_img_mse: List[tuple[float, float, str]] = []
    n_total = 0

    for raw, target, names in loader:
        raw = raw.to(device)
        target = target.to(device)
        pred = _forward_with_tta(model, raw, tta=tta)
        b = raw.shape[0]
        n_total += b

        ms_ssim_vals = compute_ms_ssim_batch(pred, target).cpu().numpy()
        lpips_vals = lpips_metric(pred, target).cpu().numpy()
        box5_val = float(box5_ssim(pred, target).item())
        if np.isfinite(box5_val):
            accum["ssim_box5"] = accum.get("ssim_box5", 0.0) + box5_val * b
            counts["ssim_box5"] = counts.get("ssim_box5", 0) + b

        pred_np = pred.permute(0, 2, 3, 1).cpu().numpy()
        targ_np = target.permute(0, 2, 3, 1).cpu().numpy()

        for i in range(b):
            fr = compute_fr_single(pred_np[i], targ_np[i])
            fr["ms_ssim"] = float(ms_ssim_vals[i])
            fr["lpips_vgg"] = float(lpips_vals[i])
            per_img_mse.append((fr["mse"], fr["psnr"], str(names[i])))
            nr = compute_nr_basic_single(pred_np[i], uciqe_fn=nr_ctx.get_uciqe)
            nr["niqe"] = nr_ctx.niqe_single(pred_np[i])
            nr["uranker"] = nr_ctx.uranker_single(pred[i])
            for k, v in {**fr, **nr}.items():
                vf = float(v)
                if np.isfinite(vf):
                    accum[k] = accum.get(k, 0.0) + vf
                    counts[k] = counts.get(k, 0) + 1

    result: Dict[str, object] = {
        k: float(accum[k] / counts[k]) if counts.get(k, 0) > 0 else float("nan") for k in accum
    }
    result["count"] = n_total
    result["eval_mode"] = eval_mode
    result["lpips_mode"] = lpips_metric.mode
    per_img_mse.sort(key=lambda x: -x[0])
    result["worst_mse_top5"] = [
        {"file": fn, "mse": round(m, 2), "psnr": round(p, 4)} for m, p, fn in per_img_mse[:5]
    ]
    if compute_components:
        result["components_energy"] = evaluate_components_energy(model, loader, device)
    return result


@torch.inference_mode()
def evaluate_nr_full(
    model: torch.nn.Module,
    data_root: Path,
    dataset: str,
    device: torch.device,
    nr_ctx: MambaCueNRContext,
    nr_size: int = 256,
    nr_resize_mode: str = "square",
    tta: bool = False,
) -> Dict[str, float]:
    """Evaluate 13 NR + 7 NR-Downstream metrics on CH60 / U45 / SQUID."""
    ds = NonRefUnderwaterDataset(data_root, dataset, size=nr_size, resize=True, resize_mode=nr_resize_mode)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=2)

    accum: Dict[str, float] = {}
    counts: Dict[str, int] = {}
    n_total = 0

    for raw, _ in loader:
        raw = raw.to(device)
        pred = _forward_with_tta(model, raw, tta=tta)
        pred_np = pred[0].permute(1, 2, 0).cpu().numpy()
        raw_np = raw[0].permute(1, 2, 0).cpu().numpy()

        nr = compute_nr_basic_single(pred_np, uciqe_fn=nr_ctx.get_uciqe)
        nr["niqe"] = nr_ctx.niqe_single(pred_np)
        nr["uranker"] = nr_ctx.uranker_single(pred[0])

        ds_enh = compute_nr_downstream_single(pred_np)
        ds_raw = compute_nr_downstream_single(raw_np)
        ds_enh["raw_sift_kp"] = ds_raw["sift_kp"]
        ds_enh["raw_sift_kp_512"] = ds_raw["sift_kp_512"]

        for k, v in {**nr, **ds_enh}.items():
            vf = float(v)
            if np.isfinite(vf):
                accum[k] = accum.get(k, 0.0) + vf
                counts[k] = counts.get(k, 0) + 1
        n_total += 1

    result = {k: float(accum[k] / counts[k]) if counts.get(k, 0) > 0 else float("nan") for k in accum}
    result["count"] = n_total
    return result


def compute_scorecard(metrics_map: Dict[str, float]) -> Dict[str, object]:
    rows = []
    rank1_count = 0
    top3_count = 0
    for metric_key, (hib, table_vals) in BENCHMARK_TABLE.items():
        if metric_key not in metrics_map:
            continue
        ours = metrics_map[metric_key]
        if not np.isfinite(ours):
            continue
        peers = list(table_vals.values())
        if hib:
            rank = 1 + sum(1 for v in peers if v > ours)
            best_peer = max(peers)
        else:
            rank = 1 + sum(1 for v in peers if v < ours)
            best_peer = min(peers)
        total = len(peers) + 1
        if rank == 1:
            rank1_count += 1
        if rank <= 3:
            top3_count += 1
        rows.append(
            {
                "metric": metric_key,
                "ours": ours,
                "best_peer": best_peer,
                "rank": rank,
                "total": total,
                "higher_is_better": hib,
            }
        )
    n = len(rows)
    return {
        "evaluated_metrics": n,
        "rank1_count": rank1_count,
        "rank1_pct": 100.0 * rank1_count / max(1, n),
        "top3_count": top3_count,
        "top3_pct": 100.0 * top3_count / max(1, n),
        "rows": rows,
    }


def _fmt(val: object, prec: int = 4) -> str:
    if isinstance(val, (int, float)) and np.isfinite(val):
        return f"{val:.{prec}f}"
    return "N/A"


def build_markdown_report(
    eff: Dict[str, float],
    fr_results: Dict[str, Dict[str, float]],
    nr_results: Dict[str, Dict[str, float]],
    duo_results: Optional[Dict[str, float]],
    scorecard: Dict[str, object],
    variant_name: str,
) -> str:
    lines = [
        f"# ORM-UIE ({variant_name}) Full 43-Metric Evaluation Report",
        "",
        "## 1. Computational Efficiency (1x3x256x256 FP32, 30-run sync avg)",
        f"- **Params**: {eff['params_M']:.4f}M ({eff['params']:,}; thop: {eff['thop_params_M']:.4f}M)",
        f"- **FLOPs (thop 2xMACs)**: {eff['flops_G']:.4f}G (MACs: {eff['macs_G']:.4f}G)",
        f"- **Runtime**: {eff['runtime_mean_s']:.4f}s/img (median: {eff['runtime_median_s']:.4f}s, FPS: {eff['fps']:.1f})",
        "",
        "## 2. Benchmark Peer Scorecard (33 Metrics)",
        f"- **Rank 1**: {scorecard['rank1_count']}/{scorecard['evaluated_metrics']} ({scorecard['rank1_pct']:.1f}%)",
        f"- **Top 3**: {scorecard['top3_count']}/{scorecard['evaluated_metrics']} ({scorecard['top3_pct']:.1f}%)",
        "",
        "| Metric | Ours | Best Peer | Rank |",
        "|---|---:|---:|---:|",
    ]
    for r in scorecard["rows"]:
        lines.append(f"| {r['metric']} | {r['ours']:.4f} | {r['best_peer']:.4f} | {r['rank']}/{r['total']} |")

    if fr_results:
        lines += [
            "",
            "## 3. Full-Reference Metrics (12 FR + 2 FR-Downstream, 256x256 RGB [0,1])",
            "| Dataset | N | PSNR↑ | MSE↓ | MAE↓ | SSIM(M5)↑ | SSIM(G11)↑ | SSIM(B5)↑ | MS-SSIM↑ | LPIPS↓ | VIFp↑ | PCQI↑ | GMSD↓ | dE00↓ | dE76↓ | SAM(°)↓ | Edge-F1↑ | Sal-Corr↑ |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for ds, r in fr_results.items():
            lines.append(
                f"| {ds} | {int(r['count'])} | {_fmt(r['psnr'])} | {_fmt(r['mse'], 2)} | {_fmt(r['mae'], 2)} | "
                f"{_fmt(r['ssim'])} | {_fmt(r['ssim_gauss11'])} | {_fmt(r['ssim_box5'])} | {_fmt(r['ms_ssim'])} | "
                f"{_fmt(r['lpips_vgg'])} | {_fmt(r['vifp'])} | {_fmt(r['pcqi'])} | {_fmt(r['gmsd'])} | "
                f"{_fmt(r['deltae00'], 3)} | {_fmt(r['deltae76'], 3)} | {_fmt(r['sam_deg'], 3)} | "
                f"{_fmt(r['edge_f1'])} | {_fmt(r['sal_corr'])} |"
            )

    all_nr_tables: List[tuple[str, Dict[str, float]]] = []
    for ds, r in nr_results.items():
        all_nr_tables.append((ds, r))
    for ds, r in fr_results.items():
        all_nr_tables.append((f"{ds} (FR)", r))

    if all_nr_tables:
        lines += [
            "",
            "## 4. No-Reference Image Quality Metrics (13 NR Metrics)",
            "| Dataset | N | UIQM↑ | UICM↑ | UISM↑ | UIConM↑ | UCIQE↑ | CCF↑ | NIQE↓ | URanker↑ | Entropy↑ | AG↑ | SF↑ | Colorfulness↑ | RMS-C↑ |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for label, r in all_nr_tables:
            lines.append(
                f"| {label} | {int(r['count'])} | {_fmt(r['uiqm'])} | {_fmt(r['uicm'], 3)} | {_fmt(r['uism'], 3)} | "
                f"{_fmt(r['uiconm'], 3)} | {_fmt(r['uciqe'])} | {_fmt(r['ccf'], 3)} | {_fmt(r['niqe'])} | "
                f"{_fmt(r['uranker'])} | {_fmt(r['entropy'])} | {_fmt(r['ag'], 3)} | {_fmt(r['sf'], 3)} | "
                f"{_fmt(r['colorfulness'], 2)} | {_fmt(r['rms_contrast'], 2)} |"
            )

    if nr_results:
        lines += [
            "",
            "## 5. Downstream Vision Tasks — Feature / Edge / Saliency (CH60, U45, SQUID)",
            "| Dataset | N | SIFT-KP↑ | SIFT-512↑ | ORB-KP↑ | AKAZE-KP↑ | SIFT-Match↑ | SIFT-Inlier↑ | Canny(%)↑ | Sal-Contrast↑ |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for ds, r in nr_results.items():
            lines.append(
                f"| {ds} | {int(r['count'])} | {_fmt(r['sift_kp'], 2)} | {_fmt(r['sift_kp_512'], 2)} | "
                f"{_fmt(r['orb_kp'], 2)} | {_fmt(r['akaze_kp'], 2)} | {_fmt(r['sift_match'], 2)} | "
                f"{_fmt(r['sift_inlier'], 2)} | {_fmt(r['canny_pct'], 2)} | {_fmt(r['sal_contrast'], 4)} |"
            )

    if duo_results:
        lines += [
            "",
            "## 6. Downstream Vision Tasks — DUO Marine Object Detection (1,111 imgs, Frozen YOLO11)",
            "| mAP@0.50↑ | mAP@0.50:0.95↑ | mAP@0.75↑ | P(@0.25)↑ | R(@0.25)↑ | F1(@0.25)↑ | AP50(holothurian) | AP50(echinus) | AP50(scallop) | AP50(starfish) |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            f"| {_fmt(duo_results['duo_map50'])} | {_fmt(duo_results['duo_map50_95'])} | {_fmt(duo_results['duo_map75'])} | "
            f"{_fmt(duo_results['duo_precision_025'])} | {_fmt(duo_results['duo_recall_025'])} | {_fmt(duo_results['duo_f1_025'])} | "
            f"{_fmt(duo_results.get('duo_ap50_holothurian'))} | {_fmt(duo_results.get('duo_ap50_echinus'))} | "
            f"{_fmt(duo_results.get('duo_ap50_scallop'))} | {_fmt(duo_results.get('duo_ap50_starfish'))} |",
        ]

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ORM-UIE v5+ across all 43 metrics and SQUID/DUO")
    parser.add_argument("--data-root", default="/home/user/UnderWaterDataset")
    parser.add_argument("--ckpt-dir", type=Path, help="Directory with <dataset>/best_ema.pt checkpoints")
    parser.add_argument("--ckpt", type=Path, help="Single checkpoint path (paired with --datasets)")
    parser.add_argument("--ckpt-name", default="best_ema.pt")
    parser.add_argument("--datasets", nargs="*", default=["UIEB", "LSUI", "UFO", "EUVP-s", "EUVP-d"])
    parser.add_argument("--nr-datasets", nargs="*", default=["CH60", "U45", "SQUID"])
    parser.add_argument("--nr-dataset-source", default="UIEB", help="Trained dataset checkpoint used for NR & DUO")
    parser.add_argument("--nr-size", type=int, default=256)
    parser.add_argument("--nr-resize-mode", default="square", choices=["square", "short_side"])
    parser.add_argument("--eval-mode", default="unified256", choices=["unified256", "native"])
    parser.add_argument("--skip-nr", action="store_true")
    parser.add_argument("--eval-duo", action="store_true", help="Run frozen YOLO11 detection on DUO (1,111 test images)")
    parser.add_argument("--eval-duo-raw", action="store_true", help="Also run Raw (unenhanced) baseline on DUO")
    parser.add_argument("--eval-components", action="store_true", help="Log optical vs residual energy attribution")
    parser.add_argument("--squid-stereo-dir", type=Path, default=None, help="Directory with *_LFT.png/*_RGT.png pairs")
    parser.add_argument("--duo-detector", type=Path, default=DEFAULT_DUO_DETECTOR)
    parser.add_argument("--duo-imgsz", type=int, default=640)
    parser.add_argument("--vgg16-path", type=Path, default=DEFAULT_VGG16_PATH)
    parser.add_argument("--lpips-weights", type=Path, default=None)
    parser.add_argument("--variant", default=None)
    parser.add_argument("--use-raw", action="store_true")
    parser.add_argument("--tta", action="store_true", help="Enable 8x dihedral geometric TTA")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = Path(args.data_root)

    lpips_metric = LPIPSVGGMetric(vgg16_path=args.vgg16_path, lpips_weights_path=args.lpips_weights, device=device)
    print(f"[Info] LPIPS mode: {lpips_metric.mode} (calibrated={lpips_metric.calibrated})", flush=True)
    nr_ctx = MambaCueNRContext(device=device)

    fr_results: Dict[str, Dict[str, object]] = {}
    nr_results: Dict[str, Dict[str, float]] = {}
    duo_results: Optional[Dict[str, float]] = None
    duo_raw_results: Optional[Dict[str, float]] = None
    stereo_results: Optional[Dict[str, float]] = None
    metrics_flat: Dict[str, float] = {}
    eff: Optional[Dict[str, float]] = None
    variant_name = args.variant or "v5_gold"

    def _init_eff(m):
        e = benchmark_efficiency_30(m, device, size=256, runs=30)
        if args.tta:
            e["macs_G"] *= 8.0
            e["flops_G"] *= 8.0
            e["flops_2x_G"] *= 8.0
            e["runtime_mean_s"] *= 8.0
            e["runtime_median_s"] *= 8.0
            e["fps"] /= 8.0
        metrics_flat["Params_M"] = e["params_M"]
        metrics_flat["FLOPs_G"] = e["flops_G"]
        metrics_flat["Runtime_s"] = e["runtime_mean_s"]
        return e

    for ds in args.datasets:
        ckpt_path = args.ckpt if args.ckpt is not None else (args.ckpt_dir / ds / args.ckpt_name)
        model, var = load_v5_checkpoint(ckpt_path, variant=args.variant, use_raw=args.use_raw)
        variant_name = var
        model = model.to(device)
        if eff is None:
            eff = _init_eff(model)

        res = evaluate_fr_full(
            model, data_root, ds, device,
            lpips_metric=lpips_metric, nr_ctx=nr_ctx, tta=args.tta,
            eval_mode=args.eval_mode, compute_components=args.eval_components,
        )
        fr_results[ds] = res
        metrics_flat[f"{ds}_SSIM"] = float(res["ssim"])
        metrics_flat[f"{ds}_PSNR"] = float(res["psnr"])
        metrics_flat[f"{ds}_MSE"] = float(res["mse"])
        if ds in ("EUVP-s", "EUVP-d"):
            metrics_flat[f"{ds}_UIQM"] = float(res["uiqm"])
            metrics_flat[f"{ds}_UCIQE"] = float(res["uciqe"])
        print(
            f"[FR {ds} ({args.eval_mode})] PSNR={res['psnr']:.4f} SSIM={res['ssim']:.4f} MS-SSIM={res['ms_ssim']:.4f} "
            f"MSE={res['mse']:.2f} MAE={res['mae']:.2f} LPIPS={res['lpips_vgg']:.4f} "
            f"VIFp={res['vifp']:.4f} PCQI={res['pcqi']:.4f} GMSD={res['gmsd']:.4f} "
            f"dE00={res['deltae00']:.3f} SAM={res['sam_deg']:.3f} EdgeF1={res['edge_f1']:.4f}",
            flush=True,
        )
        if args.eval_components and res.get("components_energy"):
            ce = res["components_energy"]
            print(
                f"  [Energy {ds}] optical_total={ce['share_optical_total_pct']:.1f}% "
                f"(base={ce['share_optical_base_pct']:.1f}%, detail={ce['share_optical_detail_pct']:.1f}%), "
                f"refine={ce['share_refine_pct']:.1f}%",
                flush=True,
            )

    nr_ckpt = args.ckpt if args.ckpt is not None else (args.ckpt_dir / args.nr_dataset_source / args.ckpt_name)
    if (not args.skip_nr) and nr_ckpt.exists():
        model, var = load_v5_checkpoint(nr_ckpt, variant=args.variant, use_raw=args.use_raw)
        variant_name = var
        model = model.to(device)
        if eff is None:
            eff = _init_eff(model)

        prefix_map = {"CH60": "C60", "U45": "U45", "SQUID": "SQUID"}
        for nr_ds in args.nr_datasets:
            res = evaluate_nr_full(
                model,
                data_root,
                nr_ds,
                device,
                nr_ctx=nr_ctx,
                nr_size=args.nr_size,
                nr_resize_mode=args.nr_resize_mode,
                tta=args.tta,
            )
            nr_results[nr_ds] = res
            kp = prefix_map.get(nr_ds, nr_ds)
            if kp in ("C60", "U45"):
                metrics_flat[f"{kp}_UCIQE"] = res["uciqe"]
                metrics_flat[f"{kp}_NIQE"] = res["niqe"]
                metrics_flat[f"{kp}_Uranker"] = res["uranker"]
                metrics_flat[f"{kp}_Entropy"] = res["entropy"]
                metrics_flat[f"{kp}_UIQM"] = res["uiqm"]
                if kp == "C60":
                    metrics_flat["Keypoints"] = res["sift_kp_512"]
            print(
                f"[NR {nr_ds} (N={int(res['count'])})] UIQM={res['uiqm']:.4f} UCIQE={res['uciqe']:.4f} "
                f"CCF={res['ccf']:.3f} NIQE={res['niqe']:.4f} URanker={res['uranker']:.4f} "
                f"Ent={res['entropy']:.4f} SIFT={res['sift_kp']:.1f}({res['sift_kp_512']:.1f}) "
                f"Inlier={res['sift_inlier']:.1f} Canny={res['canny_pct']:.2f}%",
                flush=True,
            )

    if args.eval_duo and nr_ckpt.exists():
        if not Path(args.duo_detector).exists():
            print(f"[WARN] Skipping DUO eval: detector not found at {args.duo_detector}", flush=True)
        else:
            model, _ = load_v5_checkpoint(nr_ckpt, variant=args.variant, use_raw=args.use_raw)
            model = model.to(device)
            duo_results = evaluate_duo_detection(
                enhancer=model,
                data_root=data_root,
                device=device,
                detector_path=args.duo_detector,
                enhance_long_side=args.duo_imgsz,
                yolo_imgsz=args.duo_imgsz,
                tta=args.tta,
            )
            print(
                f"[DUO] mAP50={duo_results['duo_map50']:.4f} mAP50:95={duo_results['duo_map50_95']:.4f} "
                f"mAP75={duo_results['duo_map75']:.4f} P={duo_results['duo_precision_025']:.4f} "
                f"R={duo_results['duo_recall_025']:.4f} F1={duo_results['duo_f1_025']:.4f}",
                flush=True,
            )

    if args.eval_duo_raw:
        if not Path(args.duo_detector).exists():
            print(f"[WARN] Skipping DUO Raw eval: detector not found at {args.duo_detector}", flush=True)
        else:
            duo_raw_results = evaluate_duo_detection(
                enhancer=None,
                data_root=data_root,
                device=device,
                detector_path=args.duo_detector,
                enhance_long_side=args.duo_imgsz,
                yolo_imgsz=args.duo_imgsz,
                tta=False,
            )
            print(
                f"[DUO Raw] mAP50={duo_raw_results['duo_map50']:.4f} mAP50:95={duo_raw_results['duo_map50_95']:.4f} "
                f"mAP75={duo_raw_results['duo_map75']:.4f} P={duo_raw_results['duo_precision_025']:.4f} "
                f"R={duo_raw_results['duo_recall_025']:.4f} F1={duo_raw_results['duo_f1_025']:.4f}",
                flush=True,
            )

    if args.squid_stereo_dir is not None and nr_ckpt.exists():
        model, _ = load_v5_checkpoint(nr_ckpt, variant=args.variant, use_raw=args.use_raw)
        model = model.to(device)
        stereo_results = evaluate_squid_stereo_matching(
            enhancer=model, stereo_dir=args.squid_stereo_dir, device=device, long_side=512
        )
        print(
            f"[SQUID Stereo N={stereo_results['pairs']}] Raw match/inlier="
            f"{stereo_results['raw_stereo_match']:.1f}/{stereo_results['raw_stereo_inlier']:.1f} -> "
            f"Enh match/inlier={stereo_results['enh_stereo_match']:.1f}/{stereo_results['enh_stereo_inlier']:.1f} "
            f"(inlier gain={stereo_results['inlier_gain_pct']:+.1f}%)",
            flush=True,
        )

    assert eff is not None, "No checkpoint evaluated."
    scorecard = compute_scorecard(metrics_flat)
    payload = {
        "variant": variant_name,
        "tta": args.tta,
        "protocol": {
            "eval_mode": args.eval_mode,
            "fr_size": 256 if args.eval_mode == "unified256" else "native",
            "nr_size": args.nr_size,
            "nr_resize_mode": args.nr_resize_mode,
            "lpips_mode": lpips_metric.mode,
            "efficiency_runs": 30,
            "flops_convention": "thop_2x_macs",
        },
        "efficiency": eff,
        "full_reference": fr_results,
        "non_reference": nr_results,
        "duo_detection": duo_results,
        "duo_detection_raw": duo_raw_results,
        "squid_stereo_matching": stereo_results,
        "scorecard": scorecard,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")

    md_text = build_markdown_report(eff, fr_results, nr_results, duo_results, scorecard, variant_name)
    args.out.with_suffix(".md").write_text(md_text, encoding="utf-8")
    print(
        f"\nScorecard ({variant_name}): Rank 1 = {scorecard['rank1_count']}/{scorecard['evaluated_metrics']} "
        f"({scorecard['rank1_pct']:.1f}%), Top 3 = {scorecard['top3_count']}/{scorecard['evaluated_metrics']} "
        f"({scorecard['top3_pct']:.1f}%)",
        flush=True,
    )


if __name__ == "__main__":
    main()
