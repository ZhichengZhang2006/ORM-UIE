"""Unified evaluation & benchmark scorecard for ORM-UIE v5.

Directly imports MambaCue's Evaluator and URanker for 100% aligned protocol
across the 5 full-reference datasets (UIEB, LSUI, UFO, EUVP-s, EUVP-d),
2 non-reference datasets (CH60, U45), thop Params/FLOPs, GPU latency, and
C60 SIFT keypoints.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.metrics import structural_similarity
from thop import profile
from torch.utils.data import DataLoader

from .data import NonRefUnderwaterDataset, PairedUnderwaterDataset
from .model import build_v5_model


MAMBACUE_ROOT = Path("/home/user/MambaCue")


# Full benchmark table extracted from user's Excel sheets (Sheet1, Sheet2, Sheet4, Sheet6)
# Format per metric: (higher_is_better: bool, {model_name: value})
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
    "EUVP-s_UCIQE": (True, {"WWE-UIE": 0.3895, "Phaseformer": 0.4252, "CDF-UIE": 0.3877, "SS-UIE": 0.469637, "AquaClarity": 0.2725, "CCL-Net": 0.3693, "FDCE-Net": 27.622949, "WaterNet": 0.335687, "MambaCue": 0.3435}),
    # Sheet 1: EUVP-d
    "EUVP-d_SSIM": (True, {"WWE-UIE": 0.9117, "Phaseformer": 0.9025, "CDF-UIE": 0.8943, "SS-UIE": 0.84155, "AquaClarity": 0.8992, "CCL-Net": 0.9168, "FDCE-Net": 0.897491, "WaterNet": 0.913074, "SFG-Net": 0.8958, "MambaCue": 0.9112}),
    "EUVP-d_PSNR": (True, {"WWE-UIE": 22.4881, "Phaseformer": 22.1492, "CDF-UIE": 21.9788, "SS-UIE": 21.470608, "AquaClarity": 22.0318, "CCL-Net": 22.8616, "FDCE-Net": 21.7573, "WaterNet": 22.543, "SFG-Net": 21.8709, "MambaCue": 22.6687}),
    "EUVP-d_MSE": (False, {"WWE-UIE": 568.251565, "CDF-UIE": 579.221, "SS-UIE": 628.883456, "AquaClarity": 605.5778, "CCL-Net": 497.96145, "FDCE-Net": 626.0012, "WaterNet": 554.06166, "MambaCue": 540.9587}),
    "EUVP-d_UIQM": (True, {"WWE-UIE": 3.3239, "Phaseformer": 3.5567, "CDF-UIE": 2.8883, "SS-UIE": 3.335136, "AquaClarity": 2.7845, "CCL-Net": 3.4114, "FDCE-Net": 1.694986, "WaterNet": 3.613147, "MambaCue": 3.1516}),
    "EUVP-d_UCIQE": (True, {"WWE-UIE": 0.337, "Phaseformer": 0.4017, "CDF-UIE": 0.3587, "SS-UIE": 0.347061, "AquaClarity": 0.2637, "CCL-Net": 0.3243, "FDCE-Net": 27.971852, "WaterNet": 0.300836, "MambaCue": 0.311}),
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


def _import_mambacue():
    if str(MAMBACUE_ROOT) not in sys.path:
        sys.path.insert(0, str(MAMBACUE_ROOT))
    from utils.metrics import Evaluator
    from utils.uranker.uranker_utils import build_model as build_uranker, get_option
    return Evaluator, build_uranker, get_option


def load_v5_checkpoint(ckpt_path: Path, variant: Optional[str] = None, use_raw: bool = False):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    var = variant or ckpt.get("variant", "v5_base")
    model = build_v5_model(var)
    if use_raw and "model" in ckpt:
        state = ckpt["model"]
    elif "ema_model" in ckpt:
        state = ckpt["ema_model"]
    elif "model" in ckpt:
        state = ckpt["model"]
    else:
        state = ckpt
    model.load_state_dict(state, strict=True)
    return model, var


@torch.inference_mode()
def evaluate_fr(model, data_root: Path, dataset: str, device: torch.device) -> Dict[str, float]:
    Evaluator, _, _ = _import_mambacue()
    evaluator = Evaluator(full_reference=True)
    ds = PairedUnderwaterDataset(data_root, dataset, "test", train=False, preload=False)
    loader = DataLoader(ds, batch_size=4, shuffle=False, num_workers=2)
    model.eval()

    ssims_g11 = []
    delta_es = []
    for raw, target, _ in loader:
        raw_dev = raw.to(device)
        pred = model(raw_dev).float().clamp(0.0, 1.0)
        pred_np = pred.cpu().numpy().astype(np.float32).transpose(0, 2, 3, 1)
        targ_np = target.numpy().astype(np.float32).transpose(0, 2, 3, 1)
        evaluator.evaluation(pred_np, targ_np)

        for p_img, t_img in zip(pred_np, targ_np):
            ssims_g11.append(
                float(
                    structural_similarity(
                        t_img,
                        p_img,
                        data_range=1.0,
                        channel_axis=-1,
                        gaussian_weights=True,
                        sigma=1.5,
                        use_sample_covariance=False,
                        win_size=11,
                    )
                )
            )
            delta_es.append(float(deltaE_ciede2000(rgb2lab(p_img), rgb2lab(t_img)).mean()))

    res = evaluator.get_results()
    res["ssim_gauss11"] = float(np.mean(ssims_g11))
    res["deltae00"] = float(np.mean(delta_es))
    res["count"] = len(ds)
    return res


@torch.inference_mode()
def evaluate_nr(model, data_root: Path, dataset: str, device: torch.device) -> Dict[str, float]:
    _, build_uranker, get_option = _import_mambacue()
    from utils.metrics import getEntropy, getNIQE, getUCIQE, getUIQM, preprocessing

    prev_cwd = Path.cwd()
    os.chdir(MAMBACUE_ROOT)
    try:
        options = get_option(str(MAMBACUE_ROOT / "utils/uranker/URanker.yaml"))
        options["model"]["resume_ckpt_path"] = str(MAMBACUE_ROOT / "utils/uranker/URanker_ckpt.pth")
        uranker_model = build_uranker(options["model"]).to(device).eval()

        ds = NonRefUnderwaterDataset(data_root, dataset, short_side=256, resize=True)
        loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=1)
        model.eval()

        sift_unlim = cv2.SIFT_create()
        sift_512 = cv2.SIFT_create(nfeatures=512)
        kp_pred_unlim, kp_raw_unlim, kp_pred_512, kp_raw_512 = [], [], [], []
        uciqe_sum = 0.0
        niqe_sum = 0.0
        uranker_sum = 0.0
        entropy_sum = 0.0
        uiqm_sum = 0.0
        count = 0

        for raw, _ in loader:
            raw_dev = raw.to(device)
            pred = model(raw_dev).float().clamp(0.0, 1.0)
            pred_np = pred.cpu().numpy().astype(np.float32).transpose(0, 2, 3, 1)

            uciqe_sum += getUCIQE(pred_np)
            niqe_sum += getNIQE(pred_np)
            entropy_sum += getEntropy(pred_np)
            uiqm_sum += getUIQM(pred_np)
            ur_in = preprocessing(pred)
            uranker_sum += float(uranker_model(**ur_in)["final_result"].squeeze(-1).squeeze(-1).sum().item())
            count += pred.shape[0]

            raw_np = raw.numpy().astype(np.float32).transpose(0, 2, 3, 1)[0]
            p_u8 = np.rint(pred_np[0] * 255.0).astype(np.uint8)
            r_u8 = np.rint(raw_np * 255.0).astype(np.uint8)
            p_gray = cv2.cvtColor(p_u8, cv2.COLOR_RGB2GRAY)
            r_gray = cv2.cvtColor(r_u8, cv2.COLOR_RGB2GRAY)

            kp_pred_unlim.append(len(sift_unlim.detect(p_gray, None)))
            kp_raw_unlim.append(len(sift_unlim.detect(r_gray, None)))
            kp_pred_512.append(len(sift_512.detect(p_gray, None)))
            kp_raw_512.append(len(sift_512.detect(r_gray, None)))

        return {
            "uciqe": float(uciqe_sum / count),
            "niqe": float(niqe_sum / count),
            "uranker": float(uranker_sum / count),
            "entropy": float(entropy_sum / count),
            "uiqm": float(uiqm_sum / count),
            "keypoints_unlim": float(np.mean(kp_pred_unlim)),
            "keypoints_raw_unlim": float(np.mean(kp_raw_unlim)),
            "keypoints_512": float(np.mean(kp_pred_512)),
            "keypoints_raw_512": float(np.mean(kp_raw_512)),
            "count": int(len(ds)),
        }
    finally:
        os.chdir(prev_cwd)


@torch.inference_mode()
def benchmark_efficiency(model, device: torch.device, size: int = 256) -> Dict[str, float]:
    model.eval()
    dummy = torch.randn(1, 3, size, size, device=device)
    macs, params = profile(model, inputs=(dummy,), verbose=False)

    # Warmup & CUDA event timing (FP32 batch=1)
    for _ in range(25):
        _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
        times = []
        for _ in range(100):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            _ = model(dummy)
            e.record()
            torch.cuda.synchronize()
            times.append(s.elapsed_time(e) / 1000.0)
    else:
        times = []
        for _ in range(20):
            t0 = time.perf_counter()
            _ = model(dummy)
            times.append(time.perf_counter() - t0)

    return {
        "params": int(params),
        "params_M": float(params / 1e6),
        "macs_G": float(macs / 1e9),
        "flops_2x_G": float(2.0 * macs / 1e9),
        "runtime_median_s": float(np.median(times)),
        "runtime_mean_s": float(np.mean(times)),
    }


def compute_scorecard(metrics_map: Dict[str, float]) -> Dict[str, object]:
    rows = []
    rank1_count = 0
    top3_count = 0
    for metric_key, (hib, table_vals) in BENCHMARK_TABLE.items():
        if metric_key not in metrics_map:
            continue
        ours = metrics_map[metric_key]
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ORM-UIE v5 and compute benchmark scorecard")
    parser.add_argument("--data-root", default="/home/user/UnderWaterDataset")
    parser.add_argument("--ckpt-dir", type=Path, help="Directory with <dataset>/best_ema.pt checkpoints")
    parser.add_argument("--ckpt", type=Path, help="Single checkpoint path (paired with --datasets)")
    parser.add_argument("--ckpt-name", default="best_ema.pt")
    parser.add_argument("--datasets", nargs="+", default=["UIEB", "LSUI", "UFO", "EUVP-s", "EUVP-d"])
    parser.add_argument("--nr-dataset-source", default="UIEB", help="Which trained dataset checkpoint to use for CH60/U45")
    parser.add_argument("--skip-nr", action="store_true")
    parser.add_argument("--variant", default=None)
    parser.add_argument("--use-raw", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = Path(args.data_root)

    fr_results = {}
    nr_results = {}
    metrics_flat: Dict[str, float] = {}
    eff = None

    for ds in args.datasets:
        ckpt_path = args.ckpt if args.ckpt is not None else (args.ckpt_dir / ds / args.ckpt_name)
        model, var = load_v5_checkpoint(ckpt_path, variant=args.variant, use_raw=args.use_raw)
        model = model.to(device)
        if eff is None:
            eff = benchmark_efficiency(model, device, size=256)
            metrics_flat["Params_M"] = eff["params_M"]
            metrics_flat["FLOPs_G"] = eff["macs_G"]
            metrics_flat["Runtime_s"] = eff["runtime_median_s"]

        res = evaluate_fr(model, data_root, ds, device)
        fr_results[ds] = res
        metrics_flat[f"{ds}_SSIM"] = res["ssim"]
        metrics_flat[f"{ds}_PSNR"] = res["psnr"]
        metrics_flat[f"{ds}_MSE"] = res["mse"]
        if ds in ("EUVP-s", "EUVP-d"):
            metrics_flat[f"{ds}_UIQM"] = res["uiqm"]
            metrics_flat[f"{ds}_UCIQE"] = res["uciqe"]
        print(
            f"[FR {ds}] SSIM={res['ssim']:.4f} PSNR={res['psnr']:.4f} MSE={res['mse']:.2f} "
            f"UIQM={res['uiqm']:.4f} UCIQE={res['uciqe']:.4f} (G11={res['ssim_gauss11']:.4f}, dE00={res['deltae00']:.3f})",
            flush=True,
        )

    if not args.skip_nr:
        nr_ckpt = args.ckpt if args.ckpt is not None else (args.ckpt_dir / args.nr_dataset_source / args.ckpt_name)
        if nr_ckpt.exists():
            model, _ = load_v5_checkpoint(nr_ckpt, variant=args.variant, use_raw=args.use_raw)
            model = model.to(device)
            for nr_ds, key_prefix in [("CH60", "C60"), ("U45", "U45")]:
                res = evaluate_nr(model, data_root, nr_ds, device)
                nr_results[nr_ds] = res
                metrics_flat[f"{key_prefix}_UCIQE"] = res["uciqe"]
                metrics_flat[f"{key_prefix}_NIQE"] = res["niqe"]
                metrics_flat[f"{key_prefix}_Uranker"] = res["uranker"]
                metrics_flat[f"{key_prefix}_Entropy"] = res["entropy"]
                metrics_flat[f"{key_prefix}_UIQM"] = res["uiqm"]
                if key_prefix == "C60":
                    metrics_flat["Keypoints"] = res["keypoints_512"]
                print(
                    f"[NR {nr_ds}] UCIQE={res['uciqe']:.4f} NIQE={res['niqe']:.4f} Uranker={res['uranker']:.4f} "
                    f"Entropy={res['entropy']:.4f} UIQM={res['uiqm']:.4f} "
                    f"KP(unlim/512)={res['keypoints_unlim']:.2f}/{res['keypoints_512']:.2f} "
                    f"(raw={res['keypoints_raw_unlim']:.2f}/{res['keypoints_raw_512']:.2f})",
                    flush=True,
                )

    scorecard = compute_scorecard(metrics_flat)
    payload = {
        "efficiency": eff,
        "full_reference": fr_results,
        "non_reference": nr_results,
        "scorecard": scorecard,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")

    md_lines = [
        "# ORM-UIE v5.0 Scorecard",
        "",
        f"- **Params**: {eff['params_M']:.3f}M ({eff['params']:,})",
        f"- **FLOPs (thop MACs)**: {eff['macs_G']:.3f}G (2×MACs: {eff['flops_2x_G']:.3f}G)",
        f"- **Runtime (A100 FP32 256×256)**: {eff['runtime_median_s']:.4f}s/img",
        f"- **Rank 1**: {scorecard['rank1_count']}/{scorecard['evaluated_metrics']} ({scorecard['rank1_pct']:.1f}%)",
        f"- **Top 3**: {scorecard['top3_count']}/{scorecard['evaluated_metrics']} ({scorecard['top3_pct']:.1f}%)",
        "",
        "| Metric | ORM-v5 | Best Peer | Rank |",
        "|---|---:|---:|---:|",
    ]
    for r in scorecard["rows"]:
        md_lines.append(f"| {r['metric']} | {r['ours']:.4f} | {r['best_peer']:.4f} | {r['rank']}/{r['total']} |")
    md_path = args.out.with_suffix(".md")
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(
        f"\nScorecard: Rank 1 = {scorecard['rank1_count']}/{scorecard['evaluated_metrics']} ({scorecard['rank1_pct']:.1f}%), "
        f"Top 3 = {scorecard['top3_count']}/{scorecard['evaluated_metrics']} ({scorecard['top3_pct']:.1f}%)",
        flush=True,
    )


if __name__ == "__main__":
    main()
