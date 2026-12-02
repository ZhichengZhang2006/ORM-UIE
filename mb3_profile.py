"""Same-device batch-1 FP32 benchmark for the archived and V3 models."""
import argparse
import subprocess
from pathlib import Path

import numpy as np
import torch

from original_model import MultibandEnhancer
from multiband_v3.diagnose import load
from multiband_v3.io import read_json, sha, write_json
from multiband_v3.model import Enhancer


@torch.inference_mode()
def timed(model, image):
    rounds = []
    for _ in range(5):
        for _ in range(50):
            model(image)
        torch.cuda.synchronize()
        resident = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        starts, ends = [[torch.cuda.Event(enable_timing=True) for _ in range(200)] for _ in range(2)]
        for start,end in zip(starts,ends):
            start.record()
            model(image)
            end.record()
        torch.cuda.synchronize()
        seconds = [start.elapsed_time(end) for start,end in zip(starts,ends)]
        extra_peak_mib = (torch.cuda.max_memory_allocated() - resident)/2**20
        rounds.append(dict(median_ms=float(np.median(seconds)), p95_ms=float(np.percentile(seconds, 95)),
                           extra_peak_mib=extra_peak_mib))
    return {"rounds":rounds, "median_ms":float(np.median([r["median_ms"] for r in rounds])),
            "median_p95_ms":float(np.median([r["p95_ms"] for r in rounds])),
            "parameters":sum(value.numel() for value in model.parameters())}


def gpu_state():
    return subprocess.check_output(["nvidia-smi","--query-gpu=name,power.draw,power.limit,memory.used,utilization.gpu",
                                    "--format=csv,noheader"], text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit = read_json("V2_SNAPSHOT.json")
    chk = audit["checkpoints"]
    image = torch.rand((1,3,256,256), device="cuda", generator=torch.Generator(device="cuda").manual_seed(42))
    before = gpu_state()
    results = {}
    for arm in ("A0","A1"):
        exact = chk[f"UIEB-{arm}"]["sha256"]
        checkpoint = args.frozen/f"UIEB-{arm}.pt"
        if sha(checkpoint) != exact:
            raise ValueError(f"Archived model weight changed: {checkpoint}")
        if arm == "A0":
            model = MultibandEnhancer().cuda().eval()
            model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True)["model"])
        else:
            model = load(checkpoint,exact,arm)
        results[arm] = dict(checkpoint_sha256=exact, **timed(model,image))
        del model
    for path in sorted(args.runs.glob("*/checkpoints/best.pt")):
        run = path.parents[1]
        if not (run/"COMPLETE").exists():
            continue
        summary = read_json(run/"summary.json")
        digest = sha(path)
        if summary["best_sha256"] != digest:
            raise ValueError(f"Checkpoint changed: {path}")
        arm = run.name
        model = Enhancer(stationary=arm in ("R1","R3"),capacity_control=arm=="R4").cuda().eval()
        model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["model"])
        results[arm] = dict(checkpoint_sha256=digest, **timed(model,image))
        del model
    for record in results.values():
        record["latency_ratio_to_A0"] = record["median_ms"]/results["A0"]["median_ms"]
    write_json(args.output,dict(geometry="NCHW 1×3×256×256", precision="FP32",
                              tf32_conv=torch.backends.cudnn.allow_tf32,
                              before=before, after=gpu_state(), results=results, source_sha256=sha(__file__)))


if __name__ == "__main__":
    main()

