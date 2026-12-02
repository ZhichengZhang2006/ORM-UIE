"""Step-matched Multiband V3 training with immutable run provenance."""
import argparse
import hashlib
import json
import math
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from metrics_local import paired_metrics
from original_loss import training_loss
from .io import cache_pairs, read_json, save_checkpoint, sha, write_csv, write_json
from .model import Enhancer, equivariance, shift


ARMS = ("R0", "R1", "R2", "R3", "R4")
SHIFTS = tuple((dy, dx) for amount in (-3, -2, -1, 1, 2, 3)
               for dy, dx in ((amount, 0), (0, amount)))


class Views:
    def __init__(self, dataset, seed):
        self.dataset, self.seed = dataset, seed
        self.current = None

    def get(self, step, device):
        position = step * 4
        cycle, offset = divmod(position, len(self.dataset))
        if self.current != cycle:
            self.indices = np.random.default_rng([self.seed, cycle, 71]).permutation(len(self.dataset))
            self.current = cycle
        indices = self.indices[offset:offset+4]
        if len(indices) < 4:
            upcoming = np.random.default_rng([self.seed, cycle+1, 71]).permutation(len(self.dataset))
            indices = np.concatenate((indices, upcoming[:4-len(indices)]))
        rng = np.random.default_rng([self.seed, step, 42])
        x, target = self.dataset.batch(indices, device, rng.random(4) < 0.5)
        dy, dx = SHIFTS[rng.integers(len(SHIFTS))]
        return x, target, dy, dx


def losses(model, views, device):
    x, target, dy, dx = views
    shifted_x, shifted_target = shift(x, dy, dx), shift(target, dy, dx)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        original, shifted = model(torch.cat((x, shifted_x))).chunk(2)
    primary = (training_loss(original, target, x) +
               training_loss(shifted, shifted_target, shifted_x)) / 2
    return primary, equivariance(original, shifted, dy, dx)


def calibrate(model, train, steps, device, output):
    rows = []
    for number in range(16):
        primary, consistency = losses(model, train.get(steps + number, device), device)
        parameter = model.head[-1].weight
        grad_primary = float(torch.autograd.grad(primary, parameter, retain_graph=True)[0].norm())
        grad_shift = float(torch.autograd.grad(consistency, parameter)[0].norm())
        if math.isfinite(grad_primary) and math.isfinite(grad_shift) and min(grad_primary, grad_shift) > 0:
            rows.append(dict(step=steps+number, primary=grad_primary, consistency=grad_shift,
                             ratio=grad_primary/(grad_shift+1e-12)))
    if not rows:
        raise RuntimeError("No valid calibration gradient pairs")
    weight = 0.1 * float(np.median([item["ratio"] for item in rows]))
    result = dict(method="R0 step-200 output head weight, 16 preselected training batches",
                  lambda_shift=weight, valid=len(rows), planned=16, rows=rows)
    write_json(output, result)
    return result


@torch.inference_mode()
def validate(model, validation, device, detailed=False):
    model.eval()
    if detailed:
        import cv2
        from .diagnose import keypoints, sift_metrics
        cv2.setNumThreads(1)
        sift = cv2.SIFT_create(nfeatures=512)
    rows = []
    for start in range(0, len(validation), 4):
        indices = np.arange(start, min(start + 4, len(validation)))
        x, target = validation.batch(indices, device)
        pred = model(x).clamp(0, 1)
        psnr = (-10 * (pred - target).square().mean((1, 2, 3)).clamp_min(1e-12).log10()).tolist()
        for pos, val in enumerate(psnr):
            row = dict(id=validation.ids[indices[pos]], psnr=val)
            if detailed:
                row.update(paired_metrics(pred[pos].permute(1,2,0).cpu().numpy(),
                                          target[pos].permute(1,2,0).cpu().numpy()))
                diffs = []
                for dy, dx in ((0,1),(1,0),(0,2),(2,0),(0,3),(3,0),(0,4),(4,0),(0,8),(8,0)):
                    raw_output = model(shift(x[pos:pos+1], dy, dx)).clamp(0, 1)
                    diffs.append(float(equivariance(pred[pos:pos+1], raw_output, dy, dx, trim=32)))
                    if (dy,dx) == (0,1):
                        features = sift_metrics(keypoints(pred[pos:pos+1],sift),keypoints(raw_output,sift),dy,dx)
                        row.update({f"sift_{name}":value for name,value in features.items()})
                row["mean_shift_mae_trim32"] = sum(diffs)/len(diffs)
            rows.append(row)
    return rows


def state(model, optimizer, step, best, identity, calibration):
    return dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                global_step=step, best=best, identity=identity, lambda_shift=calibration,
                scheduler={"type":"cosine_by_step","last_step":step},
                sampler={"type":"seeded permutations","position":step*4},
                torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                python_rng=random.getstate())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--dataset", default="UIEB")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data", type=Path, default=Path("/home/user/UnderWaterDataset"))
    parser.add_argument("--manifests", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--smoke-steps", type=int, default=0)
    args = parser.parse_args()
    if not args.smoke_steps and (len(args.commit) != 40 or not all(ch in "0123456789abcdef" for ch in args.commit)):
        raise ValueError("Formal runs require a published commit")
    args.out.mkdir(parents=True, exist_ok=True)
    arch = {"R1":"stationary", "R3":"stationary", "R4":"pool-capacity-control"}.get(args.arm, "pool")
    data = {split: cache_pairs(args.manifests, args.data, args.out.parent/"cache", args.dataset, split)
            for split in ("train","val")}
    steps = args.smoke_steps or 64 * math.ceil(len(data["train"])/8)
    code = {str(p):sha(p) for p in (*Path("multiband_v3").glob("*.py"),
                                   Path("original_model.py"),Path("original_loss.py"),Path("metrics_local.py"))}
    cfg = dict(arm=args.arm, dataset=args.dataset, seed=args.seed, arch=arch, budget_updates=steps,
               warmup_original_steps=200, optimizer="AdamW", lr=0.001, min_lr=4e-5,
               weight_decay=0.001, grad_clip=5., anchor_batch=4, views=2,
               protocol="uie-rgb256-shiftpairs-v3p1", original_loss_id="archived-structure-v1",
               data_pipeline_id="v2-frozen-pillow-bilinear-256-shiftpairs",
               eval_protocol_id="rgb-fp32-gaussian11-shift-trim32",
               use_consistency=args.arm in ("R2", "R3"), exploratory=bool(args.smoke_steps))
    cfgsha = hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    hashes = {split:sha(args.manifests/args.dataset/f"{split}.csv") for split in data}
    idpath = args.out/"manifest.json"
    checks = args.out/"checkpoints"
    checks.mkdir(exist_ok=True)
    now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    identity = dict(**cfg, version="v3.0-dev", model_family="Multiband-UIE",
                    architecture_id=arch, loss_id="archived-structure-v1+shift" if cfg["use_consistency"] else "archived-structure-v1",
                    git_commit=args.commit, git_dirty=bool(args.smoke_steps), config_sha256=cfgsha,
                    dataset_manifest_sha256=hashes, source_sha256=code, parent_run_id=None,
                    parent_checkpoint_sha256=None, train_count=len(data["train"]), validation_count=len(data["val"]),
                    run_id=f"MB3-{args.arm}-{args.dataset}-s{args.seed}-{now}-g{args.commit[:8]}-c{cfgsha[:8]}")
    if idpath.exists():
        earlier = read_json(idpath)
        identity["run_id"] = earlier["run_id"]
        if earlier != identity:
            raise ValueError("Run provenance changed, use a new output directory")
    else:
        write_json(idpath, identity)
        write_json(args.out/"config.resolved.yaml", cfg)
    if (args.out/"COMPLETE").exists():
        return
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    random.seed(args.seed)
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")
    environment = dict(torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                       nvidia_smi=subprocess.check_output(["nvidia-smi","--query-gpu=driver_version","--format=csv,noheader"],text=True).strip(),
                       deterministic=torch.are_deterministic_algorithms_enabled(),
                       cudnn_benchmark=torch.backends.cudnn.benchmark,
                       torch_threads=torch.get_num_threads(), amp="bf16/FP32 loss", scaler=None)
    write_json(args.out/"environment.txt", environment)
    model = Enhancer(stationary=arch=="stationary", capacity_control=args.arm=="R4").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    views = Views(data["train"], args.seed)
    validation = data["val"]
    best, start, calibration = -math.inf, 0, None
    last = checks/"last.pt"
    history = args.out/"training_metrics.jsonl"
    if last.exists():
        checkpoint = torch.load(last, map_location="cpu", weights_only=True)
        if checkpoint["identity"] != identity:
            raise ValueError("Checkpoint does not match the run")
        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        start, best, calibration = checkpoint["global_step"], checkpoint["best"], checkpoint["lambda_shift"]
        torch.set_rng_state(checkpoint["torch_rng"])
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        random.setstate(checkpoint["python_rng"])
        records = [line for line in history.read_text().splitlines() if json.loads(line)["step"] < start] if history.exists() else []
        if "record" in checkpoint:
            records.append(json.dumps(checkpoint["record"], allow_nan=False))
        history.write_text("\n".join(records) + ("\n" if records else ""), encoding="utf-8")
        if checkpoint.get("is_best"):
            save_checkpoint(checks/"best.pt", checkpoint)
    if cfg["use_consistency"]:
        shared = read_json(args.calibration)["lambda_shift"]
        if calibration is not None and calibration != shared:
            raise ValueError("Shared calibration changed")
        calibration = shared
    last_step_loss = None
    for step in range(start, steps):
        model.train()
        lr = cfg["min_lr"] + (cfg["lr"] - cfg["min_lr"])*(1 + math.cos(math.pi*step/max(1, steps-1)))/2
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        primary, consistency = losses(model, views.get(step, device), device)
        loss = primary + consistency * (calibration if cfg["use_consistency"] and step >= 200 else 0)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at update {step+1}")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"], error_if_nonfinite=True)
        optimizer.step()
        last_step_loss = float(loss)
        tick = step+1
        if args.arm == "R0" and tick == 200:
            calibrate(model, views, tick, device, args.calibration)
        if tick % 50 == 0 or tick == steps:
            print(f"{identity['run_id']} {tick}/{steps} reconstruction={float(primary):.5f} "
                  f"shift={float(consistency):.6f} grad={float(norm):.6f}", flush=True)
        if tick % 400 == 0 or tick in (200, steps):
            rows = validate(model, validation, device)
            score = sum(row["psnr"] for row in rows)/len(rows)
            improved = score > best
            if improved:
                best = score
            save = state(model, optimizer, tick, best, identity, calibration)
            record = dict(step=tick, validation_psnr=score, lr=lr, train_loss=last_step_loss,
                          reconstruction=float(primary), shift_mae=float(consistency))
            save.update(record=record, is_best=improved)
            save_checkpoint(last, save)
            if improved:
                save_checkpoint(checks/"best.pt", save)
            with history.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, allow_nan=False)+"\n")
            print(record, flush=True)
    chosen = torch.load(checks/"best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(chosen["model"], strict=True)
    rows = validate(model, validation, device, detailed=not args.smoke_steps)
    write_csv(args.out/"validation_per_image.csv", rows)
    summary = {key:sum(row[key] for row in rows)/len(rows) for key in rows[0] if key != "id"}
    summary.update(run_id=identity["run_id"], arm=args.arm, dataset=args.dataset, best_step=chosen["global_step"],
                   completed_updates=steps, scene_samples=4*steps, view_samples=8*steps,
                   parameters=sum(p.numel() for p in model.parameters()), best_sha256=sha(checks/"best.pt"),
                   last_sha256=sha(last), lambda_shift=calibration, metrics_sha256=sha(args.out/"validation_per_image.csv"))
    write_json(args.out/"summary.json", summary)
    (args.out/"COMPLETE").touch()


if __name__ == "__main__":
    main()

