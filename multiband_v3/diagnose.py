"""Frozen residual intervention, image-shift and joint box-fit diagnostics."""
import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from metrics_local import paired_metrics
from orm_model import build_model
from .io import cache_pairs, read_json, sha, write_csv, write_json
from .model import Enhancer, components, equivariance, shift

STRENGTH = (0., 0.5, 1.)
OFFSETS = tuple((dy, dx) for n in (1, 2, 3, 4, 8) for dy, dx in ((n, 0), (0, n)))


def box_fit(raw, color, detail, target, block):
    """Exactly minimize a 2x2 block least-squares problem over the unit box."""
    pool = lambda x: F.avg_pool2d(x.mean(1, keepdim=True), block)
    residual = target - raw
    a, b, c = pool(color.square()), pool(color*detail), pool(detail.square())
    u, v = pool(color*residual), pool(detail*residual)
    zero, one = torch.zeros_like(a), torch.ones_like(a)
    eps = 1e-14
    determinant = a*c - b*b
    stable = determinant > eps * torch.maximum(one, a*c)
    divisor = torch.where(stable, determinant, one)
    alpha, beta = (u*c - v*b)/divisor, (v*a - u*b)/divisor
    inside = stable & (alpha >= 0) & (alpha <= 1) & (beta >= 0) & (beta <= 1)
    candidates = [(zero, (v/c.clamp_min(eps)).clamp(0, 1)),
                  (one, ((v-b)/c.clamp_min(eps)).clamp(0, 1)),
                  ((u/a.clamp_min(eps)).clamp(0, 1), zero),
                  (((u-b)/a.clamp_min(eps)).clamp(0, 1), one),
                  (torch.where(inside, alpha, zero), torch.where(inside, beta, zero))]
    xs = torch.stack([pair[0] for pair in candidates])
    ys = torch.stack([pair[1] for pair in candidates])
    scores = a*xs.square()+2*b*xs*ys+c*ys.square()-2*u*xs-2*v*ys
    best = scores.argmin(0, keepdim=True)
    x, y = [weights.gather(0, best).squeeze(0).repeat_interleave(block, -2).repeat_interleave(block, -1)
            for weights in (xs, ys)]
    return raw+x*color+y*detail, float(x.mean()), float(y.mean())


def array(image):
    return image[0].permute(1,2,0).cpu().numpy()


def rgb8(image):
    return np.rint(array(image.clamp(0,1))*255).astype(np.uint8)


def keypoints(image, sift):
    gray = cv2.cvtColor(rgb8(image), cv2.COLOR_RGB2GRAY)
    mask = np.zeros(gray.shape, np.uint8)
    mask[8:-8, 8:-8] = 255
    points, descriptors = sift.detectAndCompute(gray, mask)
    if len(points) > 512:
        indices = sorted(range(len(points)), key=lambda i:-points[i].response)[:512]
        return [points[i] for i in indices], descriptors[indices]
    return points, descriptors


def sift_metrics(first, second, dy, dx):
    p, desc_a = first
    q, desc_b = second
    height, width = 256, 256
    pxy = np.array([item.pt for item in p]).reshape(-1, 2) + (dx,dy)
    qxy = np.array([item.pt for item in q]).reshape(-1, 2)
    valid_p = np.all((pxy >= 8) & (pxy < (width-8,height-8)), axis=1)
    source_q = qxy - (dx, dy)
    valid_q = np.all((source_q >= 8) & (source_q < (width-8,height-8)), axis=1)
    pxy, qxy = pxy[valid_p], qxy[valid_q]
    if not len(pxy) or not len(qxy):
        return dict(repeatability=0., correct_matches=0, input_keypoints=len(pxy), moved_keypoints=len(qxy))
    distances = ((pxy[:,None]-qxy[None])**2).sum(-1)
    nearest = distances.argmin(1)
    mutual = distances.argmin(0)[nearest] == np.arange(len(pxy))
    repeated = ((distances.min(1) <= 9.) & mutual).sum()
    matches = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True).match(desc_a[valid_p],desc_b[valid_q])
    correct = sum(distances[m.queryIdx,m.trainIdx] <= 9. for m in matches)
    return dict(repeatability=float(repeated/min(len(pxy),len(qxy))), correct_matches=int(correct),
                input_keypoints=len(pxy), moved_keypoints=len(qxy))


def aggregate(rows, grouped):
    partitions = defaultdict(list)
    for row in rows:
        partitions[tuple(row[key] for key in grouped)].append(row)
    result = []
    for keys, items in partitions.items():
        scores = {key:sum(row[key] for row in items)/len(items) for key in items[0]
                  if key not in grouped and isinstance(items[0][key], (int,float))}
        result.append(dict(zip(grouped, keys), count=len(items), **scores))
    return result


def load(path, expected, variant):
    if sha(path) != expected:
        raise ValueError(f"Frozen checkpoint bytes changed: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("smoke") or checkpoint["config"]["variant"] != variant:
        raise ValueError(f"Unexpected checkpoint identity: {path}")
    model = Enhancer() if variant == "A0" else build_model(variant)
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.cuda().eval()


@torch.inference_mode()
def diagnose(args):
    audit = read_json(args.snapshot)
    device = torch.device("cuda")
    sift = cv2.SIFT_create(nfeatures=512)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    grid, geometry, fits, recovery = [], [], [], []
    for dataset in args.datasets:
        validation = cache_pairs(args.frozen/"manifests", args.data, args.out/"cache", dataset, "val")
        for arm in ("A0","A1"):
            key = f"{dataset}-{arm}"
            model = load(args.frozen/f"{key}.pt", audit["checkpoints"][key]["sha256"], arm)
            max_before, max_after = 0., 0.
            for index, name in enumerate(validation.ids[:args.limit or None]):
                raw, target = validation.batch(np.array([index]), device)
                ref, color, detail, fields = components(model, raw, arm)
                rebuilt = raw + color + detail
                max_before = max(max_before, float((ref-rebuilt).abs().amax()))
                max_after = max(max_after, float((ref.clamp(0,1)-rebuilt.clamp(0,1)).abs().amax()))
                if max_before > 2e-6 or max_after > 2e-6:
                    raise ValueError(f"D0 reconstruction mismatch {dataset}/{arm}/{name}")
                shifted_raw = shift(raw, 0, 1)
                _, moved_color, moved_detail, _ = components(model, shifted_raw, arm)
                rowid = dict(dataset=dataset, arm=arm, id=name)
                for a in STRENGTH:
                    for b in STRENGTH:
                        value = (raw+a*color+b*detail).clamp(0,1)
                        moved = (shifted_raw+a*moved_color+b*moved_detail).clamp(0,1)
                        quality = paired_metrics(array(value), array(target))
                        metric = sift_metrics(keypoints(value,sift),keypoints(moved,sift),0,1)
                        grid.append(dict(**rowid, alpha_color=a, alpha_detail=b, **quality, **metric))
                        if index < 3:
                            panel = args.out/"samples"/dataset/arm/f"{index}_{a}_{b}.png"
                            panel.parent.mkdir(parents=True, exist_ok=True)
                            Image.fromarray(rgb8(value)).save(panel)
                ref_sift = keypoints(ref,sift)
                for dy, dx in OFFSETS:
                    moved, c1, d1, p1 = components(model, shift(raw,dy,dx), arm)
                    row = dict(**rowid, dy=dy, dx=dx)
                    for trim in (0,32):
                        values = {"full":(ref,moved),"clipped":(ref.clamp(0,1),moved.clamp(0,1)),
                                  "color":(color,c1),"detail":(detail,d1),"coeff":(fields,p1)}
                        for label, (first, second) in values.items():
                            row[f"{label}_trim{trim}"] = float(equivariance(first,second,dy,dx,trim))
                    feature_a = sift_metrics(ref_sift,keypoints(moved,sift),dy,dx)
                    feature_b = sift_metrics(ref_sift,keypoints(shift(ref,dy,dx),sift),dy,dx)
                    row.update({f"enhance_after_shift_{k}":v for k,v in feature_a.items()})
                    row.update({f"shift_after_enhance_{k}":v for k,v in feature_b.items()})
                    geometry.append(row)
                for block in (256,32):
                    fit, a, b = box_fit(raw,color,detail,target,block)
                    metrics = paired_metrics(array(fit.clamp(0,1)),array(target))
                    fits.append(dict(**rowid, block=block, alpha_color=a,alpha_detail=b,
                                     mse_unclipped=float((fit-target).square().mean()), **metrics))
                if (index+1)%40==0:
                    print(dataset,arm,index+1,len(validation),flush=True)
            recovery.append(dict(dataset=dataset,arm=arm,max_unclipped=max_before,max_clipped=max_after,
                                 checkpoint_sha256=audit["checkpoints"][key]["sha256"]))
    for name, rows, groups in (("D1_strength_grid",grid,("dataset","arm","alpha_color","alpha_detail")),
                               ("D2_shift_profile",geometry,("dataset","arm","dy","dx")),
                               ("D3_box_fit",fits,("dataset","arm","block"))):
        write_csv(args.out/f"{name}_per_image.csv", rows)
        write_csv(args.out/f"{name}.csv", aggregate(rows,groups))
    write_json(args.out/"provenance.json",dict(protocol="v2-frozen-rgb256; integer replicated shift; SIFT 512, mutual geometry and cross-check descriptors at 3 px",
                                               source_sha256=sha(__file__), smoke=bool(args.limit), recovery=recovery,
                                               datasets={d:sha(args.frozen/"manifests"/d/"val.csv") for d in args.datasets}))
    (args.out/"COMPLETE").touch()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frozen",type=Path,required=True)
    p.add_argument("--snapshot",type=Path,default=Path("V2_SNAPSHOT.json"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--data",type=Path,default=Path("/home/user/UnderWaterDataset"))
    p.add_argument("--datasets",nargs="+",default=["UIEB","LSUI"])
    p.add_argument("--limit",type=int,default=0)
    diagnose(p.parse_args())


if __name__=="__main__":
    main()

