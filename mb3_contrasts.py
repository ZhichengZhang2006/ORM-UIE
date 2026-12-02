"""Paired bootstrap summaries on matched development image IDs."""
import argparse
from pathlib import Path

import numpy as np

from multiband_v3.io import read_csv, write_json

FIELDS = ("psnr", "ssim", "deltae00", "mean_shift_mae_trim32", "sift_repeatability",
          "sift_correct_matches")


def images(run):
    if not (run/"COMPLETE").is_file():
        raise ValueError(f"Training run is still incomplete: {run}")
    entries = read_csv(run/"validation_per_image.csv")
    by_id = {row["id"]:row for row in entries}
    if len(entries)!=len(by_id):
        raise ValueError(f"Duplicate validation IDs in {run}")
    return by_id


def contrasts(root):
    result = {}
    for directory in sorted(root.iterdir()):
        if not directory.is_dir() or not (directory/"R0/COMPLETE").is_file():
            continue
        baseline = images(directory/"R0")
        ids = sorted(baseline)
        if not ids:
            raise ValueError(f"No validation images within {directory}")
        indices = np.random.default_rng(42).integers(0,len(ids),size=(10000,len(ids)))
        tests = {}
        for candidate in sorted(directory.glob("R[1-4]")):
            if not (candidate/"COMPLETE").is_file():
                continue
            other = images(candidate)
            if set(other)!=set(baseline):
                raise ValueError(f"Unequal development sets in {candidate}")
            measures = {}
            for field in FIELDS:
                delta = np.array([float(other[id][field])-float(baseline[id][field]) for id in ids])
                lo, hi = np.quantile(delta[indices].mean(axis=1), (0.025,0.975))
                measures[field] = dict(mean=float(delta.mean()),interval95=[float(lo),float(hi)],
                                       above_zero=int((delta>0).sum()),below_zero=int((delta<0).sum()))
            tests[candidate.name] = measures
        result[directory.name] = dict(count=len(ids),reference="R0",comparisons=tests)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    write_json(args.output,dict(scope="paired development images, conditional on each PSNR-selected checkpoint",
                                resamples=10000,seed=42,datasets=contrasts(args.root)))

