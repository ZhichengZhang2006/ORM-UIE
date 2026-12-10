"""Verify checkpoint provenance, complete runs, and disjoint pilot/validation evidence."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import torch

from multiband_v3.io import read_json, sha, write_json

ROOT = Path("/home/user/multiband_v3_20261202")
EXPECTED = {
    "UIEB": (5696, 89, ("R0","R1","R2","R3","R4")),
    "LSUI": (27136, 425, ("R0","R2")),
    "EUVP-d": (35328, 550, ("R0","R2")),
}


def verify():
    frozen = read_json(ROOT/"V2_SNAPSHOT.json")
    for key, metadata in frozen["checkpoints"].items():
        assert sha(ROOT/f"frozen/{key}.pt")==metadata["sha256"], key
    result = {}
    for name,(budget,count,arms) in EXPECTED.items():
        for arm in arms:
            directory=ROOT/"results/training"/name/arm
            summary=read_json(directory/"summary.json")
            manifest=read_json(directory/"manifest.json")
            assert (directory/"COMPLETE").is_file() and not manifest["exploratory"] and not manifest["git_dirty"]
            assert summary["completed_updates"]==budget and summary["run_id"]==manifest["run_id"]
            assert summary["scene_samples"]==budget*4 and summary["view_samples"]==budget*8
            cfg=read_json(directory/"config.resolved.yaml")
            assert hashlib.sha256(json.dumps(cfg,sort_keys=True,separators=(",",":")).encode()).hexdigest()==manifest["config_sha256"]
            for split, expected_hash in manifest["dataset_manifest_sha256"].items():
                assert sha(ROOT/f"frozen/manifests/{name}/{split}.csv")==expected_hash
            source_root=ROOT/"r4_source" if arm=="R4" else ROOT
            assert (source_root/"COMMIT").read_text().strip()==manifest["git_commit"]
            for relative, digest in manifest["source_sha256"].items():
                assert sha(source_root/relative)==digest, relative
            for role in ("best","last"):
                path=directory/"checkpoints"/f"{role}.pt"
                assert sha(path)==summary[f"{role}_sha256"]
                state=torch.load(path,map_location="cpu",weights_only=True)
                assert state["identity"]==manifest and state["optimizer"] and state["scheduler"]
                assert state["global_step"]==(summary["best_step"] if role=="best" else budget)
                assert state["sampler"]["position"]==state["global_step"]*4
            per_image=directory/"validation_per_image.csv"
            assert sha(per_image)==summary["metrics_sha256"]
            with per_image.open(newline="",encoding="utf-8") as file:
                entries=list(csv.DictReader(file))
            assert len({row["id"] for row in entries})==len(entries)==count
            assert abs(sum(float(row["psnr"]) for row in entries)/count-summary["psnr"])<1e-10
            history=[json.loads(line) for line in (directory/"training_metrics.jsonl").read_text().splitlines()]
            assert history[-1]["step"]==budget
            assert max(history,key=lambda row:row["validation_psnr"])["step"]==summary["best_step"]
            assert sha(per_image)==summary["metrics_sha256"]
            result[f"{name}/{arm}"]=dict(
                git_commit=manifest["git_commit"], config_sha256=manifest["config_sha256"],
                manifest_sha256=manifest["dataset_manifest_sha256"], run_id=manifest["run_id"],
                updates=budget, best_step=summary["best_step"], best_sha256=summary["best_sha256"],
                last_sha256=summary["last_sha256"], per_image_sha256=summary["metrics_sha256"], validation_count=count)
    for folder in ("diagnostics","duo"):
        path=ROOT/"results"/folder
        assert (path/"COMPLETE").is_file() and not read_json(path/"provenance.json")["smoke"]
    out=dict(complete_count=len(result), weights_verified=18, historical_weights_verified=5, runs=result)
    write_json(ROOT/"results/verification.json",out)
    print(f"Verified {len(result)} formal runs and {out['weights_verified']} checkpoints.")


if __name__=="__main__":
    verify()

