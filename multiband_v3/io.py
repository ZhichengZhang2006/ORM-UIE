"""Portable manifest verification and run metadata."""
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch


def sha(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
        return digest.hexdigest()


def write_json(path, item):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(item, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def checked_rgb(path, expected):
    with Image.open(path) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
    actual = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"V2 decoded image changed at {path}")
    return rgb


def cache_pairs(manifest_root, data_root, cache_root, dataset, split):
    manifest = manifest_root / dataset / f"{split}.csv"
    entries = read_csv(manifest)
    location = cache_root / dataset / split / sha(manifest)
    location.mkdir(parents=True, exist_ok=True)
    marker = location / "verified.json"
    if not marker.exists():
        for field in ("input", "target"):
            expected_shape = (len(entries), 256, 256, 3)
            destination = location / f"{field}.npy"
            temp = destination.with_suffix(".tmp.npy")
            array = np.lib.format.open_memmap(temp, mode="w+", dtype=np.uint8,
                                             shape=expected_shape)
            for number, entry in enumerate(entries):
                raw = checked_rgb(data_root / entry[field], entry[f"{field}_hash"])
                array[number] = np.asarray(raw.resize((256, 256), Image.Resampling.BILINEAR))
            array.flush()
            del array
            temp.replace(destination)
        write_json(marker, {"count": len(entries), "manifest_sha256": sha(manifest),
                            "data_root": str(data_root.resolve()), "resize": "Pillow bilinear 256"})
    elif read_json(marker)["data_root"] != str(data_root.resolve()):
        raise ValueError("Verified cache is registered to a different data root")
    return Pairs(entries, location)


class Pairs:
    def __init__(self, entries, location):
        self.ids = [item["id"] for item in entries]
        self.inputs = np.load(location / "input.npy", mmap_mode="r")
        self.targets = np.load(location / "target.npy", mmap_mode="r")

    def __len__(self):
        return len(self.ids)

    def batch(self, indices, device, flip=None):
        output = []
        for array in (self.inputs, self.targets):
            values = array[indices].copy()
            if flip is not None:
                values[flip] = values[flip, :, ::-1, :]
            output.append(torch.from_numpy(values).to(device).permute(0, 3, 1, 2).float().div_(255))
        return output


def save_checkpoint(path, checkpoint):
    temporary = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    os.replace(temporary, path)

