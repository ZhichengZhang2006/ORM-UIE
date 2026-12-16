"""Dataset loaders aligned with /home/user/UnderWaterDataset and MambaCue test conventions."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image, ImageOps
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF


IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

DATASET_TEST_CONFIG: Dict[str, Dict[str, object]] = {
    "UIEB": {"size": 256, "resize": True},
    "LSUI": {"size": 256, "resize": True},
    "UFO": {"size": 256, "resize": True},
    "EUVP-s": {"size": 256, "resize": True},
    "EUVP-d": {"size": 256, "resize": True},
}


def _is_image(name: str) -> bool:
    return not name.startswith(".") and name.lower().endswith(IMAGE_EXTS)


def _list_images(folder: Path, recursive: bool = False) -> List[Path]:
    if not folder.exists():
        return []
    if not recursive:
        return sorted(p for p in folder.iterdir() if p.is_file() and _is_image(p.name))
    found: List[Path] = []
    for root_dir, dirnames, filenames in os.walk(folder):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for fn in sorted(filenames):
            if _is_image(fn):
                found.append(Path(root_dir) / fn)
    return sorted(found)


def resolve_nr_image_paths(root: str | Path, dataset: str) -> List[Path]:
    """Auto-discover non-reference test images for CH60, U45, SQUID, etc."""
    ds_root = Path(root) / dataset
    candidates = [
        ds_root / "test",
        ds_root / "sample" / "image",
        ds_root / "images" / "test",
        ds_root / "images",
        ds_root / "image",
        ds_root,
    ]
    for cand in candidates:
        imgs = _list_images(cand, recursive=False)
        if imgs:
            return imgs
    imgs = _list_images(ds_root, recursive=True)
    if imgs:
        return imgs
    raise RuntimeError(f"No images found for NR dataset '{dataset}' under {ds_root}")


def resolve_duo_paths(root: str | Path) -> Tuple[Path, Path]:
    """Return (test_image_dir, instances_test_json) for DUO detection benchmark."""
    duo_root = Path(root) / "DUO"
    img_dir = duo_root / "images" / "test"
    ann_path = duo_root / "annotations" / "instances_test.json"
    return img_dir, ann_path


class PairedUnderwaterDataset(Dataset):
    """Paired dataset reading <root>/<dataset>/<split>/{input,GT}."""

    def __init__(
        self,
        root: str | Path,
        dataset: str,
        split: str,
        train: bool = False,
        preload: bool = True,
        resize_override: bool | None = None,
    ):
        super().__init__()
        self.dataset = dataset
        self.split = split
        self.train = train
        cfg = DATASET_TEST_CONFIG[dataset]
        self.size = int(cfg["size"])
        self.resize = bool(cfg["resize"]) if resize_override is None else bool(resize_override)
        self._jitter_enabled = torch.ones(1, dtype=torch.uint8).share_memory_()

        split_dir = Path(root) / dataset / split
        in_paths = _list_images(split_dir / "input")
        gt_paths = _list_images(split_dir / "GT")
        if len(in_paths) != len(gt_paths) or len(in_paths) == 0:
            raise RuntimeError(f"Invalid split in {split_dir}: input={len(in_paths)}, GT={len(gt_paths)}")
        for ip, gp in zip(in_paths, gt_paths):
            if ip.stem != gp.stem:
                raise RuntimeError(f"Mismatched pair in {split_dir}: {ip.name} vs {gp.name}")

        self.pairs: List[Tuple[Path, Path]] = list(zip(in_paths, gt_paths))
        self.cached: List[Tuple[Image.Image, Image.Image, str]] | None = None
        if preload:
            self.cached = []
            for ip, gp in self.pairs:
                inp = Image.open(ip).convert("RGB")
                tar = Image.open(gp).convert("RGB")
                if self.resize:
                    # Single-pass direct resize (avoids double bilinear smoothing on UFO 640x480 GT)
                    if inp.size != (self.size, self.size):
                        inp = inp.resize((self.size, self.size), Image.BILINEAR)
                    if tar.size != (self.size, self.size):
                        tar = tar.resize((self.size, self.size), Image.BILINEAR)
                elif tar.size != inp.size:
                    tar = tar.resize(inp.size, Image.BILINEAR)
                self.cached.append((inp, tar, ip.name))

    def __len__(self) -> int:
        return len(self.pairs)

    def _load_pair(self, idx: int) -> Tuple[Image.Image, Image.Image, str]:
        if self.cached is not None:
            return self.cached[idx]
        ip, gp = self.pairs[idx]
        inp = Image.open(ip).convert("RGB")
        tar = Image.open(gp).convert("RGB")
        if self.resize:
            if inp.size != (self.size, self.size):
                inp = inp.resize((self.size, self.size), Image.BILINEAR)
            if tar.size != (self.size, self.size):
                tar = tar.resize((self.size, self.size), Image.BILINEAR)
        elif tar.size != inp.size:
            tar = tar.resize(inp.size, Image.BILINEAR)
        return inp, tar, ip.name

    def set_clean_mode(self, enabled: bool) -> None:
        """Disable scale jitter in the final clean fine-tuning tail (worker-safe)."""
        self._jitter_enabled[0] = 0 if enabled else 1

    def __getitem__(self, idx: int):
        inp, tar, name = self._load_pair(idx)

        if self.train:
            # Mild scale jitter on resized datasets (50% full 256x256, 50% crop [0.80, 1.0])
            if self.resize and int(self._jitter_enabled[0].item()) == 1 and random.random() < 0.5:
                w, h = inp.size
                scale = random.uniform(0.80, 1.0)
                cw, ch = max(64, int(round(w * scale))), max(64, int(round(h * scale)))
                x0 = random.randint(0, w - cw)
                y0 = random.randint(0, h - ch)
                inp = inp.crop((x0, y0, x0 + cw, y0 + ch)).resize((self.size, self.size), Image.BILINEAR)
                tar = tar.crop((x0, y0, x0 + cw, y0 + ch)).resize((self.size, self.size), Image.BILINEAR)

            if random.random() < 0.5:
                inp = ImageOps.mirror(inp)
                tar = ImageOps.mirror(tar)
            if random.random() < 0.5:
                inp = ImageOps.flip(inp)
                tar = ImageOps.flip(tar)
            if inp.size[0] == inp.size[1]:
                k = random.randint(0, 3)
                if k > 0:
                    angle = 90 * k
                    inp = inp.rotate(angle)
                    tar = tar.rotate(angle)
            elif random.random() < 0.5:
                inp = inp.rotate(180)
                tar = tar.rotate(180)

        return TF.to_tensor(inp), TF.to_tensor(tar), name


class NonRefUnderwaterDataset(Dataset):
    """Non-reference dataset supporting CH60, U45, and SQUID under unified 256x256 protocol."""

    def __init__(
        self,
        root: str | Path,
        dataset: str,
        size: int = 256,
        resize: bool = True,
        resize_mode: str = "square",
    ):
        super().__init__()
        self.dataset = dataset
        self.paths = resolve_nr_image_paths(root, dataset)
        self.size = int(size)
        self.resize = bool(resize)
        self.resize_mode = resize_mode

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        path = self.paths[idx]
        img = Image.open(path).convert("RGB")
        if self.resize:
            if self.resize_mode == "square":
                img = img.resize((self.size, self.size), Image.BILINEAR)
            else:
                w, h = img.size
                if w < h:
                    new_w = self.size
                    new_h = int(h * self.size / w)
                else:
                    new_h = self.size
                    new_w = int(w * self.size / h)
                img = img.resize((new_w, new_h), Image.BILINEAR)
        return TF.to_tensor(img), path.name


def build_loaders(
    data_root: str | Path,
    dataset: str,
    batch_size: int = 16,
    num_workers: int = 4,
    preload: bool = True,
):
    train_ds = PairedUnderwaterDataset(data_root, dataset, "train", train=True, preload=preload)
    val_ds = PairedUnderwaterDataset(data_root, dataset, "val", train=False, preload=preload)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=max(1, num_workers // 2),
        pin_memory=True,
        persistent_workers=True,
    )
    return train_loader, val_loader
