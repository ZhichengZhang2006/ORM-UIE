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
    "UFO": {"size": 256, "resize": False},
    "EUVP-s": {"size": 256, "resize": False},
    "EUVP-d": {"size": 256, "resize": False},
}


def _is_image(name: str) -> bool:
    return name.lower().endswith(IMAGE_EXTS)


def _list_images(folder: Path) -> List[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and _is_image(p.name))


class PairedUnderwaterDataset(Dataset):
    """Paired dataset reading <root>/<dataset>/<split>/{input,GT}."""

    def __init__(
        self,
        root: str | Path,
        dataset: str,
        split: str,
        train: bool = False,
        preload: bool = True,
    ):
        super().__init__()
        self.dataset = dataset
        self.split = split
        self.train = train
        cfg = DATASET_TEST_CONFIG[dataset]
        self.size = int(cfg["size"])
        self.resize = bool(cfg["resize"])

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
                if tar.size != inp.size:
                    tar = tar.resize(inp.size, Image.BILINEAR)
                if self.resize:
                    inp = inp.resize((self.size, self.size), Image.BILINEAR)
                    tar = tar.resize((self.size, self.size), Image.BILINEAR)
                self.cached.append((inp, tar, ip.name))

    def __len__(self) -> int:
        return len(self.pairs)

    def _load_pair(self, idx: int) -> Tuple[Image.Image, Image.Image, str]:
        if self.cached is not None:
            return self.cached[idx]
        ip, gp = self.pairs[idx]
        inp = Image.open(ip).convert("RGB")
        tar = Image.open(gp).convert("RGB")
        if tar.size != inp.size:
            tar = tar.resize(inp.size, Image.BILINEAR)
        if self.resize:
            inp = inp.resize((self.size, self.size), Image.BILINEAR)
            tar = tar.resize((self.size, self.size), Image.BILINEAR)
        return inp, tar, ip.name

    def __getitem__(self, idx: int):
        inp, tar, name = self._load_pair(idx)

        if self.train:
            # Mild scale jitter on resized datasets (50% full 256x256, 50% crop [0.85, 1.0])
            if self.resize and random.random() < 0.5:
                w, h = inp.size
                scale = random.uniform(0.85, 1.0)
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
            # Only apply 90/270 rotation when square (avoid swapping WxH on 320x240 UFO/EUVP-s)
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
    """Non-reference dataset reading <root>/<dataset>/test (CH60, U45)."""

    def __init__(self, root: str | Path, dataset: str, short_side: int = 256, resize: bool = True):
        super().__init__()
        test_dir = Path(root) / dataset / "test"
        self.paths = _list_images(test_dir)
        if not self.paths:
            raise RuntimeError(f"No images found in {test_dir}")
        self.short_side = short_side
        self.resize = resize

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        path = self.paths[idx]
        img = Image.open(path).convert("RGB")
        if self.resize:
            w, h = img.size
            if w < h:
                new_w = self.short_side
                new_h = int(h * self.short_side / w)
            else:
                new_h = self.short_side
                new_w = int(w * self.short_side / h)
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
