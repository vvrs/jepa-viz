"""Imagenette (10 easy ImageNet classes, 160px release) shrunk to small squares and cached as uint8 tensors."""

import tarfile
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz"
ROOT = Path(__file__).parent / "data" / "imagenette"
CLASSES = {
    "n01440764": "tench",
    "n02102040": "English springer",
    "n02979186": "cassette player",
    "n03000684": "chain saw",
    "n03028079": "church",
    "n03394916": "French horn",
    "n03417042": "garbage truck",
    "n03425413": "gas pump",
    "n03445777": "golf ball",
    "n03888257": "parachute",
}
STORE = 72  # stored side; training takes random 64px crops from it


def _download() -> Path:
    src = ROOT / "imagenette2-160"
    if not src.exists():
        ROOT.mkdir(parents=True, exist_ok=True)
        archive = ROOT / "imagenette2-160.tgz"
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, archive)
        with tarfile.open(archive) as tar:
            tar.extractall(ROOT, filter="data")
        archive.unlink()
    return src


def _load(path: str) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    w, h = img.size
    s = STORE / min(w, h)
    img = img.resize((max(STORE, round(w * s)), max(STORE, round(h * s))), Image.LANCZOS)
    w, h = img.size
    left, top = (w - STORE) // 2, (h - STORE) // 2
    return np.asarray(img.crop((left, top, left + STORE, top + STORE)))


def load(split: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (images uint8 [N, 3, STORE, STORE], labels int64 [N]) for 'train' or 'val'."""
    cache = ROOT / f"{split}-{STORE}.pt"
    if cache.exists():
        blob = torch.load(cache)
        return blob["images"], blob["labels"]
    src = _download() / split
    paths, labels = [], []
    for i, wnid in enumerate(CLASSES):
        for p in sorted((src / wnid).glob("*.JPEG")):
            paths.append(str(p))
            labels.append(i)
    with ProcessPoolExecutor() as pool:
        arrays = list(pool.map(_load, paths, chunksize=64))
    images = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).contiguous()
    labels_t = torch.tensor(labels)
    torch.save({"images": images, "labels": labels_t}, cache)
    return images, labels_t


def center(images: torch.Tensor, size: int) -> torch.Tensor:
    o = (images.shape[-1] - size) // 2
    return images[..., o : o + size, o : o + size]


def normalize(images_u8: torch.Tensor) -> torch.Tensor:
    from model import IMAGE_MEAN, IMAGE_STD

    x = images_u8.float() / 255.0
    mean = torch.tensor(IMAGE_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGE_STD).view(1, 3, 1, 1)
    return (x - mean) / std
