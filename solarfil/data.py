"""Dataset splits, flat-image cache, and the training dataset."""
from __future__ import annotations

import json
import random
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .config import SIZE
from .disk import detect_disk, flatten, read_image


def split_names(coco, seed: int = 42, fraction: float = 0.2,
                group: str = "date") -> tuple[set[str], set[str]]:
    """Split image file names into train/validation groups.

    The default groups by observation date (first 8 characters of the file
    name), so near-duplicate observations of the same day do not leak across
    the split.  ``group='month'`` is stricter; ``group='file'`` reproduces the
    older per-observation split.
    """
    names = sorted({x["file_name"] for x in coco.dataset["images"]})
    groups: dict[str, list[str]] = {}
    for name in names:
        if group == "date":
            key = name[:8]
        elif group == "month":
            key = name[:6]
        else:
            key = Path(name).stem
        groups.setdefault(key, []).append(name)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    n_val = max(1, round(len(keys) * fraction))
    val_keys = set(keys[:n_val])
    train = {n for k in keys if k not in val_keys for n in groups[k]}
    val = {n for k in val_keys for n in groups[k]}
    return train, val


def image_to_flat(image: np.ndarray, size: int = SIZE) -> tuple[np.ndarray, dict]:
    """Resize -> detect disk -> flatten -> uint8 PNG payload + geometry."""
    if image.shape != (size, size):
        image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    disk = detect_disk(image)
    png = (np.clip(flatten(image, disk), 0.0, 2.0) * 127.5).astype(np.uint8)
    geom = {"cx": float(disk.cx), "cy": float(disk.cy), "radius": float(disk.radius)}
    return png, geom


def flat_tensor(png_path: str | Path, geom: dict, size: int = SIZE) -> np.ndarray:
    """Build the 3-channel model input from a cached flat PNG and geometry."""
    png = cv2.imread(str(png_path), cv2.IMREAD_GRAYSCALE)
    if png is None:
        raise FileNotFoundError(png_path)
    flat = png.astype(np.float32) / 255.0
    yy, xx = np.ogrid[:size, :size]
    radius = np.sqrt((xx - geom["cx"]) ** 2 + (yy - geom["cy"]) ** 2) / max(geom["radius"], 1.0)
    return np.stack([flat, radius.astype(np.float32),
                     (radius <= 1.0).astype(np.float32)], axis=0)


def flat_input(image_path: str | Path, size: int = SIZE) -> np.ndarray:
    """Preprocess one image on the fly (same result as the flat cache)."""
    image = read_image(image_path)
    if image.shape != (size, size):
        image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    disk = detect_disk(image)
    png = (np.clip(flatten(image, disk), 0.0, 2.0) * 127.5).astype(np.uint8)
    flat = png.astype(np.float32) / 255.0
    yy, xx = np.ogrid[:size, :size]
    radius = np.sqrt((xx - disk.cx) ** 2 + (yy - disk.cy) ** 2) / max(disk.radius, 1.0)
    return np.stack([flat, radius.astype(np.float32),
                     (radius <= 1.0).astype(np.float32)], axis=0)


def _flat_one(job: tuple[str, str, int]) -> tuple[str, dict | None, str]:
    src, dst, size = job
    try:
        png, geom = image_to_flat(read_image(src), size)
        cv2.imwrite(dst, png)
        return Path(src).stem, geom, ""
    except Exception as exc:  # keep the batch going
        return Path(src).stem, None, f"{type(exc).__name__}: {exc}"


def _run_jobs(jobs: list[tuple[str, str, int]], workers: int):
    """Parallel preprocessing with a sequential fallback.

    ``ProcessPoolExecutor`` cannot start under spawn when the caller was fed
    through stdin (interactive use); falling back keeps notebooks and one-off
    scripts working.
    """
    if workers <= 1:
        yield from map(_flat_one, jobs)
        return
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            yield from pool.map(_flat_one, jobs, chunksize=2)
    except (BrokenProcessPool, OSError, RuntimeError):
        yield from map(_flat_one, jobs)


def prepare_flat_cache(image_paths: list[Path], cache_dir: str | Path,
                       workers: int = 4, size: int = SIZE) -> dict:
    """Build ``flat/<stem>.png`` and ``disk.json`` for the given images.

    Existing entries are reused, so the command is resumable.
    """
    cache = Path(cache_dir)
    flat_dir = cache / "flat"
    flat_dir.mkdir(parents=True, exist_ok=True)
    geo_path = cache / "disk.json"
    geometry = json.loads(geo_path.read_text()) if geo_path.exists() else {}

    jobs = []
    for path in image_paths:
        stem = Path(path).stem
        out = flat_dir / f"{stem}.png"
        if not out.exists() or stem not in geometry:
            jobs.append((str(path), str(out), size))
    if not jobs:
        return geometry

    results = _run_jobs(jobs, workers)
    failures = []
    for i, (stem, geom, err) in enumerate(results, 1):
        if geom is not None:
            geometry[stem] = geom
        if err:
            failures.append((stem, err))
        if i % 25 == 0 or i == len(jobs):
            geo_path.write_text(json.dumps(geometry, indent=2))
    geo_path.write_text(json.dumps(geometry, indent=2))
    if failures:
        head = "; ".join(f"{stem}: {err}" for stem, err in failures[:5])
        raise RuntimeError(f"{len(failures)} images failed to preprocess: {head}")
    return geometry


class Records(Dataset):
    """One COCO image record = one sample.

    The annotation file has several annotation versions for some frames; each
    record is treated as a separate image, matching the competition's
    test-time "one annotation per image" assumption.
    """

    def __init__(self, coco, names: set[str], geometry: dict,
                 cache_dir: str | Path, augment: bool = True,
                 limit: int = 0, size: int = SIZE):
        self.coco = coco
        self.geometry = geometry
        self.cache_dir = Path(cache_dir) / "flat"
        self.augment = augment
        self.size = size
        self.records = [x for x in coco.dataset["images"] if x["file_name"] in names]
        if limit:
            self.records = self.records[:limit]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        rec = self.records[index]
        stem = Path(rec["file_name"]).stem
        image = flat_tensor(self.cache_dir / f"{stem}.png",
                            self.geometry[stem], self.size)
        anns = self.coco.loadAnns(self.coco.getAnnIds(imgIds=[rec["id"]]))
        masks = [self.coco.annToMask(a) for a in anns]
        masks = (np.stack(masks) if masks else
                 np.zeros((0, self.size, self.size), np.uint8))

        if self.augment:
            k = random.randrange(4)
            image, masks = np.rot90(image, k, axes=(1, 2)), np.rot90(masks, k, axes=(1, 2))
            if random.random() < 0.5:
                image, masks = image[:, :, ::-1], masks[:, :, ::-1]
            if random.random() < 0.5:
                image, masks = image[:, ::-1, :], masks[:, ::-1, :]
            # Only the intensity channel is photometrically perturbed; the
            # radius and disk-mask channels must keep their geometric meaning.
            w, b = random.uniform(0.9, 1.1), random.uniform(-0.05, 0.05)
            image[0] = np.clip(image[0] * w + b, 0, 1)

        image = np.ascontiguousarray(image, dtype=np.float32)
        boxes, keep = [], []
        for j, mask in enumerate(masks):
            rows = np.flatnonzero(mask.any(axis=1))
            cols = np.flatnonzero(mask.any(axis=0))
            if len(rows) and rows[-1] > rows[0] and cols[-1] > cols[0]:
                boxes.append([cols[0], rows[0], cols[-1] + 1, rows[-1] + 1])
                keep.append(j)
        masks = masks[keep] if keep else np.zeros((0, self.size, self.size), np.uint8)
        target = {
            "boxes": torch.as_tensor(np.asarray(boxes, np.float32).reshape(-1, 4)),
            "labels": torch.ones(len(boxes), dtype=torch.int64),
            "masks": torch.from_numpy(np.ascontiguousarray(masks)),
        }
        return torch.from_numpy(image), target
