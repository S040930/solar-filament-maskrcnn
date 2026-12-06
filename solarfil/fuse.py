"""Mask-level fusion of multi-model, multi-TTA detections."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from pycocotools import mask as maskutil

from .config import (BOX_IOU, CLUSTER_IOU, CONTAIN, FALLBACK, GAP, MIN_TAGS,
                     SCORE, SIZE, TTA_ORDER)
from .postprocess import (contain_filter, decode, disjointize, encode,
                          merge_fragments, rle_bytes)


def box_iou_one(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    bb = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (aa + bb - inter)


def cluster(dets: list[dict], iou_thr: float = CLUSTER_IOU,
            box_thr: float = BOX_IOU) -> list[dict]:
    """Greedy leader clustering on mask IoU with a box-IoU gate.

    Detections are visited by descending score; each is compared only with the
    cluster seed, which makes the result order-sensitive (hence the fixed TTA
    order).
    """
    clusters = []
    for i in sorted(range(len(dets)), key=lambda k: -dets[k]["score"]):
        det = dets[i]
        best, best_iou = None, 0.0
        for c in clusters:
            if box_iou_one(c["box"], det["box"]) < box_thr:
                continue
            inter = np.logical_and(c["small"], det["small"]).sum()
            if not inter:
                continue
            iou = inter / np.logical_or(c["small"], det["small"]).sum()
            if iou > best_iou:
                best_iou, best = iou, c
        if best is not None and best_iou >= iou_thr:
            best["members"].append(det)
        else:
            clusters.append({"members": [det], "box": det["box"], "small": det["small"]})
    return clusters


def fuse_cluster(c: dict) -> dict | None:
    """Weighted majority vote; two members degenerate to their intersection."""
    members = c["members"]
    wsum = float(len(members))
    score = sum(m["score"] for m in members) / wsum
    if len(members) == 1:
        m0 = members[0]
        return {"score": score, "rle": m0["rle"], "box": list(m0["box"]),
                "area": m0["area"], "n_tags": 1}

    x0 = max(0, int(min(m["box"][0] for m in members)))
    y0 = max(0, int(min(m["box"][1] for m in members)))
    x1 = min(SIZE, int(max(m["box"][2] for m in members)) + 1)
    y1 = min(SIZE, int(max(m["box"][3] for m in members)) + 1)
    acc = np.zeros((y1 - y0, x1 - x0), np.float32)
    for m in members:
        acc += decode(m["rle"])[y0:y1, x0:x1]
    binary = (acc >= 0.5 * wsum).astype(np.uint8)
    if not binary.any():
        return None
    full = np.zeros((SIZE, SIZE), np.uint8)
    full[y0:y1, x0:x1] = binary
    ys, xs = np.nonzero(binary)
    return {"score": score, "rle": encode(full), "area": int(binary.sum()),
            "box": [x0 + int(xs.min()), y0 + int(ys.min()),
                    x0 + int(xs.max()) + 1, y0 + int(ys.max()) + 1],
            "n_tags": len({m["tag"] for m in members})}


def build_items(caches: dict, name: str, tags: tuple[str, ...] = ("v4", "v5"),
                tta_order: tuple[str, ...] = TTA_ORDER,
                min_tags: int = MIN_TAGS) -> list[dict]:
    """Collect all detections for one image and fuse them into instances."""
    dets = []
    for tag in tags:
        for tta in tta_order:
            for d in caches[tag].get(name, {}).get(tta, []):
                dets.append({
                    "tag": tag, "score": d["score"], "box": d["box"],
                    "rle": d["rle"],
                    "small": decode(d["small"]).astype(bool),
                    "area": d["area"],
                })
    items = []
    if dets:
        for c in cluster(dets):
            item = fuse_cluster(c)
            if item is None or item["n_tags"] < min_tags:
                continue
            items.append(item)
    return items


def finalize(items: list[dict], score: float = SCORE, fallback: float = FALLBACK,
             contain: float = CONTAIN, gap: int = GAP,
             size: int = SIZE) -> list[dict]:
    """Score filter -> empty-image fallback -> containment -> merge -> disjoint."""
    fused = [it for it in items if it["score"] >= score]
    if not fused and fallback > 0:
        fused = [it for it in items if it["score"] >= fallback]
    fused.sort(key=lambda x: -x["score"])
    rles = [it["rle"] for it in contain_filter(fused, contain)]
    if gap:
        rles = merge_fragments(rles, gap, size=size)
    return [rle_bytes(r) for r in disjointize(rles, size)]


def submission_rows(caches: dict, names: list[str],
                    tags: tuple[str, ...] = ("v4", "v5"),
                    min_tags: int = MIN_TAGS, score: float = SCORE,
                    fallback: float = FALLBACK, contain: float = CONTAIN,
                    gap: int = GAP) -> list[tuple[str, str]]:
    rows = []
    for name in names:
        items = build_items(caches, name, tags=tags, min_tags=min_tags)
        for i, rle in enumerate(finalize(items, score, fallback, contain, gap), 1):
            counts = rle["counts"]
            if isinstance(counts, bytes):
                counts = counts.decode("ascii")
            rows.append((f"{Path(name).stem}_{i}", counts))
    return rows


def write_submission(rows: list[tuple[str, str]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filament_id", "segmentation_rle"])
        writer.writerows(rows)


def check_submission(path: str | Path, size: int = SIZE) -> tuple[int, int, int]:
    """Return ``(rows, images, overlap_pixels)`` for a Kaggle-format CSV."""
    by_image: dict[str, list[str]] = {}
    with Path(path).open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_image.setdefault(row["filament_id"].rsplit("_", 1)[0], []).append(
                row["segmentation_rle"])
    overlap = 0
    for rles in by_image.values():
        acc = None
        for rle in rles:
            mask = maskutil.decode({"size": [size, size], "counts": rle.encode()})
            if acc is None:
                acc = mask
            else:
                overlap += int(np.logical_and(acc, mask).sum())
                acc = np.maximum(acc, mask)
    return sum(len(v) for v in by_image.values()), len(by_image), overlap
