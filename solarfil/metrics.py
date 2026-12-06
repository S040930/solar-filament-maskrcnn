"""Local PQ proxy, record-mode evaluation, and matching helpers.

The competition's metric is not public.  ``core`` is the standard panoptic
quality decomposition restricted to the matched set (IoU > 0.5); ``official``
subtracts a fragmentation / over-merge penalty.  Both are computed per
annotation record, matching the test-time "one annotation per image" setup.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from pycocotools import mask as maskutil

from .config import SIZE
from .data import flat_tensor
from .postprocess import disjointize, merge_fragments, postprocess_single, rle_bytes


_GT_CACHE: dict[int, dict] = {}


def _gt_rle(coco, ann: dict) -> dict:
    rle = _GT_CACHE.get(ann["id"])
    if rle is None:
        rle = coco.annToRLE(ann)
        _GT_CACHE[ann["id"]] = rle
    return rle


def counts_official(gt: list[dict], pred: list[dict], alpha: float = 1.0,
                    cover: float = 0.1) -> dict:
    """Record-mode core PQ plus fragmentation / merge penalties."""
    out = {"s": 0.0, "tp": 0, "fp": len(pred), "fn": len(gt), "frag": 0, "merge": 0}
    if not gt or not pred:
        return out
    iou = maskutil.iou(pred, gt, [0] * len(gt))
    pairs = np.argwhere(iou > 0.5)
    pairs = pairs[np.argsort(-iou[pairs[:, 0], pairs[:, 1]])]
    used_p, used_g, s = set(), set(), 0.0
    for i, j in pairs:
        i, j = int(i), int(j)
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        s += float(iou[i, j])
    tp = len(used_p)
    frag = merge = 0
    if used_p:
        gt_area = np.asarray([max(1.0, maskutil.area(r)) for r in gt], np.float32)
        pred_area = np.asarray([max(1.0, maskutil.area(r)) for r in pred], np.float32)
        inter = iou * (pred_area[:, None] + gt_area[None, :]) / (1.0 + iou)
        covered = inter >= cover * gt_area[None, :]
        for j in used_g:
            frag += max(0, int(covered[:, j].sum()) - 1)
        for i in used_p:
            merge += max(0, int(covered[i, :].sum()) - 1)
    out.update(s=float(s), tp=tp, fp=len(pred) - tp, fn=len(gt) - tp,
               frag=frag, merge=merge)
    return out


def summarize(totals: dict, alpha: float = 1.0) -> dict:
    tp, fp, fn = int(totals["tp"]), int(totals["fp"]), int(totals["fn"])
    denom = tp + fp + fn
    core = totals["s"] / (tp + 0.5 * fp + 0.5 * fn) if denom else 0.0
    official = max(0.0, core - alpha * (totals["frag"] + totals["merge"]) / max(1, denom))
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "frag": int(totals["frag"]), "merge": int(totals["merge"]),
        "core": round(float(core), 4), "official": round(float(official), 4),
    }


def evaluate_model(model, coco, names: set[str], geometry: dict,
                   cache_dir: str | Path, device: torch.device,
                   amp_dtype=torch.bfloat16, score: float = 0.78,
                   contain: float = 0.8, gap: int = 2, threshold: float = 0.5,
                   size: int = SIZE) -> dict:
    """Run one checkpoint over the validation split and score record-mode PQ."""
    cache = Path(cache_dir) / "flat"
    by_name: dict[str, list[int]] = defaultdict(list)
    for rec in coco.dataset["images"]:
        if rec["file_name"] in names:
            by_name[rec["file_name"]].append(rec["id"])
    totals = {"s": 0.0, "tp": 0, "fp": 0, "fn": 0, "frag": 0, "merge": 0}
    model.eval()
    for name in sorted(by_name):
        stem = Path(name).stem
        image = torch.from_numpy(flat_tensor(cache / f"{stem}.png",
                                             geometry[stem], size)).to(device)
        with torch.inference_mode(), torch.autocast(
                device_type=device.type, dtype=amp_dtype,
                enabled=device.type == "cuda"):
            pred = model([image])[0]
        rles = postprocess_single(pred, score, threshold, contain, size)
        if gap:
            rles = merge_fragments(rles, gap, size=size)
        rles = disjointize(rles, size)
        for img_id in by_name[name]:
            anns = coco.loadAnns(coco.getAnnIds(imgIds=[img_id]))
            gt = [_gt_rle(coco, a) for a in anns]
            for key, value in counts_official(gt, rles).items():
                totals[key] += value
        del pred, image
    return summarize(totals)


def iou_rles(a: list[dict], b: list[dict]) -> np.ndarray:
    if not a or not b:
        return np.zeros((len(a), len(b)), np.float32)
    return maskutil.iou([rle_bytes(r) for r in a], [rle_bytes(r) for r in b], [0] * len(b))


def greedy_match(iou: np.ndarray, threshold: float = 0.5) -> tuple[list[tuple[int, int]], float]:
    pairs = np.argwhere(iou > threshold)
    if not len(pairs):
        return [], 0.0
    pairs = pairs[np.argsort(-iou[pairs[:, 0], pairs[:, 1]])]
    used_p, used_g, matched, score = set(), set(), [], 0.0
    for i, j in pairs:
        i, j = int(i), int(j)
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        matched.append((i, j))
        score += float(iou[i, j])
    return matched, score


def box_iou(a, b) -> np.ndarray:
    a = np.asarray(a, np.float32).reshape(-1, 4)
    b = np.asarray(b, np.float32).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)), np.float32)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0, ix2 - ix1) * np.maximum(0, iy2 - iy1)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + bb[None, :] - inter, 1e-6)
