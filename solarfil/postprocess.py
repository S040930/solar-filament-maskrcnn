"""RLE helpers and the post-processing used by validation and submission."""
from __future__ import annotations

import cv2
import numpy as np
import torch
from pycocotools import mask as maskutil

from .config import SIZE


def encode(mask: np.ndarray) -> dict:
    """COCO RLE with bytes counts (the format pycocotools expects)."""
    return maskutil.encode(np.asfortranarray(mask.astype(np.uint8)))


def rle_bytes(rle: dict) -> dict:
    """Normalise an RLE read back from JSON to bytes counts."""
    counts = rle["counts"]
    return {"size": list(rle["size"]),
            "counts": counts.encode("ascii") if isinstance(counts, str) else counts}


def rle_json(rle: dict) -> dict:
    """RLE with ASCII counts, safe to serialise to JSON."""
    counts = rle["counts"]
    return {"size": list(rle["size"]),
            "counts": counts.decode("ascii") if isinstance(counts, bytes) else counts}


def decode(rle: dict) -> np.ndarray:
    return np.ascontiguousarray(maskutil.decode(rle_bytes(rle)))


def disjointize(rles: list[dict], size: int = SIZE) -> list[dict]:
    """Reassign pixels by descending area so instances stay disjoint.

    Kaggle rejects any submission in which two masks of the same image overlap.
    """
    if len(rles) < 2:
        return rles
    masks = [decode(r) for r in rles]
    owner = np.full((size, size), -1, np.int16)
    for i in sorted(range(len(masks)), key=lambda k: -int(masks[k].sum())):
        owner[masks[i].astype(bool) & (owner < 0)] = i
    out = []
    for i in range(len(masks)):
        mask = (owner == i).astype(np.uint8)
        if mask.any():
            out.append(encode(mask))
    return out


def merge_fragments(rles: list[dict], gap: int = 2, ratio: float = 0.5,
                    size: int = SIZE) -> list[dict]:
    """Merge a small fragment into a much larger neighbour within ``gap`` px.

    Only pairs where the smaller mask is < ``ratio`` of the larger are merged,
    so two real adjacent filaments are not glued together.
    """
    if gap <= 0 or len(rles) < 2:
        return rles
    masks = [decode(r) for r in rles]
    areas = np.asarray([int(m.sum()) for m in masks])
    boxes = []
    for mask in masks:
        ys, xs = np.nonzero(mask)
        boxes.append((int(xs.min()), int(ys.min()),
                      int(xs.max()) + 1, int(ys.max()) + 1))
    parent = list(range(len(masks)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    kernel = np.ones((2 * gap + 1, 2 * gap + 1), np.uint8)
    for i in range(len(masks)):
        for j in range(i + 1, len(masks)):
            small, big = (i, j) if areas[i] <= areas[j] else (j, i)
            if areas[small] > ratio * areas[big]:
                continue
            a, b = boxes[small], boxes[big]
            if (a[2] + gap <= b[0] or b[2] + gap <= a[0]
                    or a[3] + gap <= b[1] or b[3] + gap <= a[1]):
                continue
            if not np.logical_and(cv2.dilate(masks[small], kernel).astype(bool),
                                  masks[big]).any():
                continue
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[rj] = ri
    groups: dict[int, list[int]] = {}
    for i in range(len(masks)):
        groups.setdefault(find(i), []).append(i)
    if len(groups) == len(masks):
        return rles
    out = []
    for idxs in groups.values():
        if len(idxs) == 1:
            out.append(rles[idxs[0]])
        else:
            merged = np.zeros((size, size), np.uint8)
            for i in idxs:
                merged |= masks[i]
            if gap > 1:
                merged = cv2.morphologyEx(merged, cv2.MORPH_CLOSE,
                                          np.ones((gap, gap), np.uint8))
            out.append(encode(merged))
    return out


def contain_filter(items: list[dict], contain: float) -> list[dict]:
    """Drop an instance whose mask is >= ``contain`` covered by a kept one.

    Items must be sorted by descending score and carry ``box``, ``rle`` and
    (optionally) ``mask``; the mask is decoded lazily and stored in place.
    """
    if not contain:
        return items
    for it in items:
        if it.get("mask") is None:
            it["mask"] = decode(it["rle"])
    kept = []
    for it in items:
        x0, y0, x1, y1 = [int(v) for v in it["box"]]
        area = max(1, int(it["mask"].sum()))
        drop = False
        for k in kept:
            kx0, ky0, kx1, ky1 = [int(v) for v in k["box"]]
            if kx0 < x1 and x0 < kx1 and ky0 < y1 and y0 < ky1:
                inter = np.logical_and(
                    it["mask"][y0:y1, x0:x1], k["mask"][y0:y1, x0:x1]).sum()
                if inter / area >= contain:
                    drop = True
                    break
        if not drop:
            kept.append(it)
    return kept


def postprocess_single(pred: dict, score: float, threshold: float = 0.5,
                       contain: float = 0.8, size: int = SIZE) -> list[dict]:
    """Single-model validation post-processing.

    Score filter -> containment filter -> per-pixel highest-probability
    arbitration.  This mirrors the submission-side ``contain_filter`` and
    ``disjointize`` so validation and test obey the same rules.
    """
    scores = pred["scores"].detach().cpu().tolist()
    keep = [i for i in torch.argsort(pred["scores"], descending=True).tolist()
            if scores[i] >= score]
    if not keep:
        return []
    owner = np.full((size, size), -1, np.int16)
    best = np.zeros((size, size), np.float32)
    kept: list[tuple[tuple[int, int, int, int], np.ndarray]] = []
    slots = 0
    index = torch.as_tensor(keep, device=pred["masks"].device)
    for s in range(0, len(keep), 8):
        prob = torch.nn.functional.interpolate(
            pred["masks"][index[s:s + 8]].float(), (size, size),
            mode="bilinear", align_corners=False)[:, 0].cpu().numpy()
        binary = (prob >= threshold).astype(np.uint8)
        for j in range(binary.shape[0]):
            mask = binary[j]
            if not mask.any():
                continue
            x0, y0, bw, bh = cv2.boundingRect(mask)
            x1, y1 = x0 + bw, y0 + bh
            if contain:
                area = int(mask.sum())
                if any(np.logical_and(mask[k[0]:k[1], k[2]:k[3]],
                                      t[k[0]:k[1], k[2]:k[3]]).sum() / area >= contain
                       for k, t in kept
                       if k[0] < y1 and y0 < k[1] and k[2] < x1 and x0 < k[3]):
                    continue
                kept.append(((y0, y1, x0, x1), mask))
            ms = mask[y0:y1, x0:x1]
            ps = prob[j, y0:y1, x0:x1]
            bs = best[y0:y1, x0:x1]
            gain = np.logical_and(ms, ps > bs)
            if not gain.any():
                continue
            owner[y0:y1, x0:x1][gain] = slots
            best[y0:y1, x0:x1][gain] = ps[gain]
            slots += 1
    out = []
    for i in range(slots):
        mask = (owner == i).astype(np.uint8)
        if mask.any():
            out.append(encode(mask))
    return out
