#!/usr/bin/env python
"""Evaluate one checkpoint on the date-grouped validation split.

    python scripts/evaluate.py --data ... --checkpoint weights/v4_best.pt

Prints record-mode core / official PQ.  ``--dump out.json`` additionally writes
raw detections, final masks, GT records and disk geometry for
``scripts/attribute_errors.py``.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from pycocotools.coco import COCO
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from solarfil.data import flat_tensor, split_names  # noqa: E402
from solarfil.metrics import counts_official, summarize  # noqa: E402
from solarfil.model import load_model  # noqa: E402
from solarfil.postprocess import (disjointize, encode, merge_fragments,  # noqa: E402
                                  postprocess_single, rle_json)


def canonical_level(bbox, scale=224.0, base=4, max_level=3) -> int:
    area = max(1.0, float(bbox[2]) * float(bbox[3]))
    level = int(np.floor(np.log2(np.sqrt(area) / scale + 1e-6) + base))
    return max(0, min(max_level, level))


def raw_detections(pred: dict, score_low: float = 0.05,
                   threshold: float = 0.5) -> list[dict]:
    scores = pred["scores"].detach().cpu().numpy()
    boxes = pred["boxes"].detach().cpu().numpy()
    masks = pred["masks"]
    out = []
    for i in np.argsort(-scores):
        score = float(scores[i])
        if score < score_low:
            break
        mask = (masks[i, 0] >= threshold).detach().cpu().numpy().astype(np.uint8)
        if not mask.any():
            continue
        out.append({"score": score, "box": [float(v) for v in boxes[i]],
                    "rle": rle_json(encode(mask))})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cache-dir", default="data/disk_cache")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--mask-level", default=None)
    ap.add_argument("--score", type=float, default=0.78)
    ap.add_argument("--contain", type=float, default=0.8)
    ap.add_argument("--gap", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dump", default="",
                    help="write raw/final predictions and GT for error attribution")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    data = Path(args.data)
    annot = data / "train" / "MAGFiLO_1.0_Annotations_kaggle2026_train.json"
    train_images = data / "train" / "train_images"
    cache = Path(args.cache_dir)
    geometry = json.loads((cache / "disk.json").read_text())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_model(args.checkpoint, device, channels_last=True,
                           mask_level=args.mask_level)
    seed = int(ck.get("seed", 42))
    coco = COCO(str(annot))
    _, val_names = split_names(coco, seed)
    names = sorted(val_names)
    if args.limit:
        names = names[: args.limit]

    by_name = defaultdict(list)
    for rec in coco.dataset["images"]:
        if rec["file_name"] in val_names:
            by_name[rec["file_name"]].append(rec["id"])

    totals = {"s": 0.0, "tp": 0, "fp": 0, "fn": 0, "frag": 0, "merge": 0}
    images = {}
    for name in tqdm(names, desc="eval"):
        stem = Path(name).stem
        image = torch.from_numpy(flat_tensor(cache / "flat" / f"{stem}.png",
                                             geometry[stem])).to(device)
        with torch.inference_mode(), torch.autocast(
                device_type=device.type,
                dtype=(torch.bfloat16 if device.type == "cuda"
                       and torch.cuda.is_bf16_supported() else torch.float16),
                enabled=device.type == "cuda"):
            pred = model([image])[0]
        raw = raw_detections(pred)
        final = postprocess_single(pred, args.score, 0.5, args.contain)
        if args.gap:
            final = merge_fragments(final, args.gap)
        final = disjointize(final)

        records = []
        for img_id in by_name[name]:
            anns = coco.loadAnns(coco.getAnnIds(imgIds=[img_id]))
            gt = [coco.annToRLE(a) for a in anns]
            for key, value in counts_official(gt, final).items():
                totals[key] += value
            records.append({
                "img_id": img_id,
                "gt": [rle_json(r) for r in gt],
                "boxes": [[float(v) for v in a["bbox"]] for a in anns],
                "areas": [float(a["area"]) for a in anns],
                "levels": [canonical_level(a["bbox"]) for a in anns],
            })
        if args.dump:
            images[name] = {
                "disk": geometry[stem],
                "raw": raw,
                "final": [rle_json(r) for r in final],
                "records": records,
            }
        del pred, image

    summary = {
        "checkpoint": str(args.checkpoint), "mask_level": args.mask_level,
        "score": args.score, "contain": args.contain, "gap": args.gap,
        "images": len(names), **summarize(totals),
    }
    print("SUMMARY", json.dumps(summary, ensure_ascii=False), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.dump:
        Path(args.dump).parent.mkdir(parents=True, exist_ok=True)
        Path(args.dump).write_text(json.dumps(
            {"summary": summary, "images": images}, ensure_ascii=False))


if __name__ == "__main__":
    main()
