#!/usr/bin/env python
"""Run two models with 4-view TTA, fuse, and write a submission CSV.

    python scripts/predict.py --data /path/to/MAGFiLO_1.0_Kaggle_2026 \
        --v4 weights/v4_best.pt --v5 weights/v5_best.pt

Reference output with the released checkpoints: 1075 rows / 178 test images /
overlap 0.  ``--use-cache`` reuses ``outputs/tta_cache`` instead of running the
GPU, which makes fusion experiments cheap.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from pycocotools.coco import COCO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from solarfil.config import (CONTAIN, FALLBACK, GAP, MIN_TAGS, SCORE,  # noqa: E402
                             TTA_ORDER)
from solarfil.data import split_names  # noqa: E402
from solarfil.fuse import check_submission, submission_rows, write_submission  # noqa: E402
from solarfil.model import load_model  # noqa: E402
from solarfil.tta import collect  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--v4", default="weights/v4_best.pt")
    ap.add_argument("--v5", default="weights/v5_best.pt")
    ap.add_argument("--split", choices=["test", "val"], default="test")
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--cache-dir", default="outputs/tta_cache")
    ap.add_argument("--use-cache", action="store_true",
                    help="load cached TTA detections instead of running the models")
    ap.add_argument("--save-cache", action="store_true")
    ap.add_argument("--min-tags", type=int, default=MIN_TAGS)
    ap.add_argument("--score", type=float, default=SCORE)
    ap.add_argument("--fallback", type=float, default=FALLBACK)
    ap.add_argument("--contain", type=float, default=CONTAIN)
    ap.add_argument("--gap", type=int, default=GAP)
    ap.add_argument("--ttas", default=",".join(TTA_ORDER))
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    data = Path(args.data)
    if args.split == "test":
        image_dir = data / "test" / "test_images"
        names = sorted(p.name for p in image_dir.glob("*.jpeg")
                       if not p.name.startswith("._"))
    else:
        image_dir = data / "train" / "train_images"
        coco = COCO(str(data / "train" /
                        "MAGFiLO_1.0_Annotations_kaggle2026_train.json"))
        _, val_names = split_names(coco, 42)
        names = sorted(val_names)
    if args.limit:
        names = names[: args.limit]

    ttas = tuple(t.strip() for t in args.ttas.split(",") if t.strip())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and not args.allow_cpu:
        raise SystemExit("CUDA is not available; pass --allow-cpu to run slowly on CPU")

    cache_dir = Path(args.cache_dir)
    tag_paths = {"v4": args.v4, "v5": args.v5}
    caches = {}
    for tag, path in tag_paths.items():
        cache_path = cache_dir / (f"{tag}.json" if args.split == "val"
                                  else f"{tag}_test.json")
        if args.use_cache and cache_path.exists():
            caches[tag] = json.loads(cache_path.read_text())["images"]
            print(f"{tag}: loaded {len(caches[tag])} images from {cache_path}")
            continue
        if not Path(path).exists():
            raise SystemExit(f"checkpoint not found: {path}")
        model, _ = load_model(path, device, channels_last=True)
        caches[tag] = collect(model, names, image_dir, ttas=ttas, device=device)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if args.save_cache:
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(
                {"meta": {"tag": tag, "ttas": list(ttas)},
                 "images": caches[tag]}, ensure_ascii=False))
            print(f"{tag}: wrote {cache_path}")

    rows = submission_rows(caches, names, tags=("v4", "v5"),
                           min_tags=args.min_tags, score=args.score,
                           fallback=args.fallback, contain=args.contain,
                           gap=args.gap)
    write_submission(rows, args.out)
    n_rows, n_images, overlap = check_submission(args.out)
    summary = {"rows": n_rows, "images": n_images, "overlap": overlap,
               "out": str(args.out), "min_tags": args.min_tags,
               "score": args.score, "fallback": args.fallback,
               "contain": args.contain, "gap": args.gap}
    print(json.dumps(summary, ensure_ascii=False))
    if overlap:
        raise SystemExit("overlapping masks in submission")
    if args.split == "test" and (n_rows, n_images) != (1075, 178):
        print("NOTE: reference values are 1075 rows / 178 images; "
              "retrained weights or a different GPU will change them.")


if __name__ == "__main__":
    main()
