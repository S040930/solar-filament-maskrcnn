#!/usr/bin/env python
"""Train the v4 (R50-FPN) and v5 (R50-FPN-v2) models.

    python scripts/train.py --data /path/to/MAGFiLO_1.0_Kaggle_2026 --both

Each model is trained from COCO-pretrained weights for 50 epochs with 10-epoch
cosine warm restarts.  On an RTX 4080 SUPER this is roughly 5-6 hours per
model.  ``--both`` writes ``v4_best.pt`` / ``v5_best.pt`` into ``--out``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from pycocotools.coco import COCO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from solarfil.config import EPOCHS, MASK_LEVEL, MASK_POOL, SEED  # noqa: E402
from solarfil.data import prepare_flat_cache, split_names  # noqa: E402
from solarfil.train import train_model  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True,
                    help="dataset root containing train/ and test/")
    ap.add_argument("--cache-dir", default="data/disk_cache",
                    help="flat cache; built automatically when missing")
    ap.add_argument("--out", default="weights")
    ap.add_argument("--tag", default="v4")
    ap.add_argument("--arch", choices=["v1", "v2"], default="v1")
    ap.add_argument("--both", action="store_true",
                    help="train v4 (v1) then v5 (v2) with the same recipe")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--cycle", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--backbone-lr", type=float, default=0.2)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--eval-score", type=float, default=0.78)
    ap.add_argument("--mask-pool", type=int, default=MASK_POOL)
    ap.add_argument("--mask-level", default=MASK_LEVEL)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--limit", type=int, default=0,
                    help="only the first N training records (smoke test)")
    args = ap.parse_args()

    data = Path(args.data)
    annot = data / "train" / "MAGFiLO_1.0_Annotations_kaggle2026_train.json"
    train_images = data / "train" / "train_images"
    if not annot.exists():
        raise SystemExit(f"annotation file not found: {annot}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    coco = COCO(str(annot))
    train_names, val_names = split_names(coco, args.seed)
    stems = sorted({Path(n).stem for n in train_names | val_names})
    geometry = prepare_flat_cache([train_images / f"{s}.jpeg" for s in stems],
                                  args.cache_dir, workers=max(1, args.workers))

    jobs = [("v4", "v1"), ("v5", "v2")] if args.both else [(args.tag, args.arch)]
    for tag, arch in jobs:
        train_model(
            tag, arch, coco, train_names, val_names, geometry, args.cache_dir,
            args.out, device, epochs=args.epochs, cycle_epochs=args.cycle,
            batch_size=args.batch_size, lr=args.lr,
            backbone_lr=args.backbone_lr, workers=args.workers,
            eval_every=args.eval_every, eval_score=args.eval_score,
            mask_pool=args.mask_pool, mask_level=args.mask_level,
            seed=args.seed, limit=args.limit)


if __name__ == "__main__":
    main()
