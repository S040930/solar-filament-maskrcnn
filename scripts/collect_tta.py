#!/usr/bin/env python
"""Cache TTA detections for a checkpoint.

    python scripts/collect_tta.py --data ... --checkpoint weights/v4_best.pt \
        --tag v4 --split test --out-dir outputs/tta_cache

The JSON cache is the input to ``scripts/sweep_fusion.py`` and lets
``scripts/predict.py`` skip the GPU when experimenting with fusion settings.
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

from solarfil.config import MASK_THR, SCORE_LOW, TTA_ORDER  # noqa: E402
from solarfil.data import split_names  # noqa: E402
from solarfil.model import load_model  # noqa: E402
from solarfil.tta import collect  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--mask-level", default=None)
    ap.add_argument("--ttas", default=",".join(TTA_ORDER))
    ap.add_argument("--score-low", type=float, default=SCORE_LOW)
    ap.add_argument("--mask-thr", type=float, default=MASK_THR)
    ap.add_argument("--out-dir", default="outputs/tta_cache")
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    data = Path(args.data)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and not args.allow_cpu:
        raise SystemExit("CUDA is not available; pass --allow-cpu to run slowly on CPU")
    model, ck = load_model(args.checkpoint, device, channels_last=True,
                           mask_level=args.mask_level)

    if args.split == "test":
        image_dir = data / "test" / "test_images"
        names = sorted(p.name for p in image_dir.glob("*.jpeg")
                       if not p.name.startswith("._"))
    else:
        image_dir = data / "train" / "train_images"
        coco = COCO(str(data / "train" /
                        "MAGFiLO_1.0_Annotations_kaggle2026_train.json"))
        _, val_names = split_names(coco, int(ck.get("seed", 42)))
        names = sorted(val_names)
    if args.limit:
        names = names[: args.limit]

    ttas = tuple(t.strip() for t in args.ttas.split(",") if t.strip())
    stem = args.tag if args.split == "val" else f"{args.tag}_test"
    out = Path(args.out_dir) / f"{stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    cache = {"meta": {"tag": args.tag, "split": args.split,
                      "mask_level": args.mask_level, "ttas": list(ttas),
                      "score_low": args.score_low, "mask_thr": args.mask_thr},
             "images": {}}
    if out.exists():
        cache = json.loads(out.read_text())
        cache["meta"].update({"ttas": list(ttas), "score_low": args.score_low,
                              "mask_thr": args.mask_thr, "split": args.split})
    todo = [n for n in names if n not in cache["images"]]
    print(f"{args.tag}/{args.split}: {len(names)} images, {len(todo)} to run, "
          f"ttas={ttas}", flush=True)

    if todo:
        new = collect(model, todo, image_dir, ttas=ttas,
                      score_low=args.score_low, mask_thr=args.mask_thr,
                      device=device)
        cache["images"].update(new)
        out.write_text(json.dumps(cache, ensure_ascii=False))
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
