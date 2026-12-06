#!/usr/bin/env python
"""Sweep fusion / post-processing settings on cached validation detections.

    python scripts/sweep_fusion.py --data ... --cache-dir outputs/tta_cache \
        --scores .6,.68,.74,.78,.82 --min-tags 1,2

This reproduces the score / min-tags / contain / gap tables in
``docs/experiments.md`` without touching the GPU.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from pycocotools.coco import COCO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from solarfil.config import TTA_ORDER  # noqa: E402
from solarfil.data import split_names  # noqa: E402
from solarfil.fuse import build_items, finalize  # noqa: E402
from solarfil.metrics import counts_official, summarize  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cache-dir", default="outputs/tta_cache")
    ap.add_argument("--tags", default="v4,v5")
    ap.add_argument("--ttas", default=",".join(TTA_ORDER))
    ap.add_argument("--scores", default=".6,.68,.74,.78,.82")
    ap.add_argument("--min-tags", default="1,2")
    ap.add_argument("--contains", default=".8")
    ap.add_argument("--gaps", default="2")
    ap.add_argument("--fallbacks", default="0")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    tags = tuple(t.strip() for t in args.tags.split(",") if t.strip())
    ttas = tuple(t.strip() for t in args.ttas.split(",") if t.strip())
    scores = [float(x) for x in args.scores.split(",")]
    min_tags = [int(x) for x in args.min_tags.split(",")]
    contains = [float(x) for x in args.contains.split(",")]
    gaps = [int(x) for x in args.gaps.split(",")]
    fallbacks = [float(x) for x in args.fallbacks.split(",")]

    caches = {}
    for tag in tags:
        path = Path(args.cache_dir) / f"{tag}.json"
        if not path.exists():
            raise SystemExit(f"missing validation cache: {path}")
        caches[tag] = json.loads(path.read_text())["images"]
    names = sorted(caches[tags[0]])
    if args.limit:
        names = names[: args.limit]

    coco = COCO(str(Path(args.data) / "train" /
                    "MAGFiLO_1.0_Annotations_kaggle2026_train.json"))
    _, val_names = split_names(coco, 42)
    by_name = defaultdict(list)
    for rec in coco.dataset["images"]:
        if rec["file_name"] in val_names:
            by_name[rec["file_name"]].append(rec["id"])

    # Fusion itself does not depend on the score / contain / gap settings, so
    # build the clusters once for each min_tags value.
    items = {mt: {name: build_items(caches, name, tags=tags, tta_order=ttas,
                                    min_tags=mt)
                  for name in names}
             for mt in min_tags}

    rows = []
    for mt in min_tags:
        for score in scores:
            for contain in contains:
                for gap in gaps:
                    for fallback in fallbacks:
                        totals = {"s": 0.0, "tp": 0, "fp": 0, "fn": 0,
                                  "frag": 0, "merge": 0}
                        n_inst = 0
                        for name in names:
                            rles = finalize(items[mt][name], score=score,
                                            fallback=fallback, contain=contain,
                                            gap=gap)
                            n_inst += len(rles)
                            for img_id in by_name.get(name, []):
                                anns = coco.loadAnns(coco.getAnnIds(imgIds=[img_id]))
                                gt = [coco.annToRLE(a) for a in anns]
                                for key, value in counts_official(gt, rles).items():
                                    totals[key] += value
                        rows.append({"score": score, "min_tags": mt,
                                     "contain": contain, "gap": gap,
                                     "fallback": fallback, "instances": n_inst,
                                     **summarize(totals)})
    rows.sort(key=lambda r: -r["core"])
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
