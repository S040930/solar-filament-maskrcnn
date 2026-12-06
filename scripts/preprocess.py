#!/usr/bin/env python
"""Build the flat-image cache used by training and evaluation.

    python scripts/preprocess.py --data /path/to/MAGFiLO_1.0_Kaggle_2026

Writes ``<cache>/flat/<stem>.png`` and ``<cache>/disk.json``.  The command is
resumable: existing entries are skipped.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from solarfil.data import prepare_flat_cache  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True,
                    help="dataset root containing train/ and test/")
    ap.add_argument("--cache-dir", default="data/disk_cache")
    ap.add_argument("--split", choices=["all", "train", "test"], default="all")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    data = Path(args.data)
    paths: list[Path] = []
    if args.split in ("all", "train"):
        paths += sorted((data / "train" / "train_images").glob("*.jpeg"))
    if args.split in ("all", "test"):
        paths += sorted((data / "test" / "test_images").glob("*.jpeg"))
    if not paths:
        raise SystemExit(f"no JPEG images found under {data}")

    geometry = prepare_flat_cache(paths, args.cache_dir, workers=args.workers)
    print(json.dumps({"images": len(paths), "geometries": len(geometry),
                      "cache": str(Path(args.cache_dir).resolve())}, ensure_ascii=False))


if __name__ == "__main__":
    main()
