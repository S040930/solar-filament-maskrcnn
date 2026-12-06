"""Solar filament instance segmentation with Mask R-CNN.

A compact, self-contained implementation of the pipeline described in
``docs/experiments.md``: flat (limb-darkening corrected) 2048x2048 inputs,
single-class Mask R-CNN, four-view TTA, and mask-level fusion of two models.
"""
from __future__ import annotations

__version__ = "1.0.0"

from .config import (BOX_IOU, CLUSTER_IOU, CONTAIN, FALLBACK, GAP, MASK_LEVEL,
                     MASK_LEVELS, MASK_POOL, MIN_TAGS, SCORE, SCORE_LOW, SIZE,
                     TTA_ORDER)
from .disk import Disk, detect_disk, flatten, read_image
from .fuse import (build_items, cluster, finalize, fuse_cluster,
                   submission_rows, write_submission)
from .model import build_model, load_model
from .postprocess import (contain_filter, decode, disjointize, encode,
                          merge_fragments, postprocess_single, rle_bytes,
                          rle_json)
from .tta import apply_tta, collect, invert_mask

__all__ = [
    "BOX_IOU", "CLUSTER_IOU", "CONTAIN", "FALLBACK", "GAP", "MASK_LEVEL",
    "MASK_LEVELS", "MASK_POOL", "MIN_TAGS", "SCORE", "SCORE_LOW", "SIZE",
    "TTA_ORDER", "Disk", "detect_disk", "flatten", "read_image", "build_items",
    "cluster", "finalize", "fuse_cluster", "submission_rows",
    "write_submission", "build_model", "load_model", "contain_filter",
    "decode", "disjointize", "encode", "merge_fragments", "postprocess_single",
    "rle_bytes", "rle_json", "apply_tta", "collect", "invert_mask",
]
