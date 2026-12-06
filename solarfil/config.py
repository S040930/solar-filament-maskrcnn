"""Shared defaults for the solar-filament Mask R-CNN pipeline.

The values here are the ones used for the reference submission.  They are
deliberately plain constants rather than a config file: every ablation in
``docs/experiments.md`` changes one of them, and the winning configuration is
the one recorded here.
"""
from __future__ import annotations

SIZE = 2048

#: Mask RoIAlign sampling grid. 28 produces 56x56 mask logits, which keeps
#: sub-pixel detail on the thin (median ~11 px) filaments.
MASK_POOL = 28

#: Feature levels used by the mask head at inference. "p3" = P2 + P3
#: (strides 4 and 8), the configuration selected for the final submission.
MASK_LEVEL = "p3"
MASK_LEVELS = {
    "full": ["0", "1", "2", "3"],
    "p4": ["0", "1", "2"],
    "p3": ["0", "1"],
    "p2": ["0"],
}

#: Fixed TTA order. The order matters: a set-based iteration changes the
#: greedy-clustering seed order and therefore a handful of masks.
TTA_ORDER = ("h", "id", "r180", "v")

#: Low score threshold used when caching TTA detections.
SCORE_LOW = 0.4
MASK_THR = 0.5

#: Fusion / post-processing defaults (reference submission).
MIN_TAGS = 2        # a cluster must be seen by both models
SCORE = 0.78        # mean fused score
FALLBACK = 0.60     # used only when an image has no cluster above SCORE
CONTAIN = 0.8       # drop an instance covered >=80% by a higher-scoring one
GAP = 2             # merge fragments separated by <=2 px
CLUSTER_IOU = 0.5   # mask IoU on the 256x256 proxy
BOX_IOU = 0.3       # box IoU gate before comparing masks

#: Training defaults.
EPOCHS = 50
CYCLE_EPOCHS = 10
VAL_FRACTION = 0.2
SEED = 42
