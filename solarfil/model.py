"""Mask R-CNN construction and checkpoint loading."""
from __future__ import annotations

from pathlib import Path

import torch
from torchvision.models.detection import (
    MaskRCNN_ResNet50_FPN_Weights,
    MaskRCNN_ResNet50_FPN_V2_Weights,
    maskrcnn_resnet50_fpn,
    maskrcnn_resnet50_fpn_v2,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.ops import MultiScaleRoIAlign

from .config import MASK_LEVEL, MASK_LEVELS, MASK_POOL, SIZE


def build_model(arch: str = "v1", pretrained: bool = False,
                mask_level: str = MASK_LEVEL, mask_pool: int = MASK_POOL,
                size: int = SIZE):
    """Single-class Mask R-CNN with a finer mask head.

    ``arch='v1'`` is COCO Mask R-CNN R50-FPN; ``arch='v2'`` is the stronger
    R50-FPN-v2 backbone (BatchNorm, trained from scratch here).  ``mask_level``
    selects which FPN levels feed the mask head; ``p3`` keeps P2/P3 (stride 4
    and 8), which matters for filaments only a few pixels thick.
    """
    if arch == "v2":
        weights = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None
        model = maskrcnn_resnet50_fpn_v2(
            weights=weights, weights_backbone=None, min_size=size, max_size=size,
            box_score_thresh=0.01, box_detections_per_img=100)
    else:
        weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None
        model = maskrcnn_resnet50_fpn(
            weights=weights, weights_backbone=None, min_size=size, max_size=size,
            box_score_thresh=0.01, box_detections_per_img=100)

    model.roi_heads.box_predictor = FastRCNNPredictor(
        model.roi_heads.box_predictor.cls_score.in_features, 2)
    model.roi_heads.mask_predictor = MaskRCNNPredictor(
        model.roi_heads.mask_predictor.conv5_mask.in_channels, 256, 2)
    model.roi_heads.mask_roi_pool = MultiScaleRoIAlign(
        featmap_names=MASK_LEVELS.get(mask_level, MASK_LEVELS[MASK_LEVEL]),
        output_size=mask_pool, sampling_ratio=2)
    # More RPN proposals at test time; selected by the P0.5 inference scan.
    model.rpn._post_nms_top_n["testing"] = 2000
    return model


def load_model(path: str | Path, device: torch.device,
               channels_last: bool = True, mask_level: str | None = None):
    """Load a checkpoint and return ``(eval_model, checkpoint)``.

    ``channels_last`` must stay on for the reference numbers: with bf16,
    changing the memory format changes convolution accumulation order, which
    can move scores by ~1e-2 -- enough to flip boundary detections.
    """
    ck = torch.load(path, map_location="cpu", weights_only=False)
    meta = ck.get("arch") or {}
    if isinstance(meta, str):
        meta = {"name": meta}
    arch = meta.get("name", "v1")
    level = mask_level or meta.get("mask_level") or MASK_LEVEL
    pool = int(ck.get("mask_pool", MASK_POOL))

    model = build_model(arch=arch, mask_level=level, mask_pool=pool)
    model.load_state_dict(ck["model"])
    model = model.to(device)
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    return model.eval(), ck
