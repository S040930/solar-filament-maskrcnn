"""Dihedral test-time augmentation and detection caching."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

from .config import MASK_THR, SCORE_LOW, SIZE, TTA_ORDER
from .data import flat_input
from .postprocess import encode, rle_json


def apply_tta(inp: torch.Tensor, tta: str) -> torch.Tensor:
    if tta in ("r90", "r90h"):
        inp = torch.rot90(inp, 1, dims=[1, 2])
    elif tta == "r180":
        inp = torch.rot90(inp, 2, dims=[1, 2])
    elif tta in ("r270", "r270h"):
        inp = torch.rot90(inp, 3, dims=[1, 2])
    if tta == "v":
        inp = torch.flip(inp, dims=[1])
    if tta in ("h", "r90h", "r270h"):
        inp = torch.flip(inp, dims=[2])
    return inp.contiguous()


def invert_mask(mask: np.ndarray, tta: str) -> np.ndarray:
    if tta == "h":
        return np.ascontiguousarray(mask[:, ::-1])
    if tta == "v":
        return np.ascontiguousarray(mask[::-1, :])
    if tta == "r180":
        return np.ascontiguousarray(mask[::-1, ::-1])
    if tta == "r90":
        return np.ascontiguousarray(np.rot90(mask, -1))
    if tta == "r270":
        return np.ascontiguousarray(np.rot90(mask, 1))
    if tta == "r90h":
        return np.ascontiguousarray(np.rot90(mask[:, ::-1], -1))
    if tta == "r270h":
        return np.ascontiguousarray(np.rot90(mask[:, ::-1], 1))
    return np.ascontiguousarray(mask)


def invert_box(box: list[float], tta: str, size: int = SIZE) -> list[float]:
    """Map a predicted box from the TTA frame back to the original frame."""
    b = [float(v) for v in box]
    if tta == "h":
        return [size - b[2], b[1], size - b[0], b[3]]
    if tta == "v":
        return [b[0], size - b[3], b[2], size - b[1]]
    if tta == "r180":
        return [size - b[2], size - b[3], size - b[0], size - b[1]]
    if tta == "r90":
        return [size - b[3], b[0], size - b[1], b[2]]
    if tta == "r270":
        return [b[1], size - b[2], b[3], size - b[0]]
    if tta == "r90h":
        return [size - b[3], size - b[2], size - b[1], size - b[0]]
    if tta == "r270h":
        return [b[1], b[0], b[3], b[2]]
    return b


def collect(model, names: list[str], image_dir: str | Path,
            ttas: tuple[str, ...] = TTA_ORDER, score_low: float = SCORE_LOW,
            mask_thr: float = MASK_THR, device: torch.device | None = None,
            amp_dtype=torch.bfloat16, size: int = SIZE) -> dict:
    """Run one model under each TTA and cache low-threshold detections.

    Each detection stores its score, the *predicted* box mapped back to the
    original frame, full-resolution RLE, and a 256x256 RLE proxy for fast
    cross-model clustering.  The box must be the prediction box, not the mask
    bounding box: the two are not equivalent for the cluster gate and the
    union box (45/178 test images change if the mask box is used).
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_dir = Path(image_dir)
    out: dict[str, dict[str, list[dict]]] = {}
    for name in tqdm(names, desc="tta"):
        inp = torch.from_numpy(flat_input(image_dir / name, size)).to(device)
        per = {}
        for tta in ttas:
            with torch.inference_mode(), torch.autocast(
                    device_type=device.type, dtype=amp_dtype,
                    enabled=device.type == "cuda"):
                pred = model([apply_tta(inp, tta)])[0]
            dets = []
            for i in np.argsort(-pred["scores"].detach().cpu().numpy()):
                score = float(pred["scores"][i])
                if score < score_low:
                    break
                prob = pred["masks"][i, 0]
                binary = prob >= mask_thr
                if not bool(binary.any()):
                    continue
                mask = invert_mask(binary.cpu().numpy().astype(np.uint8), tta)
                box = invert_box(pred["boxes"][i].detach().cpu().tolist(), tta, size)
                small = (cv2.resize(mask * 255, (256, 256),
                                    interpolation=cv2.INTER_AREA) >= 127).astype(np.uint8)
                dets.append({
                    "score": score,
                    "box": box,
                    "rle": rle_json(encode(mask)),
                    "small": rle_json(encode(small)),
                    "area": int(mask.sum()),
                })
            per[tta] = dets
            del pred
        out[name] = per
        del inp
    return out
