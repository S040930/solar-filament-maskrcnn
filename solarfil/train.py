"""Training loop for the two single-class Mask R-CNN models."""
from __future__ import annotations

import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import (CYCLE_EPOCHS, EPOCHS, MASK_LEVEL, MASK_POOL, SEED, SIZE)
from .data import Records
from .metrics import evaluate_model
from .model import build_model


class EMAModel:
    """Exponential moving average of model weights."""

    def __init__(self, model, decay: float = 0.999):
        self.decay = decay
        self.step = 0
        self.backup: dict = {}
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model) -> None:
        self.step += 1
        d = min(self.decay, (1 + self.step) / (10 + self.step))
        for k, v in model.state_dict().items():
            shadow = self.shadow[k]
            if shadow.is_floating_point():
                shadow.mul_(d).add_(v.detach(), alpha=1 - d)
            else:
                shadow.copy_(v)

    @torch.no_grad()
    def swap_in(self, model) -> None:
        self.backup = {}
        for k, v in model.state_dict().items():
            self.backup[k] = v.detach().clone()
            v.copy_(self.shadow[k])

    @torch.no_grad()
    def restore(self, model) -> None:
        if not self.backup:
            return
        for k, v in model.state_dict().items():
            v.copy_(self.backup[k])
        self.backup = {}


def _collate(batch):
    return [x[0] for x in batch], [x[1] for x in batch]


def train_model(tag: str, arch: str, coco, train_names: set[str],
                val_names: set[str], geometry: dict, cache_dir: str | Path,
                out_dir: str | Path, device: torch.device,
                epochs: int = EPOCHS, cycle_epochs: int = CYCLE_EPOCHS,
                batch_size: int = 1, lr: float = 1e-4, backbone_lr: float = 0.2,
                weight_decay: float = 0.05, warmup: int = 300, clip: float = 5.0,
                loss_skip: float = 50.0, ema_decay: float = 0.999,
                eval_every: int = 1, eval_score: float = 0.78,
                seed: int = SEED, workers: int = 2, limit: int = 0,
                mask_pool: int = MASK_POOL, mask_level: str = MASK_LEVEL,
                size: int = SIZE) -> Path:
    """Train one model and save its val-best native and EMA checkpoints."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    dataset = Records(coco, train_names, geometry, cache_dir, augment=True,
                      limit=limit, size=size)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        num_workers=0 if os.name == "nt" else workers,
                        collate_fn=_collate)
    try:
        model = build_model(arch, pretrained=True, mask_level=mask_level,
                            mask_pool=mask_pool, size=size)
    except Exception as exc:  # offline / no COCO weights cached
        print("COCO pretrained weights unavailable, using random init:", exc)
        model = build_model(arch, pretrained=False, mask_level=mask_level,
                            mask_pool=mask_pool, size=size)
    model = model.to(device).to(memory_format=torch.channels_last)

    backbone = [p for n, p in model.named_parameters() if n.startswith("backbone")]
    head = [p for n, p in model.named_parameters() if not n.startswith("backbone")]
    torch.backends.cudnn.benchmark = False
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    try:
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(
            [{"params": backbone, "lr": lr * backbone_lr},
             {"params": head, "lr": lr}],
            betas=(0.9, 0.999), eps=1e-8, weight_decay=weight_decay)
        opt_name = "bnb"
    except Exception as exc:
        print("bitsandbytes unavailable, falling back to torch.optim.AdamW:", exc)
        opt = torch.optim.AdamW(
            [{"params": backbone, "lr": lr * backbone_lr},
             {"params": head, "lr": lr}],
            betas=(0.9, 0.999), eps=1e-8, weight_decay=weight_decay)
        opt_name = "torch"

    steps = max(1, len(loader))
    warmup = min(warmup, max(1, epochs * steps // 10))
    cycle = max(1, cycle_epochs) * steps

    def lr_at(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = ((step - warmup) % cycle) / max(1, cycle)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    ema = EMAModel(model, ema_decay)
    amp = device.type == "cuda"
    amp_dtype = (torch.bfloat16 if amp and torch.cuda.is_bf16_supported()
                 else torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=amp and amp_dtype == torch.float16)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    best_path = out / f"{tag}_best.pt"
    best_ema_path = out / f"{tag}_best_ema.pt"
    for p in (best_path, best_ema_path):
        if p.exists():
            p.unlink()
    meta = {"mode": "flat", "seed": seed, "mask_pool": mask_pool,
            "mask_level": mask_level,
            "arch": {"name": arch, "anchors": "default", "mask_level": mask_level}}

    best, best_ema = -1.0, -1.0
    print(f"{tag}: {len(dataset)} records, optimizer={opt_name}, "
          f"amp={amp_dtype if amp else 'off'}, steps/epoch={steps}", flush=True)
    for epoch in range(epochs):
        model.train()
        t0, running, n = time.time(), 0.0, 0
        bar = tqdm(loader, desc=f"{tag} ep{epoch + 1}/{epochs}", leave=False)
        for images, targets in bar:
            images = [im.to(device) for im in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp):
                losses = model(images, targets)
                loss = sum(losses.values())
            if not torch.isfinite(loss) or float(loss) > loss_skip:
                opt.zero_grad(set_to_none=True)
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip, foreach=False)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            scheduler.step()
            ema.update(model)
            running += float(loss)
            n += 1
            bar.set_postfix(loss=f"{running / max(1, n):.3f}")
        print(f"{tag} ep{epoch + 1} loss {running / max(1, n):.3f} "
              f"{time.time() - t0:.0f}s", flush=True)

        if val_names and ((epoch + 1) % eval_every == 0 or epoch + 1 == epochs):
            metrics = evaluate_model(model, coco, val_names, geometry, cache_dir,
                                     device, amp_dtype, score=eval_score,
                                     size=size)
            ema.swap_in(model)
            metrics_ema = evaluate_model(model, coco, val_names, geometry, cache_dir,
                                         device, amp_dtype, score=eval_score,
                                         size=size)
            ema.restore(model)
            print(f"  val core {metrics['core']:.4f} official {metrics['official']:.4f} "
                  f"(tp {metrics['tp']} fp {metrics['fp']} fn {metrics['fn']}) | "
                  f"ema {metrics_ema['core']:.4f}/{metrics_ema['official']:.4f}",
                  flush=True)
            if metrics["core"] > best:
                best = metrics["core"]
                torch.save({"model": model.state_dict(), "epoch": epoch + 1,
                            "best": best, **meta}, best_path)
                print("  saved", best_path, flush=True)
            if metrics_ema["core"] > best_ema:
                best_ema = metrics_ema["core"]
                torch.save({"model": ema.shadow, "epoch": epoch + 1,
                            "best": best_ema, "ema": True, **meta}, best_ema_path)
        torch.save({"model": model.state_dict(), "epoch": epoch + 1,
                    "best": best, **meta}, out / f"{tag}_last.pt")
    if not best_path.exists():
        torch.save({"model": model.state_dict(), "epoch": epochs, "best": best,
                    **meta}, best_path)
    print(f"{tag} best core {best:.4f} -> {best_path}", flush=True)
    return best_path
