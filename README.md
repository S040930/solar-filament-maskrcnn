# Solar Filament Instance Segmentation with Mask R-CNN

Solar filaments (暗条) are cool, dense plasma structures suspended in the
chromosphere, visible as dark threads in full-disk Hα images. This repository is
a cleaned-up implementation of our MAGFiLO 1.0 / Kaggle 2026 solution: two
single-class Mask R-CNN models, limb-darkening-corrected 2048×2048 inputs,
four-view TTA, and mask-level fusion. The reference submission and all measured
ablations are included.

这是一个**太阳暗条实例分割**项目的整理版：Mask R-CNN + 临边校正 + 4 向 TTA +
双模型掩膜融合。代码、训练/推理脚本、验证结果、错误归因和参考提交都在仓库里。

**一句话**：先把日面做临边校正，再用两个 Mask R-CNN（R50-FPN 和 R50-FPN-v2）
各跑 4 个视角，最后把 8 组掩膜投票融合成提交。

## 先看这里：名字对照

这个项目只有**两个模型**。`v4` / `v5` 是实验迭代时的编号（第 4、5 次训练），
不是模型版本，也不是数据集版本。代码里保留这两个 tag，是因为 checkpoint 和
TTA 缓存的 meta 记录了它们；README 和结果文件用描述性名字。

| 名称 | 是什么 |
|---|---|
| **R50-FPN**（代码 tag `v4`） | torchvision Mask R-CNN，ResNet-50 FPN，COCO v1 权重 |
| **R50-FPN-v2**（代码 tag `v5`） | torchvision Mask R-CNN，ResNet-50 FPN v2，COCO v2 权重 |
| `p3` | mask head 只用 FPN 的 P2/P3 层（stride 4/8），不是第三个模型 |
| 4-view TTA | 原图、水平翻转、180° 旋转、垂直翻转，共 4 个视角 |
| `min_tags=2`（旧缩写 `mt2`） | 融合时一个实例必须同时被两个模型检测到 |
| `fallback=0.60`（旧缩写 `fb`） | 一张图没有任何 ≥0.78 的实例时，退回保留 ≥0.60 的 |
| `core` / `official` | 本地 PQ 代理指标；official 额外扣碎片/过合并 |

下面的命令、权重文件名（`weights/v4_best.pt` / `weights/v5_best.pt`）和
TTA 缓存 key 仍沿用代码 tag：`v4` = R50-FPN，`v5` = R50-FPN-v2。

## Results

139-image date-grouped validation split, record-mode PQ proxy:

| pipeline | TP | FP | FN | core | official |
|---|---:|---:|---:|---:|---:|
| R50-FPN, single view | 1048 | 567 | 559 | 0.4307 | 0.4133 |
| R50-FPN + P2/P3 mask head, single view | 1058 | 560 | 549 | 0.4351 | 0.4194 |
| R50-FPN + p3 + 4-view TTA | – | – | – | 0.4418 | 0.4288 |
| R50-FPN-v2 + 4-view TTA | – | – | – | 0.4415 | 0.4319 |
| Both models, 4-view TTA, min_tags=1 | 993 | 413 | 604 | 0.4513 | 0.4409 |
| **Both models, 4-view TTA, min_tags=2** | **996** | **373** | **601** | **0.4597** | **0.4505** |
| + empty-image fallback | – | – | – | 0.4606 | – |
| + FP classifier (p ≥ 0.60) | 1034 | 416 | 565 | 0.4635 | 0.4546 |

Reference submission: **1075 rows / 178 images / overlap 0**, public LB **0.38**
at submission time.  `core` is matched-set PQ (IoU > 0.5); `official` subtracts
a fragmentation / over-merge penalty.  See [docs/experiments.md](docs/experiments.md)
for the full ablation log and the metric caveats.

## Method

1. **Disk geometry + flat input** (`solarfil/disk.py`).
   The limb is located by snapping several seed circles to the sharpest radial
   edge and choosing the smallest well-supported circle; the halo outside the
   limb is thus ignored.  Intensity is divided by the median radial profile to
   remove limb darkening.  The model sees
   `[flat intensity, normalised radius, disk mask]` at 2048×2048.
2. **Two Mask R-CNNs** (`solarfil/model.py`).
   R50-FPN (v4) and R50-FPN-v2 (v5), both single-class, mask RoIAlign 28
   (56×56 logits), mask head on P2/P3, 2000 RPN test proposals.
   Training: 50 epochs, 10-epoch cosine warm restarts, AdamW8bit, bf16,
   channels_last, BCE mask loss, EMA 0.999.
3. **TTA + fusion** (`solarfil/tta.py`, `solarfil/fuse.py`).
   Four dihedral views per model (`h, id, r180, v`), greedy mask-IoU clustering
   (box gate 0.3, 256×256 mask IoU 0.5), ≥50% pixel vote, require both models
   (`min_tags=2`), mean fused score ≥ 0.78.
4. **Post-processing** (`solarfil/postprocess.py`).
   Containment filter 0.8, fragment merge gap 2 px, disjoint reassignment;
   empty-image fallback to score ≥ 0.60.

## Repository layout

```
solarfil/                  # importable pipeline
├── disk.py                # limb detection + limb-darkening correction
├── data.py                # date-grouped split, flat cache, dataset
├── model.py               # Mask R-CNN construction / checkpoint loading
├── tta.py                 # dihedral TTA + detection cache
├── fuse.py                # mask-level clustering and fusion
├── postprocess.py         # RLE, contain, fragment merge, disjoint
├── metrics.py             # record-mode core / official PQ
└── train.py               # training loop + EMA
scripts/
├── preprocess.py          # build data/disk_cache
├── train.py               # train v4 / v5
├── evaluate.py            # validation metrics (+ raw/final dump)
├── collect_tta.py         # cache TTA detections for fusion sweeps
├── predict.py             # two models + fusion -> submission.csv
├── sweep_fusion.py        # score / min_tags / contain / gap sweep
└── attribute_errors.py    # FN/FP failure buckets + oracle gains
notebooks/
├── train_and_submit.ipynb # thin end-to-end driver for scripts/
└── reference_train_and_submit.ipynb  # original self-contained notebook
results/
├── metrics/               # JSON logs for every table above
├── submissions/           # reference submission CSVs
└── split.json             # exact train/val file names (seed 42)
weights/                   # reference checkpoints (Git LFS)
├── v4_best.pt             # R50-FPN
└── v5_best.pt             # R50-FPN-v2
tests/test_core.py         # RLE / metric / fusion / submission tests
docs/experiments.md        # detailed Chinese experiment log
data/README.md             # dataset layout and statistics
```

## Trained weights

The two checkpoints used for the reference submission are stored in `weights/`
with **Git LFS**:

| file | model | size | sha256 |
|---|---|---:|---|
| `weights/v4_best.pt` | R50-FPN (code tag `v4`) | 168 MiB | `32a15ac430eb5fe7efb425852e98d743b92ae31c1183686af0ab3fc6dcdefeeb` |
| `weights/v5_best.pt` | R50-FPN-v2 (code tag `v5`) | 175 MiB | `70baffa0a00d810fc16b79485aa94d3249107b984765296776c65037604861ce` |

If you cloned without Git LFS, these paths contain small pointer files. Install
`git-lfs` and run:

```bash
git lfs install
git lfs pull
```

The two files are enough for `scripts/predict.py`; the `*_ema.pt` / `*_last.pt`
checkpoints are not needed for the reference submission.

## Quick start

### 1. Environment

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Install PyTorch/torchvision following the CUDA version of your machine first if
the default wheel is not the one you want.  `bitsandbytes` is optional; the
training script falls back to `torch.optim.AdamW` when it is unavailable.

### 2. Data

Download `MAGFiLO_1.0_Kaggle_2026` from Kaggle and arrange it as described in
[data/README.md](data/README.md).  The dataset is not redistributed here.

### 3. Preprocess

```bash
python scripts/preprocess.py --data /path/to/MAGFiLO_1.0_Kaggle_2026 \
    --cache-dir data/disk_cache --workers 8
```

This writes one flat PNG per frame and `disk.json`; it is resumable.

### 4. Train

```bash
python scripts/train.py --data /path/to/MAGFiLO_1.0_Kaggle_2026 \
    --both --out weights --workers 4
```

`--both` trains v4 (R50-FPN) then v5 (R50-FPN-v2).  One model is about 5–6 hours
on an RTX 4080 SUPER; the two-model recipe is 15–20 hours.  Use
`--tag v4 --arch v1` to train only one.

### 5. Evaluate

```bash
python scripts/evaluate.py --data /path/to/MAGFiLO_1.0_Kaggle_2026 \
    --checkpoint weights/v4_best.pt --out results/v4_eval.json
```

The validation split is fixed by seed 42 (`results/split.json`).

### 6. Inference / submission

```bash
python scripts/predict.py --data /path/to/MAGFiLO_1.0_Kaggle_2026 \
    --v4 weights/v4_best.pt --v5 weights/v5_best.pt \
    --out submission.csv
```

The script prints `{rows, images, overlap}` and asserts zero overlap.  With the
reference checkpoints and the same GPU/bf16 setup the expected values are
**1075 / 178 / 0**; retrained weights or a different GPU can change individual
masks (the row count is usually still 1075).

To experiment with fusion without re-running the models:

```bash
python scripts/collect_tta.py --data ... --checkpoint weights/v4_best.pt \
    --tag v4 --split test --out-dir outputs/tta_cache
python scripts/collect_tta.py --data ... --checkpoint weights/v5_best.pt \
    --tag v5 --split test --out-dir outputs/tta_cache
python scripts/predict.py --data ... --use-cache --out submission.csv
```

A validation fusion sweep (reproduces the score / min_tags table):

```bash
python scripts/collect_tta.py --data ... --checkpoint weights/v4_best.pt \
    --tag v4 --split val
python scripts/collect_tta.py --data ... --checkpoint weights/v5_best.pt \
    --tag v5 --split val
python scripts/sweep_fusion.py --data ... --scores .6,.68,.74,.78,.82 \
    --min-tags 1,2 --out outputs/fusion_sweep.json
```

Error attribution:

```bash
python scripts/evaluate.py --data ... --checkpoint weights/v4_best.pt \
    --dump outputs/val_dump.json
python scripts/attribute_errors.py --dump outputs/val_dump.json \
    --out results/metrics/error_attribution.json
```

### 7. Tests

The RLE, metric, fusion and submission helpers have dependency-light tests:

```bash
python -m unittest discover -s tests -v
```

`notebooks/reference_train_and_submit.ipynb` is the original self-contained
notebook used for the reference submission; it does not import `solarfil` and
is kept as a known-good cross-check of the package.

## Reproducibility notes

- TTA order is fixed to `('h', 'id', 'r180', 'v')`.  Changing it changes the
  greedy-cluster seeds and a few masks.
- The detected box must be the model's `boxes` mapped back to the original
  frame, not the mask's bounding box; the two are not equivalent for the
  cluster gate (45/178 test images change if the mask box is used).
- Keep `channels_last` for inference.  Without it, bf16 convolution
  accumulation order changes and scores can move by ~1e-2, enough to flip
  boundary detections.
- Different GPU / CUDA / PyTorch versions can change individual masks; the
  included reference CSV is the exact output of the original environment
  (PyTorch 2.4.1, torchvision 0.19.1, CUDA 12.1, RTX 4080 SUPER).
- The local `official` metric is a proxy, not the competition scorer.  It is
  calibrated against human-human agreement (local 0.3409 vs official-scorer
  0.3399) but is optimistic in absolute terms; the public LB is 0.38.

## Results and artifacts

- [results/README.md](results/README.md) — all metrics, file-by-file.
- [docs/experiments.md](docs/experiments.md) — dataset statistics, ablations,
  error attribution, failed experiments, and the human-agreement analysis.
- `results/submissions/submission_best.csv` — reference best
  submission (1075 rows / 178 images).

## License and data

Code and the two reference checkpoints are released under the MIT License.
The MAGFiLO dataset is not included; please obtain it from the competition page
and follow its terms.  EMA / last checkpoints are not included; train them with
`scripts/train.py` if you need to resume.
