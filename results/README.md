# Results

All numbers are on the **139-image date-grouped validation split** (`split.json`,
seed 42), record-mode: each annotation version of an image is scored separately.
`core` is matched-set PQ (IoU > 0.5); `official` additionally subtracts a
fragmentation / over-merge penalty.  The public leaderboard score is reported
where available; the local proxy is optimistic relative to it (see
`docs/experiments.md`).

The project has two models: **R50-FPN** and **R50-FPN-v2**.  `v4` / `v5` in
older filenames are experiment-run numbers, not model versions; the files here
use descriptive names.

## Main progression

| pipeline | TP | FP | FN | core | official |
|---|---:|---:|---:|---:|---:|
| R50-FPN, single view | 1048 | 567 | 559 | 0.4307 | 0.4133 |
| R50-FPN + P2/P3 mask head | 1058 | 560 | 549 | 0.4351 | 0.4194 |
| R50-FPN + p3 + 4-view TTA | – | – | – | 0.4418 | 0.4288 |
| R50-FPN-v2 + 4-view TTA | – | – | – | 0.4415 | 0.4319 |
| Both models, min_tags=1 | 993 | 413 | 604 | 0.4513 | 0.4409 |
| **Both models, min_tags=2** | **996** | **373** | **601** | **0.4597** | **0.4505** |
| + empty-image fallback (score >= 0.60) | – | – | – | 0.4606 | – |
| + FP classifier (p >= 0.60) | 1034 | 416 | 565 | 0.4635 | 0.4546 |

Earlier R50-FPN-v2 single-model run (pre-p3, useful as a baseline):
TP 932 / FP 530 / FN 661, core 0.4083 / official 0.3993.

Reference submission: **1075 rows / 178 images / overlap 0**; public LB **0.38**
at submission time.

## Files

| file | contents |
|---|---|
| `metrics/single_model_r50fpn_best.json` | R50-FPN best checkpoint, single view |
| `metrics/single_model_r50fpn_last.json` | R50-FPN last checkpoint (selection effect) |
| `metrics/single_model_r50fpn_p3.json` | R50-FPN with P2/P3 mask head |
| `metrics/single_model_r50fpn_v2_early.json` | earlier R50-FPN-v2 run |
| `metrics/fusion_score_sweep_min_tags1.json` | score sweep, one model required |
| `metrics/fusion_require_both_models.json` | min_tags=2 reference |
| `metrics/fp_classifier.json` | FP classifier and baseline |
| `metrics/error_attribution_r50fpn_p3.json` | FN/FP buckets and oracle gains |
| `metrics/assembly_ab_report.md` | ten post-processing variants V0-V9 |
| `metrics/train_log_r50fpn.jsonl` | per-epoch R50-FPN training log |
| `split.json` | exact train/validation file names (seed 42) |
| `submissions/submission_best.csv` | reference best submission |
| `submissions/submission_r50fpn_p3.csv` | single-model submission |
| `submissions/submission_r50fpn.csv` | R50-FPN before the p3 mask-head change |

### Original filenames

The submission files were renamed for readability; the original competition
artifacts are:

| now | originally |
|---|---|
| `submissions/submission_best.csv` | `submission_v4v5_tta_mt2_fb.csv` |
| `submissions/submission_r50fpn_p3.csv` | `submission_v4_p3.csv` |
| `submissions/submission_r50fpn.csv` | `submission_v4_flat.csv` |

The two reference checkpoints are stored in `weights/` with Git LFS
(`v4_best.pt`, `v5_best.pt`); run `git lfs pull` after cloning.  EMA / last
checkpoints are not included and can be regenerated with `scripts/train.py`.
The reference CSV is also included so fusion and post-processing can be checked
without a GPU.
