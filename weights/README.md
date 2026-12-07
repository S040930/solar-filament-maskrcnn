# Reference checkpoints

The two checkpoints used for the 1075-row reference submission are stored with
Git LFS.

| file | model | size | sha256 |
|---|---|---:|---|
| `v4_best.pt` | R50-FPN (code tag `v4`) | 176,205,486 B | `32a15ac430eb5fe7efb425852e98d743b92ae31c1183686af0ab3fc6dcdefeeb` |
| `v5_best.pt` | R50-FPN-v2 (code tag `v5`) | 183,895,677 B | `70baffa0a00d810fc16b79485aa94d3249107b984765296776c65037604861ce` |

After cloning:

```bash
git lfs install
git lfs pull
```

Without `git-lfs`, these two paths contain small pointer files, not the
weights.  Verify with:

```bash
shasum -a 256 v4_best.pt v5_best.pt
```

Usage:

```bash
python scripts/predict.py --data /path/to/MAGFiLO_1.0_Kaggle_2026 \
    --v4 weights/v4_best.pt --v5 weights/v5_best.pt --out submission.csv
```

Expected on the original environment (PyTorch 2.4.1, CUDA 12.1, RTX 4080
SUPER, bf16): 1075 rows / 178 images / overlap 0.  Different GPU, CUDA or
PyTorch builds can change individual masks.

`v4_best_ema.pt`, `v5_best_ema.pt` and `v5_last.pt` are not included; they are
not needed for the reference submission and can be regenerated with
`scripts/train.py`.
