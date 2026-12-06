# Dataset

The competition dataset is **not** redistributed in this repository.
Download `MAGFiLO_1.0_Kaggle_2026` from the Kaggle competition page and
arrange it as:

```
MAGFiLO_1.0_Kaggle_2026/
├── train/
│   ├── MAGFiLO_1.0_Annotations_kaggle2026_train.json
│   └── train_images/*.jpeg
└── test/
    └── test_images/*.jpeg
```

Facts used by the split and the reports:

| item | value |
|---|---|
| unique training frames | 707 |
| annotation image records | 1154 (411 frames x1, 145 x2, 151 x3) |
| training instances | 8199 |
| test frames | 180 |
| image size | 2048 x 2048 |
| bbox median | 74.5 x 69.6 px |
| mask area p10 / p50 / p90 | 410 / 1228 / 4685 px2 |
| equivalent width p10 / p50 / p90 | 7.5 / 12.9 / 23.7 px |

Equivalent width is mask area divided by the longer bbox side; it is a better
measure of filament thickness than the bbox width.

`scripts/preprocess.py` builds the flat-image cache under
`data/disk_cache/` (one PNG per frame plus `disk.json`).  It is not part of
the repository either; it takes a few minutes to regenerate.
