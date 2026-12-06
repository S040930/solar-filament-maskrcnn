#!/usr/bin/env python
"""Attribute validation TP/FP/FN to concrete failure modes.

    python scripts/evaluate.py ... --dump outputs/val_dump.json
    python scripts/attribute_errors.py --dump outputs/val_dump.json \
        --out results/metrics/error_attribution.json

Buckets follow ``docs/experiments.md``: an FN is a detection miss, a box
mis-localisation, a low score, or a mask-quality miss; an FP is a near miss,
a duplicate, an instance present only in another annotation version, or
background.  The ``oracle`` block reports what each fix would buy in core PQ.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from solarfil.metrics import box_iou, counts_official, greedy_match, iou_rles  # noqa: E402
from solarfil.postprocess import rle_bytes  # noqa: E402

PENALTY_ALPHA = 1.0


def _pq(tp, fp, fn, s, frag=0, merge=0):
    denom = tp + fp + fn
    if not denom:
        return 0.0, 0.0
    core = s / (tp + 0.5 * fp + 0.5 * fn)
    official = max(0.0, core - PENALTY_ALPHA * (frag + merge) / max(1, denom))
    return float(core), float(official)


def _band(x):
    if x < 0.3:
        return "<.3"
    if x < 0.4:
        return ".3-.4"
    if x < 0.5:
        return ".4-.5"
    if x < 0.7:
        return ".5-.7"
    return ">=.7"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--score", type=float, default=0.78)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    data = json.loads(Path(args.dump).read_text())
    images = data["images"]

    fn_bucket, fp_bucket = Counter(), Counter()
    fn_box, fn_raw, fn_final, fn_score = [], [], [], []
    fp_same, fp_other, fp_score = [], [], []
    fn_level = Counter()
    fn_score_by_bucket = defaultdict(list)
    fp_score_by_bucket = defaultdict(list)
    near_miss_pairs = 0
    oracle_post, oracle_low = [], []
    oracle_other_fp = 0

    tp_tot = fp_tot = fn_tot = 0
    s_tot = 0.0
    frag_tot = merge_tot = 0

    for name, im in images.items():
        raw = im["raw"]
        raw_rles = [rle_bytes(r["rle"]) for r in raw]
        raw_boxes = np.asarray([r["box"] for r in raw], np.float32).reshape(-1, 4)
        raw_scores = np.asarray([r["score"] for r in raw], np.float32)
        final = im["final"]
        final_rles = [rle_bytes(r) for r in final]
        n_final = len(final_rles)

        raw_rle_objs = [r["rle"] for r in raw]
        iou_final_raw = (iou_rles(final, raw_rle_objs) if raw
                         else np.zeros((n_final, 0), np.float32))
        final_raw_idx = iou_final_raw.argmax(axis=1) if raw else np.zeros(n_final, int)

        recs = im["records"]
        gt_all = [[rle_bytes(r) for r in rec["gt"]] for rec in recs]
        box_all = [
            np.asarray([[x, y, x + w, y + h] for x, y, w, h in rec["boxes"]],
                       np.float32).reshape(-1, 4)
            for rec in recs
        ]
        iou_final = [iou_rles(final, gt) for gt in gt_all]
        iou_raw = [iou_rles(raw_rle_objs, gt) if raw
                   else np.zeros((0, len(gt)), np.float32) for gt in gt_all]

        iou_other = []
        for ri in range(len(recs)):
            best = np.zeros(n_final, np.float32)
            for rj in range(len(recs)):
                if ri == rj:
                    continue
                if len(gt_all[rj]):
                    best = np.maximum(best, iou_final[rj].max(axis=1))
            iou_other.append(best)

        for ri, rec in enumerate(recs):
            gt = gt_all[ri]
            if not gt:
                continue
            iou = iou_final[ri]
            matched, s = greedy_match(iou, 0.5)
            tp_tot += len(matched)
            s_tot += s
            used_p = {i for i, _ in matched}
            used_g = {j for _, j in matched}
            fp_tot += n_final - len(used_p)
            fn_tot += len(gt) - len(used_g)

            co = counts_official(gt, final_rles)
            frag_tot += co["frag"]
            merge_tot += co["merge"]

            for j in range(len(gt)):
                if j in used_g:
                    continue
                fj = float(iou[:, j].max()) if n_final else 0.0
                fn_final.append(fj)
                fn_level[rec["levels"][j]] += 1
                if raw:
                    bj = float(box_iou(raw_boxes, box_all[ri][j:j + 1]).max())
                    mj = float(iou_raw[ri][:, j].max())
                    mi = int(iou_raw[ri][:, j].argmax())
                    si = float(raw_scores[mi])
                    fn_box.append(bj)
                    fn_raw.append(mj)
                    fn_score.append(si)
                    if bj < 0.3:
                        bucket = "no_box"
                    elif bj < 0.5:
                        bucket = "box_mislocalized"
                    elif mj >= 0.5:
                        bucket = "low_score" if si < args.score else "postprocess_dropped"
                        if si >= args.score:
                            oracle_post.append(mj)
                    elif mj >= 0.3:
                        bucket = "mask_near_miss"
                    else:
                        bucket = "mask_bad"
                    fn_bucket[bucket] += 1
                    fn_score_by_bucket[bucket].append(si)
                    if mj >= 0.5:
                        oracle_low.append(mj)
                else:
                    fn_bucket["no_raw"] += 1

                if 0.3 <= fj < 0.5 and n_final:
                    pi = int(iou[:, j].argmax())
                    if pi not in used_p:
                        near_miss_pairs += 1

            for i in range(n_final):
                if i in used_p:
                    continue
                same = float(iou[i].max()) if len(gt) else 0.0
                other = float(iou_other[ri][i])
                fp_same.append(same)
                fp_other.append(other)
                fp_score.append(float(raw_scores[final_raw_idx[i]]) if raw else 0.0)
                if same >= 0.5:
                    bucket = "duplicate_matched_gt"
                elif same >= 0.3:
                    bucket = "near_miss_same"
                elif other >= 0.5:
                    bucket = "matches_other_version"
                    oracle_other_fp += 1
                elif other >= 0.3:
                    bucket = "near_miss_other"
                else:
                    bucket = "background"
                fp_bucket[bucket] += 1
                fp_score_by_bucket[bucket].append(
                    float(raw_scores[final_raw_idx[i]]) if raw else 0.0)

    core, official = _pq(tp_tot, fp_tot, fn_tot, s_tot, frag_tot, merge_tot)

    def oracle(tp, fp, fn, s):
        return _pq(tp, fp, fn, s, frag_tot, merge_tot)

    n_post = len(oracle_post)
    o_post = oracle(tp_tot + n_post, fp_tot, fn_tot - n_post, s_tot + sum(oracle_post))
    n_low = len(oracle_low)
    o_low = oracle(tp_tot + n_low, fp_tot, fn_tot - n_low, s_tot + sum(oracle_low))
    o_near = oracle(tp_tot + near_miss_pairs, fp_tot - near_miss_pairs,
                    fn_tot - near_miss_pairs, s_tot + 0.5 * near_miss_pairs)
    o_other = oracle(tp_tot, fp_tot - oracle_other_fp, fn_tot, s_tot)

    report = {
        "current": {"tp": tp_tot, "fp": fp_tot, "fn": fn_tot,
                    "s": round(s_tot, 1), "core": round(core, 4),
                    "official": round(official, 4),
                    "frag": frag_tot, "merge": merge_tot},
        "fn_buckets": dict(fn_bucket),
        "fp_buckets": dict(fp_bucket),
        "fn_score_by_bucket": {
            b: {"n": len(v), "median": round(float(np.median(v)), 3),
                "p10": round(float(np.percentile(v, 10)), 3),
                "p90": round(float(np.percentile(v, 90)), 3)}
            for b, v in fn_score_by_bucket.items() if v},
        "fp_score_by_bucket": {
            b: {"n": len(v), "median": round(float(np.median(v)), 3),
                "p10": round(float(np.percentile(v, 10)), 3),
                "p90": round(float(np.percentile(v, 90)), 3)}
            for b, v in fp_score_by_bucket.items() if v},
        "fn_levels": {str(k): v for k, v in sorted(fn_level.items())},
        "fp_scores": {b: int(sum(1 for x in fp_score if _band(x) == b))
                      for b in ("<.3", ".3-.4", ".4-.5", ".5-.7", ">=.7")},
        "fn_best_final_iou": {b: int(sum(1 for x in fn_final if _band(x) == b))
                              for b in ("<.3", ".3-.4", ".4-.5", ".5-.7", ">=.7")},
        "fn_best_raw_iou": {b: int(sum(1 for x in fn_raw if _band(x) == b))
                            for b in ("<.3", ".3-.4", ".4-.5", ".5-.7", ">=.7")},
        "fn_best_box_iou": {b: int(sum(1 for x in fn_box if _band(x) == b))
                            for b in ("<.3", ".3-.4", ".4-.5", ".5-.7", ">=.7")},
        "fp_best_same_iou": {b: int(sum(1 for x in fp_same if _band(x) == b))
                             for b in ("<.3", ".3-.4", ".4-.5", ".5-.7", ">=.7")},
        "fp_best_other_iou": {b: int(sum(1 for x in fp_other if _band(x) == b))
                              for b in ("<.3", ".3-.4", ".4-.5", ".5-.7", ">=.7")},
        "near_miss_pairs": near_miss_pairs,
        "oracle": {
            "postprocess_dropped": {"n": n_post, "core": round(o_post[0], 4)},
            "all_low_score_tp": {"n": n_low, "core": round(o_low[0], 4)},
            "near_miss_to_tp": {"n": near_miss_pairs, "core": round(o_near[0], 4)},
            "drop_other_version_fp": {"n": oracle_other_fp,
                                      "core": round(o_other[0], 4)},
        },
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
