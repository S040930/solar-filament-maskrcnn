"""Small unit tests for the RLE, metric, fusion and submission helpers."""
from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from solarfil.fuse import build_items, check_submission, finalize
from solarfil.metrics import counts_official, summarize
from solarfil.postprocess import decode, disjointize, encode, merge_fragments, rle_json


def _rle(mask: np.ndarray) -> dict:
    return encode(mask)


class RleTests(unittest.TestCase):
    def test_roundtrip(self):
        mask = np.zeros((64, 64), np.uint8)
        mask[5:20, 10:30] = 1
        rle = _rle(mask)
        np.testing.assert_array_equal(decode(rle), mask)
        self.assertEqual(rle["counts"], encode(decode(rle))["counts"])

    def test_disjointize(self):
        a = np.zeros((64, 64), np.uint8)
        b = np.zeros((64, 64), np.uint8)
        a[10:30, 10:30] = 1
        b[20:40, 20:40] = 1
        out = [decode(r) for r in disjointize([_rle(a), _rle(b)], 64)]
        self.assertFalse(np.logical_and(out[0], out[1]).any())
        self.assertEqual(sum(int(m.sum()) for m in out),
                         int(np.logical_or(a, b).sum()))

    def test_merge_fragments(self):
        big = np.zeros((64, 64), np.uint8)
        small = np.zeros((64, 64), np.uint8)
        big[10:30, 10:30] = 1
        small[10:13, 31:34] = 1  # 2 px gap, 9 px area
        merged = merge_fragments([_rle(big), _rle(small)], gap=2, size=64)
        self.assertEqual(len(merged), 1)
        self.assertGreaterEqual(int(decode(merged[0]).sum()), int(big.sum()))


class MetricTests(unittest.TestCase):
    def test_perfect_match(self):
        mask = np.zeros((64, 64), np.uint8)
        mask[8:24, 8:24] = 1
        result = counts_official([_rle(mask)], [_rle(mask)])
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 0, 0))
        self.assertAlmostEqual(result["s"], 1.0)
        summary = summarize(result)
        self.assertAlmostEqual(summary["core"], 1.0)
        self.assertAlmostEqual(summary["official"], 1.0)

    def test_empty(self):
        mask = np.zeros((64, 64), np.uint8)
        mask[8:24, 8:24] = 1
        result = counts_official([_rle(mask)], [])
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (0, 0, 1))


class FusionTests(unittest.TestCase):
    def _det(self, score, offset=0):
        mask = np.zeros((128, 128), np.uint8)
        mask[20 + offset:60 + offset, 20 + offset:60 + offset] = 1
        small = np.zeros((256, 256), np.uint8)
        small[40 + offset:120 + offset, 40 + offset:120 + offset] = 1
        return {"score": score, "box": [20 + offset, 20 + offset, 60 + offset, 60 + offset],
                "rle": rle_json(_rle(mask)), "small": rle_json(_rle(small)),
                "area": int(mask.sum())}

    def test_min_tags(self):
        name = "frame.jpeg"
        caches = {
            "v4": {name: {"id": [self._det(0.9)]}},
            "v5": {name: {"id": [self._det(0.9)]}},
        }
        self.assertEqual(len(build_items(caches, name, min_tags=2)), 1)
        only_v4 = {"v4": caches["v4"], "v5": {name: {"id": []}}}
        self.assertEqual(len(build_items(only_v4, name, min_tags=2)), 0)

    def test_finalize_score_and_fallback(self):
        name = "frame.jpeg"
        caches = {
            "v4": {name: {"id": [self._det(0.9)]}},
            "v5": {name: {"id": [self._det(0.9)]}},
        }
        items = build_items(caches, name, min_tags=2)
        self.assertEqual(len(finalize(items, score=0.78, fallback=0.0)), 1)
        self.assertEqual(len(finalize(items, score=0.95, fallback=0.0)), 0)
        self.assertEqual(len(finalize(items, score=0.95, fallback=0.8)), 1)


class SubmissionTests(unittest.TestCase):
    def test_overlap_check(self):
        mask = np.zeros((2048, 2048), np.uint8)
        mask[10:30, 10:30] = 1
        other = np.zeros((2048, 2048), np.uint8)
        other[100:130, 100:130] = 1
        counts = encode(mask)["counts"].decode("ascii")
        other_counts = encode(other)["counts"].decode("ascii")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sub.csv"
            with path.open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["filament_id", "segmentation_rle"])
                w.writerow(["a_1", counts])
                w.writerow(["b_1", other_counts])
            self.assertEqual(check_submission(path), (2, 2, 0))
            with path.open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["filament_id", "segmentation_rle"])
                w.writerow(["a_1", counts])
                w.writerow(["a_2", counts])
            self.assertGreater(check_submission(path)[2], 0)


if __name__ == "__main__":
    unittest.main()
