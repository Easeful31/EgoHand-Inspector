import tempfile
import unittest
from pathlib import Path
import numpy as np
from inspector import load_sequence, evaluate


class InspectorTests(unittest.TestCase):
    def make_seq(self, shift=0, missing=False):
        t = np.arange(10, dtype=float) * .05
        j = np.zeros((10, 2, 21, 3), float)
        j[:, :, :, 0] += shift
        v = np.ones((10, 2), bool)
        if missing:
            v[3, 0] = False
        return {"joints": j, "ts": t, "valid": v, "synthetic_demo": True}

    def test_error_units_and_matched_comparison(self):
        gt = self.make_seq()
        p = self.make_seq(.01, missing=True)
        b = self.make_seq(.02)
        summary, rows, flags = evaluate(p, gt, b)
        left = summary["hands"]["left"]
        self.assertEqual(left["matched_evaluated_frames"], 9)
        self.assertAlmostEqual(left["pred_matched_mpjpe_mm"], 10.0)
        self.assertAlmostEqual(left["baseline_matched_mpjpe_mm"], 20.0)
        self.assertEqual(left["root_relative_mpjpe_mm"], 0)
        self.assertEqual(len(rows), 20)
        self.assertEqual(len(flags), 1)

    def test_mismatched_timestamps_rejected(self):
        p = self.make_seq()
        gt = self.make_seq()
        gt["ts"][5] += .001
        with self.assertRaises(ValueError):
            evaluate(p, gt)

    def test_loader_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.npz"
            np.savez(path, joints_world=np.zeros((10, 21, 3)), timestamp_sec=np.arange(10))
            with self.assertRaises(ValueError):
                load_sequence(path)


if __name__ == "__main__":
    unittest.main()
