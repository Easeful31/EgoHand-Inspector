import tempfile
import unittest
from pathlib import Path

import numpy as np
from scripts.inspect_stablehand_states import compare_states, save_results


class RealStateInspectionTests(unittest.TestCase):
    def test_two_hands_translation_ranges_and_confidence(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "test.npz"
            baseline = np.zeros((4, 108), np.float32)
            predicted = baseline.copy()
            predicted[:, 51:54] = [0.03, 0.04, 0]
            predicted[:, 105:108] = [0, 0, 0.02]
            confidence = np.ones((4, 2), np.float32)
            np.savez_compressed(p, pred_world=predicted, proposal=baseline, proposal_conf=confidence)
            summary, rows = compare_states(p)
            self.assertEqual(summary["frames"], 4)
            self.assertAlmostEqual(summary["hands"]["left"]["mean_translation_delta_raw_units"], 0.05, places=6)
            self.assertAlmostEqual(summary["hands"]["right"]["mean_translation_delta_raw_units"], 0.02, places=6)
            self.assertEqual(summary["ground_truth_used"], False)
            self.assertEqual(len(rows), 8)
            save_results(summary, rows, Path(d) / "report")
            self.assertTrue((Path(d) / "report" / "summary.json").exists())

    def test_rejects_mismatched_layout(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.npz"
            np.savez_compressed(p, pred_world=np.zeros((2, 108)), proposal=np.zeros((2, 107)))
            with self.assertRaises(ValueError):
                compare_states(p)

    def test_nonfinite_frames_are_not_included(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "badframe.npz"
            x = np.zeros((3, 108))
            y = x.copy()
            x[1, 51] = np.nan
            np.savez_compressed(p, pred_world=x, proposal=y)
            summary, rows = compare_states(p)
            self.assertEqual(summary["hands"]["left"]["finite_state_frames"], 2)
            self.assertEqual(summary["hands"]["right"]["finite_state_frames"], 3)
            self.assertEqual(rows[1]["state_delta_norm_raw_units"], "")


if __name__ == "__main__":
    unittest.main()
