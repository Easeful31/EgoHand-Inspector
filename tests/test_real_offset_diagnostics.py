import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.diagnose_real_offsets import analyze, write


class RealOffsetDiagnosticsTests(unittest.TestCase):
    def fixtures(self, root):
        p = np.zeros((6, 2, 16, 3), np.float32)
        b = p.copy()
        p[:, 0, :, 0] = .4
        p[:, 1, :, 1] = .2
        p[5, 1, :, 1] = .3
        pv = np.ones((6, 2), bool)
        bv = np.ones((6, 2), bool)
        pv[2, 0] = False
        decoded = root / "decoded.npz"
        saved = root / "saved.npz"
        np.savez_compressed(decoded, pred_joints16=p, proposal_joints16=b,
                            pred_valid=pv, proposal_valid=bv,
                            timestamp_sec=[0, .02, .04, .07, .1, .14],
                            metric_scale_verified=False)
        np.savez_compressed(saved, joints=p, valid_fk=np.ones((6, 2), bool))
        return decoded, saved

    def test_translation_offset_and_saved_joint_consistency(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            decoded, saved = self.fixtures(root)
            summary, rows = analyze(decoded, saved)
            left, right = summary["hands"]["left"], summary["hands"]["right"]
            self.assertFalse(summary["ground_truth_used"])
            self.assertEqual(summary["coordinate_units"], "UNVERIFIED_RAW_COORDINATES")
            self.assertEqual(left["matched_valid_frames"], 5)
            self.assertAlmostEqual(left["mean_wrist_offset_norm_raw"], .4, places=6)
            self.assertAlmostEqual(left["wrist_delta_residual_after_mean_offset_raw"]["mean"], 0, places=6)
            self.assertGreater(right["wrist_delta_residual_after_mean_offset_raw"]["max"], 0)
            self.assertEqual(len(rows), 12)
            self.assertAlmostEqual(left["saved_joints16_consistency"]["difference_to_decoded_pred_raw"]["mean"], 0)
            write(summary, rows, root / "diagnostics")
            self.assertTrue((root / "diagnostics" / "REPORT.md").exists())
            self.assertTrue((root / "diagnostics" / "offset_diagnostics.png").exists())

    def test_rejects_nonmonotonic_timestamps(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            decoded, _ = self.fixtures(root)
            with np.load(decoded) as z:
                fields = {k: z[k] for k in z.files}
            fields["timestamp_sec"] = [0, .02, .02, .07, .1, .14]
            np.savez_compressed(decoded, **fields)
            with self.assertRaises(ValueError):
                analyze(decoded)

    def test_no_gt_or_hands_file_required(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            decoded, _ = self.fixtures(root)
            summary, _ = analyze(decoded)
            self.assertNotIn("saved_joints16_consistency", summary["hands"]["left"])


if __name__ == "__main__":
    unittest.main()
