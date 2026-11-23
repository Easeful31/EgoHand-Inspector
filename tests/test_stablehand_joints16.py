import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.inspect_stablehand_joints16 import inspect, save


class Joint16InspectionTests(unittest.TestCase):
    def fixtures(self, path):
        T = 5
        j = np.zeros((T, 2, 16, 3), np.float32)
        j[:, 0, :, 0] = np.arange(T)[:, None] * .1
        j[:, 1, :, 0] = np.arange(T)[:, None] * .2
        valid = np.ones((T, 2), np.uint8)
        valid[2, 0] = 0
        hands = path / "hands.npz"
        frontend = path / "frontend.npz"
        manifest = path / "run_manifest.json"
        np.savez_compressed(hands, joints=j, valid_fk=valid, wilor_conf=np.ones((T, 2)))
        np.savez_compressed(frontend, timestamps_ms=np.arange(T) * 100.0, fps=10.0)
        manifest.write_text(json.dumps({"gt_used": False, "metric_scale_verified": False}), encoding="utf-8")
        return hands, frontend, manifest

    def test_raw_joint16_diagnostics_are_not_metric(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            args = self.fixtures(root)
            summary, rows = inspect(*args)
            self.assertEqual(summary["joint_count"], 16)
            self.assertEqual(summary["coordinate_units"], "UNVERIFIED_RAW_COORDINATES")
            self.assertEqual(summary["metric_scale_verified_in_manifest"], False)
            self.assertEqual(summary["hands"]["left"]["usable_joint_frames"], 4)
            self.assertEqual(summary["hands"]["left"]["raw_wrist_step_distance"]["count"], 2)
            self.assertAlmostEqual(summary["hands"]["right"]["raw_wrist_step_distance"]["mean"], .2, places=5)
            self.assertEqual(len(rows), 10)
            save(summary, rows, root / "report")
            self.assertTrue((root / "report" / "per_frame.csv").exists())

    def test_rejects_bad_timestamps(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            args = self.fixtures(root)
            np.savez_compressed(args[1], timestamps_ms=[0, 100, 100, 300, 400])
            with self.assertRaises(ValueError):
                inspect(*args)

    def test_invalid_joints_excluded(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            args = self.fixtures(root)
            with np.load(args[0]) as f:
                joints = f["joints"].copy()
                valid = f["valid_fk"].copy()
                conf = f["wilor_conf"].copy()
            joints[3, 1, 0, :] = np.nan
            np.savez_compressed(args[0], joints=joints, valid_fk=valid, wilor_conf=conf)
            summary, _ = inspect(*args)
            self.assertEqual(summary["hands"]["right"]["usable_joint_frames"], 4)
            self.assertEqual(summary["hands"]["right"]["raw_wrist_step_distance"]["count"], 2)


if __name__ == "__main__":
    unittest.main()
