import json
import tempfile
import unittest
from pathlib import Path

from scripts.complete_project import discover, make_report


class CompleteProjectTests(unittest.TestCase):
    def test_discovery_skips_missing_inputs_and_gt_using_runs(self):
        with tempfile.TemporaryDirectory() as td:
            outputs = Path(td)
            a = outputs / "good"
            a.mkdir()
            for name in ("stablehand_experimental.npz", "wilor_frontend.npz", "hands_world.npz"):
                (a / name).touch()
            (a / "run_manifest.json").write_text(json.dumps({"gt_used": False}), encoding="utf-8")
            b = outputs / "missing"
            b.mkdir()
            (b / "stablehand_experimental.npz").touch()
            c = outputs / "gt_used"
            c.mkdir()
            for name in ("stablehand_experimental.npz", "wilor_frontend.npz", "hands_world.npz"):
                (c / name).touch()
            (c / "run_manifest.json").write_text(json.dumps({"gt_used": True}), encoding="utf-8")
            found, skipped = discover(outputs)
            self.assertEqual(found, ["good"])
            self.assertEqual(len(skipped), 2)
            self.assertTrue(any("GT" in reason for _, reason in skipped))

    def test_report_is_clear_without_any_usable_clip(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            result = make_report(root, [], [("x", "缺少输入")], 0)
            self.assertEqual(result["processable_clips"], 0)
            self.assertTrue((root / "INDEX.json").exists())
            self.assertIn("缺少输入", (root / "INDEX.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
