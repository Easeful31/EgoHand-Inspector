import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from scripts.export_demo_bundle import build_bundle


class DemoBundleTests(unittest.TestCase):
    def fixture(self, root):
        summary = root / "PROJECT_SUMMARY"
        summary.mkdir()
        (summary / "INDEX.json").write_text(json.dumps({"results": [
            {"clip": "unseen_video_v12", "return_code": 0, "status": "COMPLETED"},
            {"clip": "skipped", "return_code": 1, "status": "FAILED"}
        ]}), encoding="utf-8")
        clip = root / "unseen_video_v12_full_pipeline"
        comp = clip / "comparison"
        comp.mkdir(parents=True)
        (comp / "summary.json").write_text(json.dumps({
            "frames": 5, "timestamp_span_sec": .1333,
            "hands": {"left": {"matched_valid_frames": 4},
                      "right": {"matched_valid_frames": 5}}
        }), encoding="utf-8")
        (comp / "joint_disagreement.png").write_bytes(b"fixture")
        case = clip / "case_study"
        case.mkdir()
        (case / "review_cases.json").write_text(json.dumps({
            "summary": {"frames": 5, "pose_video": "已生成", "rgb_pose_video": "已生成"},
            "cases": [{"preview_file": "C01_frame_0001.png", "hand": "left",
                       "frame": 1, "time_sec": .0333, "selection_rule": "手腕偏移"}],
        }), encoding="utf-8")
        for name in ("C01_frame_0001.png", "pose_comparison.mp4", "rgb_pose_comparison.mp4"):
            (case / name).write_bytes(b"fixture")
        return root / "demo.zip"

    def test_export_defaults_to_pose_only(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            output = self.fixture(root)
            build_bundle(root, output)
            with zipfile.ZipFile(output) as z:
                paths = z.namelist()
                self.assertTrue(any(x.endswith("/pose_comparison.mp4") for x in paths))
                self.assertFalse(any(x.endswith("/rgb_pose_comparison.mp4") for x in paths))
                self.assertFalse(any("skipped" in x for x in paths))
                page = z.read("EgoHand-Inspector-Demo/index.html").decode()
                self.assertIn("4/5", page)
                self.assertIn("候选帧", page)

    def test_rgb_is_explicit_opt_in(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            output = self.fixture(root)
            build_bundle(root, output, include_rgb=True)
            with zipfile.ZipFile(output) as z:
                self.assertTrue(any(x.endswith("/rgb_pose_comparison.mp4") for x in z.namelist()))
                page = z.read("EgoHand-Inspector-Demo/index.html").decode()
                self.assertIn("逐帧同步待确认", page)


if __name__ == "__main__":
    unittest.main()
