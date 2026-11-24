import json
import tempfile
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.build_case_study import build, load_decoded, pick_cases, select_rgb, _render_mp4, find_ffmpeg


class CaseStudyTests(unittest.TestCase):
    def make_data(self, root):
        T = 60
        pred = np.zeros((T, 2, 16, 3), np.float32)
        proposal = np.zeros_like(pred)
        pred[:, 0, :, 0] = .1
        pred[10:, 0, :, 0] += .4
        pred[40:, 0, :, 0] -= .3
        pred[25:, 1, :, 1] = .25
        pred[48, 0, 5, 2] += .3
        path = root / "decoded.npz"
        np.savez_compressed(
            path, pred_joints16=pred, proposal_joints16=proposal,
            pred_valid=np.ones((T, 2), bool), proposal_valid=np.ones((T, 2), bool),
            timestamp_sec=np.arange(T) / 30.0, timestamp_origin_ms=0.0,
            metric_scale_verified=False,
        )
        return path

    def test_review_cases_are_candidates_not_gt_results(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data = load_decoded(self.make_data(root))
            cases = pick_cases(data)
            self.assertGreaterEqual(len(cases), 2)
            self.assertLessEqual(len(cases), 3)
            self.assertTrue(all(x["review_status"] == "待人工复核" for x in cases))
            self.assertTrue(all(x["conclusion"] is None for x in cases))
            self.assertTrue(all(0 <= x["frame"] < 60 for x in cases))

    def test_build_writes_stills_csv_and_report_without_gt(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            decoded = self.make_data(root)
            (root / "inputs").mkdir()
            out = root / "review"
            summary, cases = build(decoded, root / "inputs", out, skip_video=True)
            self.assertFalse(summary["gt_used"])
            self.assertFalse(summary["metric_scale_verified"])
            self.assertEqual(summary["candidate_count"], len(cases))
            self.assertTrue((out / "CASE_STUDY.md").is_file())
            self.assertTrue((out / "review_cases.json").is_file())
            self.assertTrue((out / "review_cases.csv").is_file())
            self.assertTrue((out / cases[0]["preview_file"]).is_file())
            self.assertIn("未生成", summary["rgb_pose_video"])
            self.assertNotIn("MPJPE：", (out / "CASE_STUDY.md").read_text(encoding="utf-8"))

    def test_accepts_first_consecutive_frames_of_longer_source_with_container_timestamps(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data = load_decoded(self.make_data(root))
            source = root / "original.mp4"
            source.write_bytes(b"test-video-placeholder")
            (root / "input_metadata.json").write_text(
                json.dumps({"timestamp_source": "container"}), encoding="utf-8")
            with patch("scripts.build_case_study._probe_video",
                       return_value=({"frames": 1800, "fps": 30.0}, None)):
                result, reason = select_rgb(data, root, requested=source)
            self.assertEqual(result, source)
            self.assertIn("开头连续", reason)

    def test_real_mp4_writer_with_tiny_pose_sequence(self):
        if find_ffmpeg() is None:
            self.skipTest("ffmpeg backend not installed")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pred = np.zeros((5, 2, 16, 3), np.float32)
            baseline = pred.copy()
            pred[:, :, :, 0] = np.arange(5)[:, None, None] * .01
            decoded = root / "mini.npz"
            np.savez_compressed(
                decoded, pred_joints16=pred, proposal_joints16=baseline,
                pred_valid=np.ones((5, 2), bool), proposal_valid=np.ones((5, 2), bool),
                timestamp_sec=np.arange(5) / 30., timestamp_origin_ms=0.,
                metric_scale_verified=False,
            )
            mp4 = root / "preview.mp4"
            status = _render_mp4(load_decoded(decoded), mp4)
            self.assertTrue(status.startswith("已生成"), status)
            self.assertGreater(mp4.stat().st_size, 1024)

    def test_rejects_wrong_video_frame_count_even_if_video_exists(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data = load_decoded(self.make_data(root))
            path = root / "video.mp4"
            path.write_bytes(b"not a real video but probe is mocked")
            with patch("scripts.build_case_study._probe_video",
                       return_value=({"frames": 1800, "fps": 30.0}, None)):
                result, reason = select_rgb(data, root, requested=path)
            self.assertIsNone(result)
            self.assertIn("拒绝自动配对", reason)


if __name__ == "__main__":
    unittest.main()
