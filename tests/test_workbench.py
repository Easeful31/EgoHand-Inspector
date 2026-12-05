import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from workbench_core import analyze_question, clip_artifact


class WorkbenchTests(unittest.TestCase):
    def test_offline_public(self):
        result = analyze_question("手腕偏移 Lego", "offline")
        self.assertTrue(result["evidence"])
        self.assertEqual(result["tool_trace"], [])

    def test_private_disabled(self):
        with patch.dict(os.environ, {"EGOHAND_ENABLE_PRIVATE_WORKBENCH": "0"}):
            with self.assertRaises(ValueError):
                clip_artifact("lid", "decoded_16joints.npz")
            with self.assertRaises(ValueError):
                analyze_question("检查候选", "vision", "lid", consent=True)

    def test_private_no_path_injection(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"EGOHAND_ENABLE_PRIVATE_WORKBENCH": "1"}):
            root = Path(tmp)
            clip = root / "private_data/egodex_add_remove_lid_v1_full_pipeline"
            clip.mkdir(parents=True)
            npz = clip / "decoded_16joints.npz"
            npz.touch()
            self.assertEqual(clip_artifact("lid", "decoded_16joints.npz", root), npz)
            with self.assertRaises(ValueError):
                clip_artifact("lid", "../../secret", root)
            with self.assertRaises(ValueError):
                clip_artifact("../other", "decoded_16joints.npz", root)
            with self.assertRaises(ValueError):
                analyze_question("检查候选", "vision", "lid", consent=False)


if __name__ == "__main__":
    unittest.main()
