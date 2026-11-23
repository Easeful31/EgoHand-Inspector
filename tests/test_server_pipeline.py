import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.run_server_pipeline import save_status, select_python


class ServerPipelineEnvironmentTests(unittest.TestCase):
    def test_explicit_missing_python_is_reported(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            selected, failures = select_python(root / "missing-python", root, root)
            self.assertIsNone(selected)
            self.assertIn("不存在", failures[0])

    def test_explicit_python_uses_probe(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake = root / "python"
            fake.write_text("fake", encoding="utf-8")
            with patch("scripts.run_server_pipeline.probe_python", return_value=(True, "")) as probe:
                selected, failures = select_python(fake, root, root)
            self.assertEqual(selected, fake)
            self.assertFalse(failures)
            probe.assert_called_once()

    def test_no_hardcoded_stablehand_core_is_required(self):
        with patch("scripts.run_server_pipeline.discover_pythons", return_value=[Path(sys.executable)]), \
             patch("scripts.run_server_pipeline.probe_python", return_value=(True, "")):
            selected, failures = select_python(None, Path("/tmp"), Path("/tmp"))
            self.assertEqual(selected, Path(sys.executable))
            self.assertEqual(failures, [])

    def test_partial_status_is_not_marked_complete(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            save_status(root, "PARTIAL_ENVIRONMENT_NOT_FOUND", "缺少可用环境", ["env1: import failed"])
            result = json.loads((root / "RUN_STATUS.json").read_text(encoding="utf-8"))
            self.assertEqual(result["stage"], "PARTIAL_ENVIRONMENT_NOT_FOUND")
            self.assertFalse(result["ground_truth_used"])
            self.assertIn("env1", (root / "RUN_STATUS.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
