import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scripts.audit_stablehand_exports import audit_json, audit_npz, audit_source


class StableHandAuditTests(unittest.TestCase):
    def test_reports_structure_without_array_or_json_values(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            arr = p / "demo.npz"
            np.savez_compressed(arr, pred_world=np.full((3, 108), 1234567.0))
            obj = p / "metadata.json"
            obj.write_text(json.dumps({"secret_path": "/private/path", "model": {"pose_layout": "unknown"}}))
            src = p / "sample.py"
            src.write_text('pred_world = data["pred_world"]\n')
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                audit_npz(arr)
                audit_json(obj)
                audit_source(src)
            summary = stream.getvalue()
            self.assertIn("shape=(3, 108)", summary)
            self.assertIn("secret_path", summary)
            self.assertNotIn("1234567", summary)
            self.assertNotIn("/private/path", summary)
            self.assertIn("L1:", summary)


if __name__ == "__main__":
    unittest.main()
