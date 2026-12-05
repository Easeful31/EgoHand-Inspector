import json
import tempfile
import unittest
from pathlib import Path

from inspection_agent import InspectionTools, retrieve, run_agent, document_chunks, add_evidence


def call(name, args, ident="1"):
    return {"role": "assistant", "content": None, "tool_calls": [
        {"id": ident, "type": "function", "function": {
            "name": name, "arguments": json.dumps(args)}}]}


class AgentTests(unittest.TestCase):
    def test_public_retrieval(self):
        hits = retrieve("手腕偏移 Lego")
        self.assertTrue(hits)
        self.assertTrue(all(":L" in h["source"] for h in hits))
        self.assertTrue(any("手腕" in h["text"] for h in hits))

    def test_table_and_alias_preserved(self):
        chunks = list(document_chunks())
        matching = [c for c in chunks if c["source"].startswith("EXPERIMENTS.md:")
                    and "0.429586" in c["text"]]
        self.assertTrue(matching)
        for c in matching:
            self.assertIn("0.045383", c["text"])
            self.assertIn("手腕差异均值", c["text"])
            self.assertIn("Lego", c["text"])

    def test_evidence_dedup_by_source(self):
        evidence = []
        add_evidence(evidence, {"source": "x:L1-L2", "text": "example", "rrf_score": 0.01})
        add_evidence(evidence, {"source": "x:L1-L2", "text": "example", "rrf_score": 0.03})
        self.assertEqual(len(evidence), 1)
        self.assertEqual(evidence[0]["rrf_score"], 0.03)

    def test_tool_round_trip(self):
        seen = []
        def fake_chat(messages, tools):
            seen.append(len(messages))
            if len(seen) == 1:
                return call("search_experiment_docs", {"query": "手腕偏移"})
            self.assertEqual(messages[-1]["role"], "tool")
            self.assertTrue(json.loads(messages[-1]["content"])["hits"])
            return {"role": "assistant", "content": "模拟回答"}
        result = run_agent("请分析手腕偏移", fake_chat, InspectionTools())
        self.assertEqual(result["answer"], "模拟回答")
        self.assertEqual(result["evidence_status"], "retrieved")
        self.assertTrue(result["evidence"])
        self.assertEqual(result["tool_trace"], [{"tool": "search_experiment_docs", "ok": True}])

    def test_invalid_tool(self):
        def fake_chat(messages, tools):
            if messages[-1]["role"] == "user":
                return call("unknown", {})
            self.assertIn("error", json.loads(messages[-1]["content"]))
            return {"content": "无法执行"}
        result = run_agent("测试", fake_chat, InspectionTools())
        self.assertFalse(result["tool_trace"][0]["ok"])
        self.assertEqual(result["evidence_status"], "no_successful_evidence")

    def test_local_disabled_and_path_injection(self):
        registry = InspectionTools()
        self.assertIn("error", registry.execute("inspect_local_clip", {}))
        with self.assertRaises(ValueError):
            registry.execute("inspect_local_clip", {"path": "/etc/passwd"})

    def test_round_limit(self):
        with self.assertRaisesRegex(RuntimeError, "round limit"):
            run_agent("测试", lambda m,t: call("search_experiment_docs", {"query":"Lego"}),
                      InspectionTools(), max_rounds=2)

    def test_local_synthetic_clip(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic.npz"
            p = np.zeros((12,2,16,3))
            b = p.copy()
            b[:,:,:,0] = 0.1
            valid = np.ones((12,2), dtype=bool)
            np.savez(path, pred_joints16=p, proposal_joints16=b,
                     pred_valid=valid, proposal_valid=valid,
                     timestamp_sec=np.arange(12)/30, metric_scale_verified=False)
            result = InspectionTools(path).execute("inspect_local_clip", {})
            self.assertEqual(result["summary"]["frames"], 12)
            self.assertFalse(result["summary"]["ground_truth_used"])
            self.assertAlmostEqual(result["summary"]["hands"]["left"]["wrist_disagreement_norm_raw"]["mean"], 0.1)
            json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
