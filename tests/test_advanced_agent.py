import json
import tempfile
import unittest
from pathlib import Path

try:
    import qdrant_client
    import langgraph
    import fastapi
    import httpx
    import PIL
    ADVANCED = True
except ImportError:
    ADVANCED = False


@unittest.skipUnless(ADVANCED, "install requirements-advanced.txt")
class AdvancedTests(unittest.TestCase):
    def test_hybrid_index(self):
        from advanced_rag import HybridIndex
        # Deterministic fake embeddings exercise Qdrant, not semantic model quality.
        def encode(texts):
            return [[1.0, float("Lego" in t), float("手腕" in t)] for t in texts]
        hits = HybridIndex(encode).search("Lego 手腕")
        self.assertEqual(len(hits), 4)
        self.assertEqual(len({h["source"] for h in hits}), 4)
        self.assertTrue(all("rrf_score" in h for h in hits))

    def test_graph_tool_feedback(self):
        from graph_agent import run_graph
        def chat(messages, tools):
            if messages[-1]["role"] == "user":
                return {"content": None, "tool_calls": [{"id": "test", "type": "function",
                    "function": {"name": "search_experiment_docs",
                                 "arguments": json.dumps({"query": "手腕偏移"})}}]}
            self.assertTrue(json.loads(messages[-1]["content"])["hits"])
            return {"content": "mock answer"}
        result = run_graph("手腕偏移", chat=chat)
        self.assertEqual(result["rounds"], 2)
        self.assertTrue(result["evidence"])

    def test_graph_limit(self):
        from graph_agent import run_graph
        def chat(messages, tools):
            return {"tool_calls": [{"id": "t", "type": "function",
                "function": {"name": "search_experiment_docs", "arguments": '{"query":"Lego"}'}}]}
        with self.assertRaisesRegex(RuntimeError, "round limit"):
            run_graph("Lego", chat=chat, max_rounds=2)

    def test_api(self):
        from fastapi.testclient import TestClient
        from service_api import app
        client = TestClient(app)
        self.assertEqual(client.get("/health").status_code, 200)
        self.assertEqual(client.get("/experiments").json()["experiments"][0]["frames"], 288)
        self.assertTrue(client.post("/retrieve", json={"query": "手腕偏移"}).json()["hits"])
        self.assertEqual(client.get("/reports/not-found").status_code, 404)
        self.assertEqual(client.post("/retrieve", json={"query": ""}).status_code, 422)

    def test_multimodal_registry_and_graph(self):
        from multimodal_agent import MultimodalTools, VISION_TOOLS, VISION_SYSTEM, EXPERIMENTS
        from graph_agent import run_graph
        import numpy as np
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clip = root / "private_data" / EXPERIMENTS["lid"]
            (clip / "case_study").mkdir(parents=True)
            (clip / "case_study" / "rgb_pose_comparison.mp4").touch()
            a = np.zeros((12, 2, 16, 3))
            b = a.copy()
            b[5:, 0, :, 0] = 0.2
            valid = np.ones((12, 2), dtype=bool)
            np.savez(clip / "decoded_16joints.npz", pred_joints16=a, proposal_joints16=b,
                     pred_valid=valid, proposal_valid=valid,
                     timestamp_sec=np.arange(12)/30, metric_scale_verified=False)
            with self.assertRaises(ValueError):
                MultimodalTools("lid", "test", root=root)
            calls = []
            def extract(video, frame, output):
                self.assertTrue(video.is_relative_to(clip))
                paths = [output / "rgb.png", output / "pose.png"]
                for path in paths:
                    Image.new("RGB", (8, 8)).save(path)
                return paths
            def review(question, rgb, pose, decoded, consent=False):
                self.assertTrue(consent and rgb.is_file() and pose.is_file())
                calls.append(question)
                return {"answer": "mock review"}
            registry = MultimodalTools("lid", "test", root=root, consent=True,
                                       extract=extract, review=review)
            candidates = registry.execute("select_candidate_frames", {})["review_candidates"]
            self.assertTrue(candidates)
            cid = candidates[0]["case_id"]
            with self.assertRaises(ValueError):
                registry.execute("analyze_multimodal", {"case_id": "../../secret"})
            def chat(messages, tools):
                self.assertTrue(any(t["function"]["name"] == "analyze_multimodal" for t in tools))
                if messages[-1]["role"] == "user":
                    return {"tool_calls": [{"id": "v", "type": "function",
                        "function": {"name": "analyze_multimodal", "arguments": json.dumps({"case_id": cid})}}]}
                return {"content": "mock final"}
            result = run_graph("test", chat=chat, registry=registry, tool_defs=VISION_TOOLS, system=VISION_SYSTEM)
            self.assertEqual(result["evidence"][0]["answer"], "mock review")
            self.assertEqual(result["evidence"][0]["alignment"], "same_preview_frame_not_independently_verified")
            registry.execute("analyze_multimodal", {"case_id": cid})
            self.assertEqual(len(calls), 1)

    def test_vision_message_and_consent(self):
        from PIL import Image
        from vision_review import vision_review
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic.png"
            Image.new("RGB", (8, 8)).save(path)
            with self.assertRaises(ValueError):
                vision_review("test", path, path)
            def chat(messages):
                images = [p for p in messages[-1]["content"] if p["type"] == "image_url"]
                self.assertEqual(len(images), 2)
                self.assertTrue(images[0]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
                return "mock visual review"
            result = vision_review("Lego", path, path, consent=True, chat=chat)
            self.assertFalse(result["ground_truth_used"])


if __name__ == "__main__":
    unittest.main()
