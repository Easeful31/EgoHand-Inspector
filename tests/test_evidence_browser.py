import unittest
try:
    from fastapi.testclient import TestClient
    from service_api import app
except ImportError:
    TestClient = None


@unittest.skipIf(TestClient is None, "install requirements-advanced.txt")
class EvidenceBrowserTests(unittest.TestCase):
    def test_assets(self):
        client = TestClient(app)
        page = client.get("/review/")
        self.assertEqual(page.status_code, 200)
        self.assertIn('id="search"', page.text)
        for name in ("app.js", "report.mjs", "style.css"):
            self.assertEqual(client.get("/review/" + name).status_code, 200)

    def test_retrieval(self):
        client = TestClient(app)
        data = client.post("/retrieve", json={"query": "Lego 手腕偏移"}).json()
        self.assertEqual(data["mode"], "lexical")
        self.assertTrue(data["hits"])


if __name__ == "__main__":
    unittest.main()
