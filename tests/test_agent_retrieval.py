import unittest
from evaluate_agent_retrieval import evaluate

class RetrievalRegression(unittest.TestCase):
    def test_known_public_evidence(self):
        result = evaluate()
        self.assertEqual(result["hits"], result["total"], result)

if __name__ == "__main__":
    unittest.main()
