import unittest

from evaluate_retrieval_strategies import evaluate, score_ranking


class RetrievalBenchmarkTests(unittest.TestCase):
    def test_metric_definitions(self):
        result = score_ranking(["x", "b", "b", "c"], [{"a", "b"}, {"c"}], 2)
        self.assertEqual(result["hit"], 1)
        self.assertAlmostEqual(result["recall"], 1/3)
        self.assertEqual(result["reciprocal_rank"], 0.5)
        self.assertEqual(result["evidence_group_recall"], 0.5)

    def test_all_gold_groups_match_current_corpus(self):
        report = evaluate(4, lexical_only=True)
        self.assertEqual(report["query_count"], 15)
        self.assertEqual(len(report["results"]["lexical"]["cases"]), 15)
        for key, value in report["results"]["lexical"].items():
            if key != "cases":
                self.assertTrue(0 <= value <= 1)


if __name__ == "__main__":
    unittest.main()
