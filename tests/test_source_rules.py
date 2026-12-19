import unittest

from evaluation.source_rules import mine, recommend, metrics


class RuleTests(unittest.TestCase):
    def test_denominators_and_direction(self):
        data = mine([["a","a","b"],["a","b"],["a"],["c"],["d"]],2,.8)
        self.assertEqual(data["pairs"],1)
        rule, = data["rules"]
        self.assertEqual((rule["source"],rule["target"]),("b","a"))
        self.assertEqual(rule["count"],2)
        self.assertEqual(rule["support"],.4)
        self.assertEqual(rule["confidence"],1)
        self.assertAlmostEqual(rule["lift"],5/3)

    def test_independent_pair(self):
        self.assertFalse(mine([["a","b"],["a"],["b"],["c"]],1)["rules"])

    def test_exclusion_and_fallback(self):
        index = {"a":[dict(target=t,confidence=.6,lift=3) for t in ("b","c")]}
        ranked, reasons = recommend(["a","a","b"],index,["c","d"])
        self.assertEqual(ranked,["c","d"])
        self.assertEqual(reasons,{"c":["a"]})
        self.assertEqual(recommend(["z"],index,["x","y"]),(["x","y"],{}))

    def test_ranking(self):
        first = metrics(["a","b"],["a"])
        second = metrics(["b","a"],["a"])
        self.assertEqual(first,dict(precision=.5, recall=1, hit=1, ndcg=1))
        self.assertAlmostEqual(second["ndcg"],.63092975)
        self.assertEqual(metrics([],["a"])["hit"],0)
