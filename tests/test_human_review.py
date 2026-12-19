import unittest
from collections import Counter

from evaluation.human_review import BASE, GRAPH, OUT, WORK, FOLDER, decode, mcnemar, read, summarize


class HumanReviewTests(unittest.TestCase):
    def test_blind_keys_and_totals(self):
        wrong = read(FOLDER/"wrong_ids.json")
        rows = []
        for split,folder,counts in (("original",OUT,(14,17)),("holdout",WORK,(15,18))):
            subset = decode(folder,split,wrong[split])
            right = Counter(r["side"] for r in subset if r["human"])
            self.assertEqual((right["A"],right["B"]),counts)
            self.assertTrue(any(r["side"]=="A" and r["system"]==GRAPH for r in subset))
            self.assertTrue(any(r["side"]=="A" and r["system"]==BASE for r in subset))
            result = summarize(subset)
            self.assertEqual(len(result["graph_only"]),5)
            self.assertEqual(len(result["rag_only"]),2)
            rows.extend(subset)
        combined = summarize(rows)
        self.assertEqual(combined["systems"][BASE]["human"],29)
        self.assertEqual(combined["systems"][GRAPH]["human"],35)
        self.assertEqual(combined["agreement"]["same"],93)
        self.assertAlmostEqual(combined["agreement"]["kappa"],.8413417951042611)
        self.assertEqual(combined["sensitivity_ge_half"]["same"],92)
        self.assertAlmostEqual(combined["p_exact"],.1795654296875)

    def test_bad_ids_and_missing_pairs(self):
        for ids in (["Q049","Q049"], ["H001"]):
            with self.assertRaises(ValueError):
                decode(OUT,"original",dict(A=ids,B=[]))
        with self.assertRaises(ValueError):
            summarize([dict(id="x",system=BASE,human=1)])

    def test_exact(self):
        self.assertEqual(mcnemar(0,0),1)
        self.assertEqual(mcnemar(5,0),.0625)
        self.assertEqual(mcnemar(0,5),.0625)
