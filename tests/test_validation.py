import json
import unittest

from evaluation.mining import BASE, GRAPH, route
from evaluation.retrieval_control import ROOT, OUT
from evaluation.validation import agreement, compare, reviews, routing, controlled


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(system=m, id=q, question=text, accuracy=score,
                          category="test", ground_truth="a", answer="b", contexts=[], evidences=[])
                     for q, text in [("A","Tại sao?"), ("B","Ai?")]
                     for m,score in [(BASE,0), (GRAPH,1)]]

    def test_agreement(self):
        self.assertEqual(agreement([(0,0),(.5,.5),(1,1)])["quadratic_kappa"], 1)
        self.assertEqual(agreement([(0,1),(1,0)])["quadratic_kappa"], -1)
        self.assertIsNone(agreement([(1,1)])["quadratic_kappa"])
        self.assertEqual(compare(self.rows, self.rows[::-1])["all"]["exact"], 4)
        with self.assertRaises(ValueError):
            compare(self.rows, [dict(r,answer="changed") for r in self.rows])

    def test_routing(self):
        result = routing(self.rows)
        self.assertEqual(result["graph_queries"], 1)
        self.assertEqual(result["adaptive_minus"][BASE]["delta"], .5)
        self.assertEqual(result["adaptive_minus"][GRAPH]["delta"], -.5)
        with self.assertRaises(ValueError):
            routing(self.rows[:-1])

    def test_controlled(self):
        rows = [dict(r, model_name="test", judge_model="judge", judged_by_llm=True,
                     source_titles=[]) for r in self.rows]
        report = {"per_question": rows}
        self.assertEqual(controlled(report, rows)["overall"]["delta"], 1)
        with self.assertRaises(ValueError):
            controlled(report, rows[1:])
        rows[0]["model_name"] = "different"
        with self.assertRaises(ValueError):
            controlled(report, rows)

    def test_holdout(self):
        data = ROOT / "data"
        corpus = {d["title"]: d["content"] for d in json.loads(
            (data/"corpus_nha_nguyen/wiki_nha_nguyen.json").read_text(encoding="utf-8"))}
        old = [q for p in data.glob("questions_*.json") for q in json.loads(p.read_text(encoding="utf-8"))]
        new = json.loads((data/"holdout/nha_nguyen_30.json").read_text(encoding="utf-8"))
        for field in ("id","question"):
            keys = {q[field] for q in new}
            self.assertEqual(len(keys),30)
            self.assertTrue(keys.isdisjoint(q[field] for q in old))
        frozen = json.loads((data/"holdout/routes.json").read_text(encoding="utf-8"))
        self.assertEqual(frozen, {q["id"]:route(q["question"]) for q in new})
        for q in new:
            self.assertEqual(bool(q["evidences"]),q["category"] != "unanswerable")
            for title, passage in zip(q["source_titles"],q["evidences"],strict=True):
                self.assertIn(passage,corpus[title])

    def test_review_mapping(self):
        import tempfile
        import csv
        from pathlib import Path
        rows = json.loads((OUT/"eval_report.json").read_text(encoding="utf-8"))["per_question"]
        with (OUT/"review_template.csv").open(encoding="utf-8-sig",newline="") as f:
            sheet = list(csv.DictReader(f))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"mock.csv"
            for value in ("", "0.25", "1"):
                with path.open("w",encoding="utf-8",newline="") as f:
                    writer = csv.DictWriter(f,fieldnames=sheet[0])
                    writer.writeheader()
                    writer.writerows(dict(r, **{"Điểm A":value,"Điểm B":"0"}) for r in reversed(sheet))
                if value == "1":
                    self.assertEqual(len(reviews(path,rows)),40)
                else:
                    with self.assertRaises(ValueError):
                        reviews(path,rows)


if __name__ == "__main__":
    unittest.main()
