import unittest
from collections import Counter

from evaluation.clustering import prepare, source_check, CORPUS, OUT, digest, read


class ClusteringTests(unittest.TestCase):
    def test_preserve_diacritics_and_year(self):
        doc = dict(id=1,title="A",content="HUẾ,  1885!")
        texts, audit = prepare([doc])
        self.assertEqual(texts,["huế 1885"])
        self.assertTrue(audit[0]["nfc_changed"])
        self.assertEqual(audit[0]["whitespace_runs"],1)
        with self.assertRaises(ValueError):
            prepare([doc,dict(id=2,title="B",content="Huế 1885")])
        with self.assertRaises(ValueError):
            prepare([dict(doc,content=" ")])

    def test_pair_weighting(self):
        result = source_check(["A","B","C"],[0,0,1],
                              [{"source_titles":v} for v in [["A","B"],["A","B","C"],["A"]]])
        self.assertEqual(result["n"],2)
        self.assertAlmostEqual(result["same"],2/3)

    def test_artifacts(self):
        data = read(OUT/"clustering.json")
        self.assertEqual(data["corpus"],digest(CORPUS))
        self.assertEqual(data["before"]-data["rare"]-data["common"],data["after"])
        self.assertEqual(len(data["articles"]),74)
        selected = data["runs"][data["selected"]]
        self.assertEqual(selected["labels"],[r["cluster"] for r in data["articles"]])
        for run in data["runs"]:
            sizes = Counter(run["labels"])
            self.assertEqual(sizes.pop(-1,0),run["noise"])
            self.assertEqual(len(sizes),run["k"])
            if not run["noise"] and run["smallest"]>=3 and run["silhouette"] is not None:
                self.assertLessEqual(run["silhouette"],selected["silhouette"])
