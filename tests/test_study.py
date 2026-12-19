import unittest

import networkx as nx

from evaluation.context_study import best_window, grams, holm, paired_test, score
from evaluation.mining import BASE, GRAPH
from evaluation.policy_study import crossfit, fold_indices, summarize
from evaluation.router import predict, WORK, NEW, read
from evaluation.source_network import expand, project, explain
from evaluation.holdout import check


class StudyTests(unittest.TestCase):
    def test_boundary_and_order(self):
        words = "a b c d e".split()
        gold = [(set(words), grams(words))]
        self.assertEqual(score(["a b c d e"],gold)["phrase"],1)
        self.assertEqual(score(["a b c","d e"],gold)["phrase"],0)
        self.assertEqual(score(["e d c b a"],gold)["lexical"],1)
        self.assertEqual(score([],gold)["lexical"],0)
        self.assertEqual(score(["a b c d e"],gold,[gold])["placebo_phrase"],1)

    def test_window(self):
        doc = "abcdefghij minh"
        self.assertEqual(best_window(doc,5,"Minh",{"minh":1})," minh")
        self.assertEqual(best_window(doc,5,"abc",{}),"abcde")
        self.assertEqual(best_window(doc,600,"Minh",{}),doc)
        with self.assertRaises(ValueError):
            best_window(doc,0,"Minh",{})

    def test_paired_inference(self):
        self.assertEqual(paired_test([0]*6)["p"],1)
        self.assertAlmostEqual(paired_test([.25]*10)["low"],.25)
        rows = [{"p":.03},{"p":.01},{"p":.8}]
        holm(rows)
        self.assertEqual([r["p_holm"] for r in rows],[.06,.03,.8])

    def test_projection_and_seeds(self):
        graph = nx.Graph()
        graph.add_node("name",source_id="1<SEP>2<SEP>3")
        graph.add_node("place",source_id="1<SEP>4")
        network = project(graph,{"1":"A","2":"A","3":"B","4":"C","5":"D"})
        titles,degree,similarity,_,meta = network
        reason = explain(["B","B"],["A"],network)[0]
        self.assertEqual(reason["terms"],["name"])
        self.assertAlmostEqual(reason["score"],similarity[0,1])
        self.assertEqual(meta["incidences"],4)
        self.assertEqual(meta["shared"],2)
        self.assertEqual(similarity[0,0],0)
        self.assertEqual(similarity[1,2],0)
        self.assertEqual(expand(["B","B"],titles,degree,similarity)[1][0],"A")
        self.assertNotIn("B",expand(["B"],titles,degree,similarity)[1])
        self.assertEqual(expand([],titles,degree,similarity),([],[]))

    def test_crossfit_isolation(self):
        pairs = []
        for i in range(20):
            a = dict(system=BASE,id=str(i),question=f"Ai {i}",category=str(i%2),accuracy=.5,total_tokens=10)
            pairs.append((a,dict(a,system=GRAPH,accuracy=i%2,total_tokens=20)))
        self.assertEqual(sorted(sum(fold_indices(pairs),[])),list(range(20)))
        before = crossfit(pairs)
        pairs[0][1]["accuracy"] = 1
        self.assertEqual(before["0"],crossfit(pairs)["0"])
        self.assertEqual(summarize(pairs,before)["methods"][2]["graph_queries"],0)
        with self.assertRaises(ValueError):
            summarize(pairs,{})
        self.assertEqual(predict(pairs[:1],["unseen terms"]),[.5])

    def test_protocol_and_checkpoints(self):
        protocol = read(WORK/"protocol.json")
        questions = read(NEW/"nha_nguyen_30.json")
        self.assertEqual({k:v["keyword"] for k,v in protocol["predictions"].items()},read(NEW/"routes.json"))
        row = dict(questions[0],model_name=protocol["model"],answer="ok",status="ok",token_usage={"total_tokens":8})
        check(row,questions[0],protocol["model"])
        with self.assertRaises(ValueError):
            check(row,questions[0],"another-model")
        with self.assertRaises(ValueError):
            check(dict(row,finish_reason="length"),questions[0],protocol["model"])

    def test_trace(self):
        from evaluation.context_study import trace_evidence
        q = dict(id="T",source_titles=["B"],evidences=["needle"])
        sources = {"b":"needle"}
        missing = {"title":"A","text":"missing"}
        distant = {"title":"B","text":"_ "*305+"needle"}
        for chunks,stage in [([missing],"no_source"),([distant],"clipped"),
                             ([missing]*5+[distant],"after_top5"),
                             ([dict(distant,text="needle")],"retained"),
                             ([dict(distant,text="absent")],"other_passage")]:
            self.assertEqual(next(trace_evidence(q,chunks,sources))["stage"],stage)
