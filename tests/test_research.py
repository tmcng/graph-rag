import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from shutil import copytree
from unittest.mock import Mock, patch

import networkx as nx
from streamlit.testing.v1 import AppTest

from evaluation.mining import analyze, interval, paired_answers, route
from evaluation.export_research import simulate_aliases
from evaluation.retrieval_control import ROOT, measure, passages


class ResearchTests(unittest.TestCase):
    def setUp(self):
        self.a = dict(id="q", question="Tại sao?", category="complex_reasoning",
                      source_titles=["A","A","B"], system="rag_rerank", accuracy=.5, total_tokens=4)
        self.b = dict(self.a, system="lightrag", accuracy=1, total_tokens=8)

    def test_pairing(self):
        self.assertEqual(paired_answers([self.a, dict(self.b, status="error")]), [])
        self.assertEqual(paired_answers([self.b, self.a]), [(self.a,self.b)])
        for other in [self.a, dict(self.b, question="khác"), dict(self.b, source_titles=["X"])]:
            with self.assertRaises(ValueError):
                paired_answers([self.a, other])

    def test_uncertainty(self):
        self.assertEqual(interval([1]), (None,None))
        self.assertEqual(interval([.5]*3), (.5,.5))
        self.assertEqual(interval([1,0,-1]), interval([1,0,-1]))

    def test_routing_and_sources(self):
        result = analyze([self.a, self.b])
        self.assertEqual(result["overall"]["wins"],1)
        self.assertEqual(result["sources"][0]["group"],2)
        self.assertEqual(result["strategies"][-1]["tokens"],8)
        self.assertEqual(route("Ông sinh năm nào?"), "rag_rerank")
        self.assertEqual(route("Vì sao xảy ra?"), "lightrag")

    def test_document_limits(self):
        chunks = [{"text":"x"*1000,"title":"A"}, {"text":"y"*800, "metadata":{"title":"B"}}]*4
        self.assertEqual(len(passages(chunks)),5)
        result = measure(chunks, dict(self.a, evidences=[]))
        self.assertEqual(result["source_recall"],1)
        self.assertEqual(result["characters"],3000)
        self.assertIsNone(result["lexical_recall"])

    def test_aliases(self):
        g = nx.Graph()
        g.add_node("Nguyễn Ánh", entity_type="PERSON", description="Gia Long")
        g.add_node("Gia Long", entity_type="PERSON")
        g.add_edge("Nguyễn Ánh","Gia Long")
        self.assertEqual(simulate_aliases(g)["after"]["edges"],0)
        self.assertEqual(g.size(),1)

    def test_resume_on_limit(self):
        from evaluation.paired_run import resume_on_limit
        error = RuntimeError()
        error.status_code = 429
        error.response = Mock(headers={"retry-after":"70"})
        run = Mock(side_effect=[error, "ok"])
        with patch("evaluation.paired_run.time.sleep") as sleep:
            self.assertEqual(resume_on_limit(run), "ok")
            sleep.assert_called_once_with(70)
            with self.assertRaises(ValueError):
                resume_on_limit(Mock(side_effect=ValueError("invalid checkpoint")))

    def test_resume_saved_answers_offline(self):
        from evaluation import paired_run as run
        with TemporaryDirectory() as folder:
            work = Path(folder) / "paired"
            if run.WORK.exists():
                copytree(run.WORK, work)
            saved = sum(len(json.loads(p.read_text(encoding="utf-8"))["results"]) for p in work.glob("*.json"))
            with (patch.object(run.Pace, "wait"), patch.object(run, "WORK", work), patch.object(run, "OUT", Path(folder)),
                  patch.object(run.BaselineRAG, "call_llm", return_value={
                     "answer": "test", "model_name": "gemini-2.5-flash", "finish_reason":"stop"
                 }) as generate, patch.object(run, "evaluate_systems") as evaluate, redirect_stdout(StringIO())):
                run.main()
                self.assertEqual(generate.call_count, 160 - saved)
                run.main()
                self.assertEqual(generate.call_count, 160 - saved)
                self.assertEqual(evaluate.call_count, 2)
                for path in work.glob("*.json"):
                    records = json.loads(path.read_text(encoding="utf-8"))["results"]
                    self.assertEqual(len({r["id"] for r in records}), 80)

    def test_dashboard_research_tab(self):
        app = AppTest.from_file(str(ROOT / "demo_app/app.py"), default_timeout=90).run()
        app.session_state["research_tab"] = "Khai phá dữ liệu"
        app.run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.metric), 3)
        self.assertFalse(any("Sổ tay" in e.label for e in app.sidebar.expander))
        app.radio(key="demo_page").set_value("Hỏi đáp").run()
        self.assertFalse(app.exception)
        self.assertFalse(any((t.key or "") == "qa_replay" for t in app.toggle))

    def test_experiment_tab(self):
        app = AppTest.from_file(str(ROOT / "demo_app/app.py"), default_timeout=90).run()
        app.session_state["research_tab"] = "Thí nghiệm"
        app.run()
        self.assertFalse(app.exception)
        self.assertTrue(any("ngân sách" in s.label.lower() for s in app.slider))
        if (ROOT/"artifacts/evaluation/source_rules.json").exists():
            selector = app.selectbox(key="rules_case_original")
            selector.select(next(s for s in selector.options if s.startswith("Q013 · RAG"))).run()
            self.assertFalse(app.exception)
            self.assertTrue(any("Lift" in t.value.columns for t in app.dataframe))
        app.radio(key="study_engine").set_value("rag_rerank").run()
        self.assertFalse(app.exception)
        app.slider[0].set_value(0).run()
        self.assertFalse(app.exception)
        if (ROOT/"artifacts/evaluation/holdout/eval_report.json").is_file():
            app.radio(key="study_split").set_value("holdout").run()
            self.assertFalse(app.exception)
            self.assertTrue(any("39/39" in c.value for c in app.caption))
