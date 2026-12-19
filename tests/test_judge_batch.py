"""Offline checks for grouping, ID matching and resuming the judge."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from evaluation.evaluate import evaluate_systems
from evaluation.metrics import JudgeClient, JudgeConfig


class JudgeBatchTest(unittest.TestCase):
    def test_resume_by_id(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            questions = root / "questions.json"
            answers = root / "answers.json"
            output = root / "report.json"
            rows = [{"id": str(i), "question": f"Question {i}", "answer": "a",
                     "contexts": ["a"]} for i in range(9)]
            questions.write_text(json.dumps(rows))
            answers.write_text(json.dumps(rows))
            groups = []

            def score(items):
                groups.append([item["id"] for item in items])
                return {item["id"]: dict(accuracy=int(item["id"]) / 10, faithfulness=1,
                                         evidence_coverage=1, context_relevance=1,
                                         evidence_recall_llm=1, gen_reason="", ret_reason="")
                        for item in reversed(items)}

            with patch("evaluation.evaluate.JudgeClient") as client:
                client.return_value.config.model_name = "test"
                client.return_value.judge_batch.side_effect = score
                for _ in range(2):
                    report = evaluate_systems(questions, {"test": answers}, output, resume=True)
            self.assertEqual(groups, [["0", "1", "2", "3"], ["4", "5", "6", "7", "8"]])
            self.assertEqual([r["accuracy"] for r in report["per_question"]], [i / 10 for i in range(9)])

    def test_reject_missing_id_and_invalid_scores(self):
        judge = JudgeClient.__new__(JudgeClient)
        judge.config = JudgeConfig("", "", "test")
        items = [{"id": qid, "category": "fact_retrieval"} for qid in ("A", "B")]
        for result in ({"A": {}}, {"A": {"accuracy": 2}, "B": {}}):
            with patch.object(judge, "_call_json", side_effect=lambda *a, **kw: kw["validate"](result)):
                with self.assertRaises(ValueError):
                    judge.judge_batch(items)

    def test_strict_refusal(self):
        judge = JudgeClient.__new__(JudgeClient)
        judge.config = JudgeConfig("", "", "test", strict_accuracy=True)
        items = [dict(id=i, category=c, contexts=["a"]) for i,c in
                 [("A","fact_retrieval"), ("B","unanswerable"), ("C","complex_reasoning")]]
        raw = {k: dict(accuracy=1, faithfulness=1, evidence_coverage=1, context_relevance=0,
                       evidence_recall=0, refusal_only=k != "C") for k in "ABC"}
        with patch.object(judge, "_call_json", return_value=raw):
            result = judge.judge_batch(items)
        self.assertEqual(result["A"]["accuracy"], 0)
        self.assertEqual(result["A"]["evidence_coverage"], 0)
        self.assertEqual(result["A"]["faithfulness"], 1)
        self.assertIsNone(result["B"]["evidence_coverage"])
        self.assertEqual(result["B"]["accuracy"], 1)
        self.assertEqual(result["C"]["accuracy"], 1)
