import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from evaluation.context_precision import collect, fingerprint, validate_labels
from evaluation.complete_report import summarize


class ContextMetricsTest(unittest.TestCase):
    def test_judge_groups_systems_and_resumes(self):
        rows = [dict(id=str(i), question=str(i), contexts=[system]) for i in range(8)
                for system in ("base", "graph")]
        client = Mock()
        client.config.model_name = "test"

        def reply(prompt, request, response_schema, validate):
            result = {code: [1] for code in reversed(response_schema["required"])}
            validate(result)
            return result

        client._call_json.side_effect = reply
        with TemporaryDirectory() as folder:
            path = Path(folder) / "labels.json"
            cache = collect(rows, client, path)
            self.assertEqual(cache, collect(rows, client, path))
            self.assertEqual(client._call_json.call_count, 2)
            self.assertEqual(len(json.loads(path.read_text())), 16)
            self.assertNotIn(fingerprint(rows[0], "other"), cache)

    def test_invalid_labels(self):
        for labels in ([1], [0, 2], ["1", 0], [True, False]):
            with self.assertRaises(ValueError):
                validate_labels(labels, 2)

    def test_macro_average(self):
        rows = [dict(context_labels=a, contexts=["x"] * len(a), context_precision=n,
                     noise_ratio=1-n, timing_breakdown={}, latency_seconds=t)
                for a, n, t in [([1], 1, 1), ([0, 0, 0], 0, 3)]]
        stats = {}
        summarize(rows, stats)
        self.assertEqual(stats["context_precision"], .5)
        self.assertEqual(stats["noise_ratio"], .5)
        self.assertEqual(stats["useful_contexts"], 1)
        self.assertEqual(stats["contexts_count"], 4)
        self.assertEqual(stats["p50"], 2)
        self.assertAlmostEqual(stats["p95"], 2.9)
        self.assertNotIn("cost_usd", stats)
