"""The general path: a topic that is not math. Name rules, and a 2-paper graph. No network, no key.

    python -m unittest tests/test_general.py
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOPIC = {"slug": "long-context-test", "title": "Long-context test", "question": "q", "profile": "general",
         "area": "long-context retrieval", "arxiv_query": "abs:RULER",
         "benchmarks": [{"name": "RULER", "aliases": []}, {"name": "Needle in a Haystack", "aliases": ["NIAH"]},
                        {"name": "InfiniteBench", "aliases": ["∞Bench"]}],
         "accept_other_benchmarks": False}


def row(label, base, dataset, metric, value, setting=None, tech=None, mine=False, table_n=1):
    return {"table_n": table_n, "row_label": label, "base_model": base, "technique": tech, "is_this_paper": mine,
            "dataset": dataset, "metric": metric, "value": value, "shots": None, "cot": None, "sampling": None,
            "tool_use": None, "setting": setting, "source_note": None, "in_source": True}


class NameRulesTest(unittest.TestCase):
    def setUp(self):
        from ledger import normalize as N
        self.N = N
        N.configure(TOPIC)

    def tearDown(self):
        self.N.configure({"profile": "math"})

    def test_benchmarks(self):
        d = self.N.dataset
        self.assertEqual(d("RULER"), "RULER")
        self.assertEqual(d("ruler (test)"), "RULER")
        self.assertEqual(d("RULER (128k)"), "RULER 128k")  # a variant keeps its own name
        self.assertEqual(d("Needle-in-a-Haystack"), "Needle in a Haystack")
        self.assertEqual(d("NIAH"), "Needle in a Haystack")
        self.assertIsNone(d("MMLU"))                        # not in the plan
        self.assertIsNone(d("GSM8K"))                       # the math rules are off
        self.assertIsNone(d("Bench"))                       # the non-ASCII alias is not used

    def test_metrics(self):
        m = lambda x: self.N.metric(x, None)
        self.assertEqual(m("Acc. (%)"), "accuracy")
        self.assertEqual(m("Avg."), "score")
        self.assertEqual(m("average score"), "score")
        self.assertEqual(m("F1 score"), "f1")
        self.assertEqual(m("EM"), "exact-match")      # exact match is not merged with accuracy here
        self.assertEqual(m("nDCG@10"), "ndcg@10")
        self.assertIsNone(m("tokens"))

    def test_math_models_off(self):
        self.assertEqual(self.N.model("WizardMath-7B"), None)
        self.assertEqual(self.N.model("Llama-3.1-8B-Instruct"), "llama-3.1-8b-instruct")


class GeneralGraphTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        (cls.tmp / "topic.json").write_text(json.dumps(TOPIC))
        tex = "RULER 8k 128k & 95.1 & 77.0 & 88.2 & 70.3 & 61.4 & 90.0 & 100.0 & 85.2"
        papers = [
            {"arxiv_id": "2501.00001", "title": "A", "abstract": "x", "published": "2025-01-01", "cites": [],
             "tables": [{"n": 1, "file": "m.tex", "label": "", "caption": "", "latex": tex}]},
            {"arxiv_id": "2501.00002", "title": "B", "abstract": "x", "published": "2025-02-01", "cites": ["2501.00001"],
             "tables": [{"n": 1, "file": "m.tex", "label": "", "caption": "", "latex": tex}]},
        ]
        raw = [
            {"arxiv_id": "2501.00001", "proposed_method": None, "results": [
                row("Llama-3.1-8B", "Llama-3.1-8B-Instruct", "RULER", "Avg.", 95.1, setting="8k"),
                row("Llama-3.1-8B", "Llama-3.1-8B-Instruct", "RULER", "Avg.", 77.0, setting="128k"),
                row("Llama-3.1-8B", "Llama-3.1-8B-Instruct", "NIAH", "score", 100.0),
            ]},
            {"arxiv_id": "2501.00002", "proposed_method": "SnapKV", "results": [
                row("Llama-3.1-8B", "Llama-3.1-8B-Instruct", "RULER", "average", 88.2, setting="8k"),
                row("Llama-3.1-8B", "Llama-3.1-8B-Instruct", "RULER", "average", 70.3, setting="32k"),
                row("Llama-3.1-8B", "Llama-3.1-8B-Instruct", "Needle-in-a-Haystack", "score", 85.2),
                row("MMLU", "Llama-3.1-8B-Instruct", "MMLU", "accuracy", 61.4),
            ]},
        ]
        (cls.tmp / "papers.jsonl").write_text("\n".join(json.dumps(p) for p in papers) + "\n")
        (cls.tmp / "results_raw.jsonl").write_text("\n".join(json.dumps(r) for r in raw) + "\n")
        env = {**os.environ, "LEDGER_DATA": str(cls.tmp), "LEDGER_STORE": str(cls.tmp / "ledger.rl")}
        subprocess.run([sys.executable, "-m", "ledger.build_graph"], cwd=ROOT, env=env, check=True, capture_output=True)
        from ledger import queries as Q
        cls.Q = Q
        cls.conn = Q.connect(cls.tmp / "ledger.rl")

    def test_counts(self):
        n = {r["what"]: r["n"] for r in self.Q.stats(self.conn)}
        self.assertEqual(n["Result"], 6)  # MMLU is outside the plan
        # RULER 8k vs 8k (same setting) and NIAH (no setting) disagree; 8k vs 128k or 32k is not compared
        self.assertEqual(n["DISAGREES_WITH"], 2)

    def test_conflicts(self):
        c = {x["dataset"]: x for x in self.Q.conflicts(self.conn)}
        self.assertAlmostEqual(c["RULER"]["gap"], 6.9)
        self.assertEqual(c["RULER"]["kind"], "unexplained")  # same stated setting, different number
        self.assertEqual(c["Needle in a Haystack"]["kind"], "unclear")

    def test_topic_node_and_best(self):
        self.assertEqual(self.Q.topic(self.conn)["slug"], "long-context-test")
        b = self.Q.best(self.conn, "RULER")
        self.assertEqual(b[0]["metric"], "score")
        self.assertEqual(b[0]["value"], 95.1)


class PlanTest(unittest.TestCase):
    def test_table_keywords(self):
        from ledger import topic as T
        k = T.table_keywords(TOPIC)
        self.assertTrue(k.search(r"Results on Needle-In-A-Haystack and RULER"))
        self.assertTrue(k.search(r"\textsc{Infinite\_Bench}"))  # LaTeX spelling of a plan name
        self.assertIsNone(k.search("GSM8K accuracy"))
        self.assertIsNone(T.table_keywords({**TOPIC, "benchmarks": []}))


if __name__ == "__main__":
    unittest.main()
