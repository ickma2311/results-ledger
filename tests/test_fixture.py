"""End-to-end check on a 2-paper fixture: build the Relate store, then ask it. No network, no key.

    python -m unittest tests/test_fixture.py
"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class FixtureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        for f in (ROOT / "tests" / "fixture").glob("*.jsonl"):
            shutil.copy(f, cls.tmp)
        env = {**os.environ, "LEDGER_DATA": str(cls.tmp)}
        subprocess.run([sys.executable, "-m", "ledger.build_graph"], cwd=ROOT, env=env, check=True,
                       capture_output=True)
        from ledger import queries as Q
        cls.Q = Q
        cls.conn = Q.connect(cls.tmp / "ledger.rl")

    def test_counts(self):
        n = {r["what"]: r["n"] for r in self.Q.stats(self.conn)}
        self.assertEqual(n["Paper"], 2)
        self.assertEqual(n["Result"], 6)
        self.assertEqual(n["AGREES_WITH"], 1)
        self.assertEqual(n["DISAGREES_WITH"], 1)

    def test_conflict_is_explained_by_shots(self):
        c = self.Q.conflicts(self.conn)
        self.assertEqual(len(c), 1)
        self.assertEqual(c[0]["dataset"], "GSM8K")
        self.assertAlmostEqual(c[0]["gap"], 11.9)
        self.assertIn("shots", c[0]["explained_by"])

    def test_head_to_head(self):
        rows = self.Q.beats(self.conn, "stepcheck", "llama-2", "GSM8K")
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0]["diff"], 15.5)


if __name__ == "__main__":
    unittest.main()
