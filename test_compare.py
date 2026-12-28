import unittest
import json
import sqlite3
import math
from compare import ROOT, rows, render, sql, evidence, dominates


class Study(unittest.TestCase):
    def test_coverage(self):
        data = rows()
        self.assertEqual(len({(r["dataset"], r["model"]) for r in data}), 8)
        self.assertEqual(sum(r["evidence"] == "External decline" for r in data), 2)
        self.assertTrue(all(0 < r["auc"] < 1 and r["lo"] <= r["hi"] for r in data))

    def test_samples(self):
        for v in json.loads((ROOT / "cpu.json").read_text())["results"].values():
            t = sorted(v["samples_ms"])
            self.assertEqual(len(t), 500)
            self.assertTrue(all(x > 0 and math.isfinite(x) for x in t))
            self.assertAlmostEqual(t[474] * 0.95 + t[475] * 0.05, v["p95_ms"])

    def test_checkpoint(self):
        with self.assertRaises(ValueError):
            evidence(
                "case",
                {"weights_sha256": "different"},
                {"case": {"weights_sha256": "old"}},
            )

    def test_dominance(self):
        a = rows()[0]
        self.assertFalse(dominates(a, a))
        self.assertTrue(dominates(a, dict(a, p95=a["p95"] + 1)))
        self.assertFalse(dominates(a, dict(a, p95=a["p95"] + 1, auc=1)))

    def test_outputs(self):
        self.assertEqual(render(rows()), (ROOT / "explorer.html").read_text())
        self.assertEqual(sql(rows()), (ROOT / "compare.sql").read_text())
        self.assertEqual(
            len(sqlite3.connect(":memory:").execute(sql(rows())).fetchall()), 8
        )
