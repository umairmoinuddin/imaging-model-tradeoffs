import json
import unittest
import evidence
from figure import render
from pathlib import Path

ROOT = Path(__file__).parent


class Evidence(unittest.TestCase):
    def test_saved_result(self):
        self.assertEqual(json.loads(json.dumps(evidence.run())),
                         json.loads((ROOT / "evidence.json").read_text()))

    def test_plot_tracks_results(self):
        self.assertEqual(render(evidence.run()), (ROOT / "finding.svg").read_text())

    def test_budget_boundary_and_burst(self):
        self.assertTrue(evidence.measure([0.35]*500)["all_pass"])
        row = evidence.measure([1.0]*10 + [0.2]*490)
        self.assertTrue(row["pooled_pass"])
        self.assertEqual(row["violations"], 1)

    def test_reject_bad_timing(self):
        for bad in (float("nan"), -1, 0):
            with self.assertRaises(ValueError):
                evidence.measure([bad] * 500)
        with self.assertRaises(ValueError):
            evidence.measure([1]*499)
