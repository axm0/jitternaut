import json
import subprocess
import unittest
from unittest.mock import patch

from timing import native, reference


class TestReport(unittest.TestCase):
    def setUp(self):
        self.study = {
            "schema": 2,
            "margin": 2,
            "required": [],
            "faster": ["x"],
            "cases": [{"name": "x", "blocks": [[100, 100, 90]] * 24}],
        }
        self.report = reference(self.study)

    def run_report(self):
        proc = subprocess.CompletedProcess(
            ["engine"], self.report["exit"], json.dumps(self.report), ""
        )
        with patch("timing.subprocess.run", return_value=proc):
            return native(self.study, "engine")

    def test_wrong_success_even_if_exit_matches(self):
        for verdict in (
            "slower",
            "noisy control",
            "within margin",
            "tail risk",
            "inconclusive",
            "unknown",
        ):
            with self.subTest(verdict=verdict), self.assertRaises(ValueError):
                self.report["cases"][0]["verdict"] = verdict
                self.run_report()

    def test_unreported_control_failure(self):
        self.study.update(faster=[], ties=["x"])
        with self.assertRaisesRegex(ValueError, "contradicts"):
            self.run_report()

    def test_ignored_veto(self):
        self.report["cases"][0]["tail_veto"] = True
        with self.assertRaisesRegex(ValueError, "veto"):
            self.run_report()

    def test_older_report_without_control_request(self):
        self.report.pop("unmet_ties")
        self.assertEqual(self.run_report(), reference(self.study))
