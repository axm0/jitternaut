import html
import unittest

from action_review import summary_text


class TestSummary(unittest.TestCase):
    def test_exact_limit(self):
        report = "x" * 100_000
        self.assertEqual(summary_text(report), report)

    def test_long_report_retains_diagnostic(self):
        first = "GPU <test> & setup"
        last = "Required equivalence not established for <control>"
        report = first + ("x" * 120_000) + last
        rendered = summary_text(report)
        self.assertTrue(rendered.startswith(html.escape(first)))
        self.assertTrue(rendered.endswith(html.escape(last)))
        self.assertNotIn("<control>", rendered)
        self.assertIn("middle omitted", rendered)
        self.assertEqual(len(html.unescape(rendered)), 100_000)
