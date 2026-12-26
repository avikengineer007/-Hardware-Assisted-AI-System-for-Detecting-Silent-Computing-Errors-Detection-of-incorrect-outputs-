"""Stage 6 tests: End-to-end evaluation and report/dashboard generation."""

import os
import unittest
from src.dashboard import generate_reports
from src.evaluate import run_evaluation


class TestStage6Evaluation(unittest.TestCase):
    def test_end_to_end_evaluation_and_reports(self):
        res = run_evaluation(n_seeds=4)
        self.assertGreater(res["total_runs"], 0)
        summary = res["summary"]
        self.assertIn("combined_system", summary)
        self.assertIn("full_duplication", summary)
        self.assertGreaterEqual(
            summary["combined_system"]["sdc_detection_rate_pct"],
            summary["hw_monitor_only"]["sdc_detection_rate_pct"],
        )

        generate_reports(res, out_dir="reports")
        self.assertTrue(os.path.exists("reports/FINAL_REPORT.md"))
        self.assertTrue(os.path.exists("reports/dashboard.html"))


if __name__ == "__main__":
    unittest.main()
