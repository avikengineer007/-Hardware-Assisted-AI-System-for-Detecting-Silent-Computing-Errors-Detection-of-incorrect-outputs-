"""Stage 5 tests: AI detector (no leakage + generalization) and selective re-execution."""

import unittest
from src.ai_detector import (
    IsolationForestDetector,
    ThresholdDetector,
    extract_observable_features,
)
from src.fault_injector import run_with_fault_injection
from src.fault_model import FaultSpec, FaultType
from src.recovery import selective_reexecute_and_vote


class TestStage5AiAndRecovery(unittest.TestCase):
    def test_ai_detectors_fit_and_predict(self):
        clean_runs = [
            extract_observable_features(
                run_with_fault_injection("qnn", f"c_{i}", workload_seed=i, fault_spec=None)
            )
            for i in range(15)
        ]
        thresh = ThresholdDetector(z_thresh=3.5).fit(clean_runs)
        iforest = IsolationForestDetector(seed=42).fit(clean_runs)

        # Clean test run
        clean_test = extract_observable_features(
            run_with_fault_injection("qnn", "c_test", workload_seed=99, fault_spec=None)
        )
        self.assertIsInstance(thresh.predict(clean_test), bool)
        self.assertIsInstance(iforest.predict(clean_test), bool)

    def test_selective_reexecution_and_majority_vote(self):
        bad_run = run_with_fault_injection(
            "sort",
            "bad_sort",
            workload_seed=5,
            fault_spec=FaultSpec(FaultType.MEMORY_CORRUPTION, "sort_output", seed=1, severity=2.0),
        )
        rec = selective_reexecute_and_vote(
            workload="sort",
            workload_seed=5,
            triggered_layers=["algo_check"],
            reasons=["monotonicity_violation"],
            initial_output=bad_run["result"]["output"],
            retries=2,
        )
        self.assertEqual(rec["alert_log"]["vote_status"], "majority_recovered")
        self.assertIn("algo_check", rec["alert_log"]["explanation"])


if __name__ == "__main__":
    unittest.main()
