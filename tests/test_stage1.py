"""Stage 1 tests: Fault model taxonomy, outcome classification, and no-leakage contract."""

import unittest
from src.fault_model import (
    FaultOutcome,
    FaultSpec,
    FaultType,
    classify_outcome,
    validate_no_leakage,
)


class TestStage1FaultModel(unittest.TestCase):
    def test_classify_outcome_crash(self):
        self.assertEqual(
            classify_outcome(crashed=True, output_matches_golden=False),
            FaultOutcome.DETECTED_CRASH,
        )
        self.assertEqual(
            classify_outcome(crashed=True, output_matches_golden=True),
            FaultOutcome.DETECTED_CRASH,
        )

    def test_classify_outcome_masked(self):
        self.assertEqual(
            classify_outcome(crashed=False, output_matches_golden=True),
            FaultOutcome.MASKED,
        )

    def test_classify_outcome_silent_corruption(self):
        self.assertEqual(
            classify_outcome(crashed=False, output_matches_golden=False),
            FaultOutcome.SILENT_CORRUPTION,
        )

    def test_no_leakage_passes_clean_features(self):
        clean_features = {
            "hw_residue_errors": 0,
            "hw_parity_errors": 0,
            "act_mean": 0.42,
            "act_std": 0.15,
            "exec_time_ms": 1.2,
        }
        validate_no_leakage(clean_features)

    def test_no_leakage_rejects_ground_truth(self):
        leaky_features = {
            "hw_residue_errors": 1,
            "fault_type": FaultType.SINGLE_BIT_FLIP.value,
        }
        with self.assertRaises(ValueError):
            validate_no_leakage(leaky_features)

    def test_fault_spec_creation(self):
        spec = FaultSpec(
            fault_type=FaultType.INTERMITTENT_ARITH,
            target="alu_out",
            seed=42,
            severity=0.05,
        )
        self.assertEqual(spec.fault_type, FaultType.INTERMITTENT_ARITH)
        self.assertEqual(spec.seed, 42)


if __name__ == "__main__":
    unittest.main()
