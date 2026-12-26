"""Stage 2 tests: Workloads and fault injector."""

import unittest
from src.fault_injector import run_with_fault_injection
from src.fault_model import FaultOutcome, FaultSpec, FaultType
from src.workloads import WORKLOAD_RUNNERS


class TestStage2WorkloadsAndInjector(unittest.TestCase):
    def test_all_workloads_clean_run(self):
        for name in WORKLOAD_RUNNERS:
            res = run_with_fault_injection(name, f"clean_{name}", workload_seed=1, fault_spec=None)
            self.assertEqual(res["ground_truth"].outcome, FaultOutcome.MASKED)
            self.assertEqual(res["ground_truth"].max_abs_error, 0.0)

    def test_all_fault_types_injectable(self):
        fault_types = [
            (FaultType.SINGLE_BIT_FLIP, "output_c", 1.0),
            (FaultType.MULTI_BIT_FLIP, "output_c", 3.0),
            (FaultType.STUCK_AT_0, "output_c", 1.0),
            (FaultType.STUCK_AT_1, "output_c", 1.0),
            (FaultType.INTERMITTENT_ARITH, "alu_add", 0.2),
            (FaultType.MEMORY_CORRUPTION, "input_a", 2.0),
        ]
        for ft, target, sev in fault_types:
            spec = FaultSpec(fault_type=ft, target=target, seed=7, severity=sev)
            res = run_with_fault_injection("matmul", f"test_{ft.value}", workload_seed=2, fault_spec=spec)
            self.assertIn(
                res["ground_truth"].outcome,
                {FaultOutcome.MASKED, FaultOutcome.SILENT_CORRUPTION, FaultOutcome.DETECTED_CRASH},
            )


if __name__ == "__main__":
    unittest.main()
