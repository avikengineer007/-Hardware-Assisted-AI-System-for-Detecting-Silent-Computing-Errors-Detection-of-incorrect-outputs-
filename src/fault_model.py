"""Formal fault model and outcome taxonomy for Silent Data Corruption (SDC) detection."""

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Optional


class FaultType(str, Enum):
    SINGLE_BIT_FLIP = "single_bit_flip"
    MULTI_BIT_FLIP = "multi_bit_flip"
    STUCK_AT_0 = "stuck_at_0"
    STUCK_AT_1 = "stuck_at_1"
    INTERMITTENT_ARITH = "intermittent_arith"
    MEMORY_CORRUPTION = "memory_corruption"


class FaultOutcome(str, Enum):
    MASKED = "masked"
    DETECTED_CRASH = "detected_crash"
    SILENT_CORRUPTION = "silent_corruption"


@dataclass(frozen=True)
class FaultSpec:
    """Specification for a single fault injection event."""
    fault_type: FaultType
    target: str  # e.g., "alu_out", "weights", "input_buf", "sort_array"
    seed: int
    severity: float = 1.0  # e.g., bit-flip count or probability
    bit_position: Optional[int] = None


@dataclass(frozen=True)
class RunGroundTruth:
    """Ground truth recorded for a run (NEVER passed to detector inputs)."""
    run_id: str
    workload: str
    fault_spec: Optional[FaultSpec]
    outcome: FaultOutcome
    max_abs_error: float
    crashed: bool
    crash_reason: Optional[str] = None


def classify_outcome(
    crashed: bool,
    output_matches_golden: bool,
) -> FaultOutcome:
    """Classify a fault-injected run into masked, detected_crash, or silent_corruption."""
    if crashed:
        return FaultOutcome.DETECTED_CRASH
    if output_matches_golden:
        return FaultOutcome.MASKED
    return FaultOutcome.SILENT_CORRUPTION


def validate_no_leakage(detector_features: Dict[str, Any]) -> None:
    """Assert that no ground-truth or fault-injection metadata leaks into detector inputs."""
    forbidden_keys = {
        "fault_type",
        "fault_spec",
        "outcome",
        "ground_truth",
        "max_abs_error",
        "golden_output",
        "is_corrupted",
        "crashed",
    }
    leaked = forbidden_keys.intersection(detector_features.keys())
    if leaked:
        raise ValueError(f"Ground-truth leakage detected in features: {sorted(leaked)}")
