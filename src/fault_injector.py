"""Fault injector supporting bit flips, stuck-at, intermittent arithmetic, and memory corruption."""

from typing import Any, Callable, Dict, Optional
import numpy as np
from src.fault_model import (
    FaultOutcome,
    FaultSpec,
    FaultType,
    RunGroundTruth,
    classify_outcome,
)
from src.workloads import WORKLOAD_RUNNERS


def _flip_bits_in_scalar_or_array(
    arr: np.ndarray, rng: np.random.Generator, num_bits: int, bit_pos: Optional[int] = None
) -> np.ndarray:
    """Flip `num_bits` bits in a random element of `arr` (or scalar)."""
    is_scalar = np.ndim(arr) == 0
    work = np.array([arr], dtype=arr.dtype) if is_scalar else arr.copy()
    flat = work.view(np.uint8)
    total_bytes = flat.size
    if total_bytes == 0:
        return arr

    # Pick one element's byte range
    elem_bytes = work.dtype.itemsize
    elem_idx = int(rng.integers(0, work.size))
    start_byte = elem_idx * elem_bytes

    for _ in range(num_bits):
        b_off = int(rng.integers(0, elem_bytes))
        bit = bit_pos % 8 if bit_pos is not None else int(rng.integers(0, 8))
        flat[start_byte + b_off] ^= np.uint8(1 << bit)

    return work[0] if is_scalar else work


def _stuck_at_in_array(
    arr: np.ndarray, rng: np.random.Generator, value: int, bit_pos: int
) -> np.ndarray:
    """Force bit `bit_pos` (mod 8) in all elements' LSB byte to `value` (0 or 1)."""
    is_scalar = np.ndim(arr) == 0
    work = np.array([arr], dtype=arr.dtype) if is_scalar else arr.copy()
    flat = work.view(np.uint8)
    elem_bytes = work.dtype.itemsize
    bit = bit_pos % 8
    mask = np.uint8(1 << bit)
    for idx in range(0, flat.size, elem_bytes):
        if value == 1:
            flat[idx] |= mask
        else:
            flat[idx] &= np.uint8(~mask & 0xFF)
    return work[0] if is_scalar else work


def make_fault_hook(spec: FaultSpec) -> Callable[[str, np.ndarray], np.ndarray]:
    """Create a deterministic fault-injection hook for a given FaultSpec."""
    rng = np.random.default_rng(spec.seed)
    injected = {"count": 0}

    def hook(location: str, data: np.ndarray) -> np.ndarray:
        if spec.target != "any" and spec.target != location:
            return data

        if spec.fault_type == FaultType.SINGLE_BIT_FLIP:
            if injected["count"] == 0:
                injected["count"] += 1
                return _flip_bits_in_scalar_or_array(data, rng, 1, spec.bit_position)
            return data

        if spec.fault_type == FaultType.MULTI_BIT_FLIP:
            if injected["count"] == 0:
                injected["count"] += 1
                k = max(2, int(spec.severity))
                return _flip_bits_in_scalar_or_array(data, rng, k, spec.bit_position)
            return data

        if spec.fault_type == FaultType.STUCK_AT_0:
            bit = spec.bit_position if spec.bit_position is not None else 0
            return _stuck_at_in_array(data, rng, 0, bit)

        if spec.fault_type == FaultType.STUCK_AT_1:
            bit = spec.bit_position if spec.bit_position is not None else 0
            return _stuck_at_in_array(data, rng, 1, bit)

        if spec.fault_type == FaultType.INTERMITTENT_ARITH:
            prob = min(1.0, max(0.01, float(spec.severity)))
            if rng.random() < prob:
                injected["count"] += 1
                return _flip_bits_in_scalar_or_array(data, rng, 1, spec.bit_position)
            return data

        if spec.fault_type == FaultType.MEMORY_CORRUPTION:
            if injected["count"] == 0:
                injected["count"] += 1
                work = data.copy()
                n_corrupt = max(1, int(spec.severity))
                for _ in range(n_corrupt):
                    work = _flip_bits_in_scalar_or_array(work, rng, 2, spec.bit_position)
                return work
            return data

        return data

    return hook


def run_with_fault_injection(
    workload: str,
    run_id: str,
    workload_seed: int,
    fault_spec: Optional[FaultSpec] = None,
    atol: float = 1e-4,
) -> Dict[str, Any]:
    """Run a workload with optional fault injection and record GroundTruth."""
    runner = WORKLOAD_RUNNERS[workload]
    golden = runner(seed=workload_seed, fault_hook=None)
    golden_out = golden["output"]

    crashed = False
    crash_reason = None
    faulty_res = None

    try:
        hook = make_fault_hook(fault_spec) if fault_spec is not None else None
        faulty_res = runner(seed=workload_seed, fault_hook=hook)
        faulty_out = faulty_res["output"]
        if np.issubdtype(faulty_out.dtype, np.floating):
            if np.any(np.isnan(faulty_out)) or np.any(np.isinf(faulty_out)):
                # Note: NaN/Inf without exception is still silent unless trapped;
                # we keep crashed=False here so detectors can catch it.
                max_err = float("inf")
                matches = False
            else:
                max_err = float(np.max(np.abs(faulty_out - golden_out)))
                matches = bool(np.allclose(faulty_out, golden_out, atol=atol, rtol=1e-4))
        else:
            max_err = float(np.max(np.abs(faulty_out.astype(np.int64) - golden_out.astype(np.int64))))
            matches = bool(np.array_equal(faulty_out, golden_out))
    except Exception as exc:
        crashed = True
        crash_reason = repr(exc)
        max_err = float("inf")
        matches = False

    outcome = classify_outcome(crashed=crashed, output_matches_golden=matches)
    gt = RunGroundTruth(
        run_id=run_id,
        workload=workload,
        fault_spec=fault_spec,
        outcome=outcome,
        max_abs_error=max_err,
        crashed=crashed,
        crash_reason=crash_reason,
    )

    return {
        "run_id": run_id,
        "workload": workload,
        "golden": golden,
        "result": faulty_res,
        "ground_truth": gt,
    }
