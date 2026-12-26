"""Layer 2: Algorithmic checks (ABFT for matmul, invariants for sort, CRC-8 for transfer, range for QNN)."""

from typing import Any, Dict
import numpy as np
from src.workloads import crc8


def check_matmul_abft(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    atol: float = 1e-2,
    rtol: float = 1e-3,
) -> Dict[str, Any]:
    """ABFT row & column checksum verification for float32 matrix multiplication."""
    if np.any(np.isnan(c)) or np.any(np.isinf(c)):
        return {"detected": True, "reason": "nan_or_inf_in_output", "max_residual": float("inf")}

    # Row checksum: (1^T A) B == 1^T C
    a_col_sum = np.sum(a, axis=0, dtype=np.float64)
    expected_c_col_sum = a_col_sum @ b.astype(np.float64)
    actual_c_col_sum = np.sum(c, axis=0, dtype=np.float64)
    row_err = float(np.max(np.abs(expected_c_col_sum - actual_c_col_sum)))

    # Column checksum: A (B 1) == C 1
    b_row_sum = np.sum(b, axis=1, dtype=np.float64)
    expected_c_row_sum = a.astype(np.float64) @ b_row_sum
    actual_c_row_sum = np.sum(c, axis=1, dtype=np.float64)
    col_err = float(np.max(np.abs(expected_c_row_sum - actual_c_row_sum)))

    max_err = max(row_err, col_err)
    scale = max(1.0, float(np.max(np.abs(c))))
    tol = atol + rtol * scale
    detected = max_err > tol
    return {
        "detected": bool(detected),
        "reason": "abft_checksum_mismatch" if detected else "ok",
        "max_residual": max_err,
        "tolerance": tol,
    }


def check_sort_invariants(orig: np.ndarray, sorted_arr: np.ndarray) -> Dict[str, Any]:
    """Check length, monotonicity, and multiset sum/XOR invariants for sorting."""
    if len(orig) != len(sorted_arr):
        return {"detected": True, "reason": "length_mismatch"}
    if len(sorted_arr) > 1 and np.any(sorted_arr[:-1] > sorted_arr[1:]):
        return {"detected": True, "reason": "monotonicity_violation"}
    if int(np.sum(orig, dtype=np.int64)) != int(np.sum(sorted_arr, dtype=np.int64)):
        return {"detected": True, "reason": "sum_invariant_violation"}
    # XOR hash catches equal-sum swaps
    xor_orig = int(np.bitwise_xor.reduce(orig.astype(np.int64)))
    xor_sorted = int(np.bitwise_xor.reduce(sorted_arr.astype(np.int64)))
    if xor_orig != xor_sorted:
        return {"detected": True, "reason": "multiset_xor_violation"}
    return {"detected": False, "reason": "ok"}


def check_transfer_crc(tx_crc: int, rx_payload: np.ndarray) -> Dict[str, Any]:
    """Verify CRC-8 of received payload against transmitted CRC-8."""
    rx_crc = crc8(rx_payload.tobytes())
    detected = rx_crc != tx_crc
    return {
        "detected": bool(detected),
        "reason": "crc8_mismatch" if detected else "ok",
        "tx_crc": tx_crc,
        "rx_crc": rx_crc,
    }


def check_qnn_range(out_acc: np.ndarray, max_abs_limit: int = 500000) -> Dict[str, Any]:
    """Check QNN int32 accumulator outputs for extreme out-of-range values."""
    max_val = int(np.max(np.abs(out_acc)))
    detected = max_val > max_abs_limit
    return {
        "detected": bool(detected),
        "reason": "qnn_range_exceeded" if detected else "ok",
        "max_abs": max_val,
    }


def run_algo_check(run_record: Dict[str, Any]) -> Dict[str, Any]:
    """Dispatch algorithmic check for a workload run."""
    wl = run_record["workload"]
    res = run_record["result"]
    if res is None:
        return {"detected": True, "reason": "execution_crashed"}

    inputs = res["inputs"]
    output = res["output"]
    if wl == "matmul":
        return check_matmul_abft(inputs["a"], inputs["b"], output)
    if wl == "sort":
        return check_sort_invariants(inputs["orig"], output)
    if wl == "transfer":
        return check_transfer_crc(inputs["tx_crc"], output)
    if wl == "qnn":
        return check_qnn_range(output)
    raise ValueError(f"Unknown workload: {wl}")
