"""Four benchmark workloads: matmul, quantized neural network (qnn), sort, and transfer."""

import hashlib
import struct
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np


def crc8(data: bytes, poly: int = 0x07, init: int = 0x00) -> int:
    """Compute CRC-8 over a byte sequence."""
    crc = init
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 0x80:
                crc = ((crc << 1) ^ poly) & 0xFF
            else:
                crc = (crc << 1) & 0xFF
    return crc


def run_matmul(
    n: int = 16,
    seed: int = 0,
    fault_hook: Optional[Callable[[str, np.ndarray], np.ndarray]] = None,
) -> Dict[str, Any]:
    """Dense float32 matrix multiplication C = A @ B."""
    rng = np.random.default_rng(seed)
    a = rng.normal(0.0, 1.0, size=(n, n)).astype(np.float32)
    b = rng.normal(0.0, 1.0, size=(n, n)).astype(np.float32)
    if fault_hook is not None:
        a = fault_hook("input_a", a)
        b = fault_hook("input_b", b)

    t0 = time.perf_counter()
    c = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(n):
            acc = np.float32(0.0)
            for k in range(n):
                prod = np.float32(a[i, k] * b[k, j])
                if fault_hook is not None:
                    prod = fault_hook("alu_mul", prod)
                acc = np.float32(acc + prod)
                if fault_hook is not None:
                    acc = fault_hook("alu_add", acc)
            c[i, j] = acc
    if fault_hook is not None:
        c = fault_hook("output_c", c)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "workload": "matmul",
        "inputs": {"a": a, "b": b},
        "output": c,
        "features": {
            "act_mean": float(np.mean(c)),
            "act_std": float(np.std(c)),
            "act_min": float(np.min(c)),
            "act_max": float(np.max(c)),
            "act_zeros": int(np.sum(c == 0)),
            "exec_time_ms": elapsed_ms,
            "op_count": n * n * n * 2,
        },
    }


def run_qnn(
    batch_size: int = 8,
    in_dim: int = 16,
    hidden_dim: int = 12,
    out_dim: int = 4,
    seed: int = 0,
    fault_hook: Optional[Callable[[str, np.ndarray], np.ndarray]] = None,
) -> Dict[str, Any]:
    """Small quantized neural network (int8 weights/activations, int32 accumulators)."""
    rng = np.random.default_rng(seed)
    x = rng.integers(-64, 64, size=(batch_size, in_dim), dtype=np.int8)
    w1 = rng.integers(-32, 32, size=(in_dim, hidden_dim), dtype=np.int8)
    w2 = rng.integers(-32, 32, size=(hidden_dim, out_dim), dtype=np.int8)

    if fault_hook is not None:
        w1 = fault_hook("weights_1", w1)
        w2 = fault_hook("weights_2", w2)

    t0 = time.perf_counter()
    # Layer 1: int32 accumulation -> ReLU -> requantize to int8
    h_acc = x.astype(np.int32) @ w1.astype(np.int32)
    if fault_hook is not None:
        h_acc = fault_hook("alu_mac_1", h_acc)
    h_relu = np.maximum(0, h_acc)
    h_q = np.clip(h_relu >> 5, -128, 127).astype(np.int8)

    # Layer 2: int32 accumulation
    out_acc = h_q.astype(np.int32) @ w2.astype(np.int32)
    if fault_hook is not None:
        out_acc = fault_hook("alu_mac_2", out_acc)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "workload": "qnn",
        "inputs": {"x": x, "w1": w1, "w2": w2},
        "output": out_acc,
        "features": {
            "act_mean": float(np.mean(out_acc)),
            "act_std": float(np.std(out_acc)),
            "act_min": float(np.min(out_acc)),
            "act_max": float(np.max(out_acc)),
            "act_zeros": int(np.sum(h_q == 0)),
            "exec_time_ms": elapsed_ms,
            "op_count": batch_size * (in_dim * hidden_dim + hidden_dim * out_dim),
        },
    }


def run_sort(
    length: int = 64,
    seed: int = 0,
    fault_hook: Optional[Callable[[str, np.ndarray], np.ndarray]] = None,
) -> Dict[str, Any]:
    """Comparison-based sorting of int32 array."""
    rng = np.random.default_rng(seed)
    arr = rng.integers(-10000, 10000, size=length, dtype=np.int32)
    orig = arr.copy()
    if fault_hook is not None:
        arr = fault_hook("sort_input", arr)

    t0 = time.perf_counter()
    sorted_arr = np.sort(arr, kind="mergesort")
    if fault_hook is not None:
        sorted_arr = fault_hook("sort_output", sorted_arr)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "workload": "sort",
        "inputs": {"orig": orig},
        "output": sorted_arr,
        "features": {
            "act_mean": float(np.mean(sorted_arr)),
            "act_std": float(np.std(sorted_arr)),
            "act_min": float(np.min(sorted_arr)),
            "act_max": float(np.max(sorted_arr)),
            "act_zeros": int(np.sum(sorted_arr == 0)),
            "exec_time_ms": elapsed_ms,
            "op_count": int(length * np.log2(max(length, 2))),
        },
    }


def run_transfer(
    num_bytes: int = 256,
    seed: int = 0,
    fault_hook: Optional[Callable[[str, np.ndarray], np.ndarray]] = None,
) -> Dict[str, Any]:
    """Checksum-protected data transfer (uint8 payload + CRC-8)."""
    rng = np.random.default_rng(seed)
    tx_payload = rng.integers(0, 256, size=num_bytes, dtype=np.uint8)
    tx_crc = crc8(tx_payload.tobytes())

    t0 = time.perf_counter()
    rx_payload = tx_payload.copy()
    if fault_hook is not None:
        rx_payload = fault_hook("transfer_bus", rx_payload)
    rx_crc = crc8(rx_payload.tobytes())
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "workload": "transfer",
        "inputs": {"tx_payload": tx_payload, "tx_crc": tx_crc},
        "output": rx_payload,
        "rx_crc": rx_crc,
        "features": {
            "act_mean": float(np.mean(rx_payload)),
            "act_std": float(np.std(rx_payload)),
            "act_min": float(np.min(rx_payload)),
            "act_max": float(np.max(rx_payload)),
            "act_zeros": int(np.sum(rx_payload == 0)),
            "exec_time_ms": elapsed_ms,
            "op_count": num_bytes,
        },
    }


WORKLOAD_RUNNERS = {
    "matmul": run_matmul,
    "qnn": run_qnn,
    "sort": run_sort,
    "transfer": run_transfer,
}
