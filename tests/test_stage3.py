"""Stage 3 tests: Algorithmic checks and blind-spot verification."""

import unittest
import numpy as np
from src.algo_checks import (
    check_matmul_abft,
    check_qnn_range,
    check_sort_invariants,
    check_transfer_crc,
)
from src.workloads import run_matmul, run_sort, run_transfer


class TestStage3AlgoChecks(unittest.TestCase):
    def test_matmul_abft_clean_and_corrupted(self):
        res = run_matmul(n=8, seed=1)
        a, b, c = res["inputs"]["a"], res["inputs"]["b"], res["output"]
        self.assertFalse(check_matmul_abft(a, b, c)["detected"])

        c_bad = c.copy()
        c_bad[0, 0] += np.float32(5.0)
        self.assertTrue(check_matmul_abft(a, b, c_bad)["detected"])

    def test_sort_invariants_clean_and_corrupted(self):
        res = run_sort(length=32, seed=1)
        orig, sorted_arr = res["inputs"]["orig"], res["output"]
        self.assertFalse(check_sort_invariants(orig, sorted_arr)["detected"])

        bad = sorted_arr.copy()
        bad[0] += 100
        self.assertTrue(check_sort_invariants(orig, bad)["detected"])

    def test_transfer_crc_clean_and_corrupted(self):
        res = run_transfer(num_bytes=64, seed=1)
        tx_crc, rx = res["inputs"]["tx_crc"], res["output"]
        self.assertFalse(check_transfer_crc(tx_crc, rx)["detected"])

        rx_bad = rx.copy()
        rx_bad[0] ^= np.uint8(0x01)
        self.assertTrue(check_transfer_crc(tx_crc, rx_bad)["detected"])

    def test_qnn_range(self):
        ok = np.array([[10, -20], [30, 40]], dtype=np.int32)
        self.assertFalse(check_qnn_range(ok)["detected"])
        bad = np.array([[10, 99999999]], dtype=np.int32)
        self.assertTrue(check_qnn_range(bad)["detected"])


if __name__ == "__main__":
    unittest.main()
