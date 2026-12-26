"""Stage 4 tests: Hardware monitor behavioral model and mod-3 blind-spot verification."""

import unittest
from src.hw_monitor_sim import HwMonitorSim


class TestStage4HwMonitor(unittest.TestCase):
    def test_clean_add_and_mul(self):
        mon = HwMonitorSim(range_min=-1000, range_max=1000)
        p30 = bin(30).count("1") & 1
        r1 = mon.step(10, 20, 30, False, 30, p30)
        self.assertFalse(r1["alert_any"])

        p200 = bin(200).count("1") & 1
        r2 = mon.step(10, 20, 200, True, 200, p200)
        self.assertFalse(r2["alert_any"])

    def test_residue_parity_range_alerts(self):
        mon = HwMonitorSim(range_min=-1000, range_max=1000)
        # Residue error: 10 + 20 = 31
        p31 = bin(31).count("1") & 1
        r_res = mon.step(10, 20, 31, False, 31, p31)
        self.assertTrue(r_res["alert_residue"])

        # Parity error
        p30 = bin(30).count("1") & 1
        r_par = mon.step(10, 20, 30, False, 30, p30 ^ 1)
        self.assertTrue(r_par["alert_parity"])

        # Range error
        p5000 = bin(5000).count("1") & 1
        r_rng = mon.step(2500, 2500, 5000, False, 5000, p5000)
        self.assertTrue(r_rng["alert_range"])

    def test_mod3_blind_spot(self):
        mon = HwMonitorSim(range_min=-1000, range_max=1000)
        # 10 + 20 = 33 (error of +3 is divisible by 3 -> blind spot)
        p33 = bin(33).count("1") & 1
        r_blind = mon.step(10, 20, 33, False, 33, p33)
        self.assertFalse(r_blind["alert_residue"])


if __name__ == "__main__":
    unittest.main()
