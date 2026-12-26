"""Cycle-accurate Python behavioral mirror of hw/hw_monitor.v."""

from dataclasses import dataclass
from typing import Any, Dict
import numpy as np


@dataclass
class HwMonitorCounters:
    cnt_residue_err: int = 0
    cnt_parity_err: int = 0
    cnt_range_err: int = 0
    cnt_total_ops: int = 0

    @property
    def alert_any(self) -> bool:
        return (self.cnt_residue_err + self.cnt_parity_err + self.cnt_range_err) > 0

    def to_dict(self) -> Dict[str, int]:
        return {
            "hw_residue_err": self.cnt_residue_err,
            "hw_parity_err": self.cnt_parity_err,
            "hw_range_err": self.cnt_range_err,
            "hw_total_ops": self.cnt_total_ops,
        }


class HwMonitorSim:
    """Behavioral mirror of hw_monitor.v for Python-side simulation."""

    def __init__(self, range_min: int = -100000, range_max: int = 100000):
        self.range_min = range_min
        self.range_max = range_max
        self.counters = HwMonitorCounters()

    def step(
        self,
        op_a: int,
        op_b: int,
        op_res: int,
        op_is_mul: bool,
        bus_data: int,
        bus_parity: int,
    ) -> Dict[str, bool]:
        self.counters.cnt_total_ops += 1
        ua = op_a & 0xFFFFFFFF
        ub = op_b & 0xFFFFFFFF
        ur = op_res & 0xFFFFFFFF

        res_a = ua % 3
        res_b = ub % 3
        res_r = ur % 3
        expected = ((res_a * res_b) % 3) if op_is_mul else ((res_a + res_b) % 3)
        alert_residue = expected != res_r
        if alert_residue:
            self.counters.cnt_residue_err += 1

        calc_parity = bin(bus_data & 0xFFFFFFFF).count("1") & 1
        alert_parity = calc_parity != (bus_parity & 1)
        if alert_parity:
            self.counters.cnt_parity_err += 1

        # Signed 32-bit interpretation
        s_bus = bus_data & 0xFFFFFFFF
        if s_bus & 0x80000000:
            s_bus -= 0x100000000
        alert_range = (s_bus < self.range_min) or (s_bus > self.range_max)
        if alert_range:
            self.counters.cnt_range_err += 1

        return {
            "alert_residue": alert_residue,
            "alert_parity": alert_parity,
            "alert_range": alert_range,
            "alert_any": alert_residue or alert_parity or alert_range,
        }


def extract_hw_counters_for_run(run_record: Dict[str, Any]) -> Dict[str, int]:
    """Simulate hardware monitor counters for a workload run."""
    res = run_record["result"]
    if res is None:
        return {
            "hw_residue_err": 0,
            "hw_parity_err": 0,
            "hw_range_err": 1,
            "hw_total_ops": 0,
        }

    mon = HwMonitorSim(range_min=-500000, range_max=500000)
    wl = run_record["workload"]
    out = res["output"]

    if wl == "qnn":
        # Check integer accumulator values against range guard
        for val in np.ravel(out)[:64]:
            ival = int(val)
            p = bin(ival & 0xFFFFFFFF).count("1") & 1
            mon.step(ival, 0, ival, False, ival, p)
    elif wl == "sort":
        for val in np.ravel(out)[:64]:
            ival = int(val)
            p = bin(ival & 0xFFFFFFFF).count("1") & 1
            mon.step(ival, 0, ival, False, ival, p)
    elif wl == "transfer":
        tx = res["inputs"]["tx_payload"]
        rx = out
        for t_b, r_b in zip(tx[:64], rx[:64]):
            p_tx = bin(int(t_b) & 0xFF).count("1") & 1
            mon.step(int(r_b), 0, int(r_b), False, int(r_b), p_tx)
    else:
        # matmul float32: check for NaN/Inf/extreme range
        for val in np.ravel(out)[:64]:
            if np.isnan(val) or np.isinf(val):
                mon.counters.cnt_range_err += 1
                mon.counters.cnt_total_ops += 1
            else:
                ival = int(np.clip(val, -1e8, 1e8))
                p = bin(ival & 0xFFFFFFFF).count("1") & 1
                mon.step(ival, 0, ival, False, ival, p)

    return mon.counters.to_dict()
