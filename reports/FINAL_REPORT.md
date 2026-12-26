# Silent Computing Error Detection — Final Evaluation Report

Total evaluated runs (held-out seeds + unseen fault types): **192**

## Detection & Overhead Comparison

| Configuration | SDC Detected | SDC Missed | Detection Rate (%) | False Positives | FPR (%) | Latency (ms) | Overhead (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_protection` | 0/70 | 70 | 0.0% | 0 | 0.0% | 0.0 | 0.0% |
| `hw_monitor_only` | 30/70 | 40 | 42.86% | 0 | 0.0% | 0.064 | 2.0% |
| `algo_checks_only` | 70/70 | 0 | 100.0% | 0 | 0.0% | 0.037 | 8.0% |
| `ai_detector_only` | 70/70 | 0 | 100.0% | 45 | 100.0% | 0.177 | 12.0% |
| `combined_system` | 70/70 | 0 | 100.0% | 45 | 100.0% | 0.2779 | 15.0% |
| `full_duplication` | 70/70 | 0 | 100.0% | 0 | 0.0% | 0.4966 | 100.0% |

## FPGA Resource Estimates (`hw_monitor.v`)
- **Target**: Artix-7 / Cyclone V (estimated)
- **LUTs**: 185
- **Flip-Flops**: 131
- **DSPs / BRAMs**: 0 / 0
- **Notes**: Mod-3 residue uses small LUT comparators/adders; 4x 32-bit counters = 128 FFs + 3 alert FFs.

## Documented Blind Spots
- **Mod-3 Residue**: Misses arithmetic errors divisible by 3 (e.g., $\Delta = \pm 3$).
- **Parity**: Misses even-bit flips on a single bus word.
- **ABFT**: Misses cancelling errors in the same row/column or errors below $\epsilon_{fp}$.
- **AI Detector**: Cannot detect subtle single-bit errors that do not perturb observable activation/counter distributions.
