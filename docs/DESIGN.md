# Hardware-Assisted AI System for Detecting Silent Computing Errors

## 1. System Overview & Goals

Silent Data Corruption (SDC) occurs when a hardware or transient/intermittent fault alters program state and produces an incorrect output **without** triggering a crash, exception, segmentation fault, or hardware error flag.

This project builds a layered, hardware-assisted AI detection and recovery system for silent computing errors:

1. **Layer 1 — Hardware Monitor (Verilog / Verilator)**: Synthesizable hardware checker performing mod-3 residue checks on arithmetic, parity/CRC-8 on data paths, range guards, and hardware event counters.
2. **Layer 2 — Algorithmic Checks (Python)**: Algorithm-Based Fault Tolerance (ABFT) row/column checksums for matrix multiplication (with explicit floating-point tolerances) and structural/permutation invariants for sorting.
3. **Layer 3 — AI Anomaly Detector (Python)**: Unsupervised/semi-supervised anomaly detection (starting with threshold baselines and Isolation Forest; neural autoencoder only if measurably superior) operating strictly on **observable runtime features** (activation statistics, execution features, hardware counters) with zero ground-truth leakage.
4. **Layer 4 — Response & Recovery**: Selective re-execution of suspicious operations, majority voting across redundant runs when results disagree, and a structured, logged explanation for every alert.

---

## 2. Workloads

| Workload | Data Type | Key Characteristics | Primary Algorithmic Check |
| :--- | :--- | :--- | :--- |
| **Matrix Multiplication** (`matmul`) | `float32` / `int32` | Dense $N \times N$ GEMM | ABFT row & column checksums |
| **Quantized Neural Network** (`qnn`) | `int8` weights/activations, `int32` accumulators | Small MLP/CNN inference | Layer-wise activation stats + hardware residue/range |
| **Sorting** (`sort`) | `int32` / `float32` | Comparison-based sort | Monotonicity, length, and multiset/sum-hash invariant |
| **Checksum-Protected Transfer** (`transfer`) | `uint8` / `uint32` blocks | Simulated bus/memory transfer | Parity / CRC-8 / Fletcher-16 |

---

## 3. Fault Model & Outcome Taxonomy

### 3.1 Fault Types
1. **Single Bit Flip (`single_bit_flip`)**: 1 bit inverted in a register, arithmetic operand/result, or memory word.
2. **Multiple Bit Flip (`multi_bit_flip`)**: $k \ge 2$ bits inverted (burst or scattered) in a word or buffer.
3. **Stuck-At Fault (`stuck_at_0`, `stuck_at_1`)**: A bit position permanently forced to `0` or `1` across operations in a run.
4. **Intermittent Arithmetic Fault (`intermittent_arith`)**: Probabilistic corruption of ALU/MAC outputs (e.g., occasional wrong add/mul result).
5. **Memory Corruption (`memory_corruption`)**: Silent alteration of stored weights, array elements, or transfer payloads between write and read.

### 3.2 Ground-Truth Outcome Labels
Every fault-injected run is compared against a golden (fault-free) reference run and classified into one of three mutually exclusive outcomes:
- **`masked`**: Fault occurred, but the final output matches the golden output within tolerance (e.g., bit flip in unused padding, dead branch, or absorbed by quantization/ReLU).
- **`detected_crash`**: Fault caused an explicit exception, NaN/Inf trap (if trapped), assertion failure, or hardware error flag before producing a silent wrong result.
- **`silent_corruption`**: Final output differs from the golden output beyond tolerance **and** no crash/exception/hardware error flag was raised.

---

## 4. Detection Layers & Blind Spots

### 4.1 Layer 1: Hardware Monitor (Synthesizable Verilog)
- **Mod-3 Residue Checker**: Checks $(A \bmod 3) \circ (B \bmod 3) \equiv (R \bmod 3) \pmod 3$ for addition and multiplication.
  - *Blind Spot*: Errors that are multiples of 3 (e.g., $\pm 3$, or 2-bit flips whose difference is divisible by 3).
- **Parity / CRC-8 on Data Paths**: Detects all 1-bit, 2-bit (CRC-8), and odd-number bit errors on bus/memory transfers.
  - *Blind Spot*: Even-bit flips for simple parity; specific multi-bit patterns divisible by the CRC-8 polynomial.
- **Range Guards**: Flags out-of-bounds values (e.g., `int8` saturation overflow, unexpected NaN/Inf).
- **Event Counters**: Counts residue mismatches, parity/CRC errors, range violations, and stalls/retries.

### 4.2 Layer 2: Algorithmic Checks
- **ABFT for Matrix Multiplication**: Appends checksum row/column; verifies $C_{row} \approx A_{row} B$ within $\epsilon_{fp}$.
  - *Blind Spot*: Floating-point rounding can mask small errors below $\epsilon_{fp}$; simultaneous cancelling errors in the same row/column.
- **Sorting Invariants**: Checks `sorted[i] <= sorted[i+1]`, length preservation, and multiset hash/sum.
  - *Blind Spot*: A fault that swaps two equal-sum elements without breaking order (caught by multiset hash, missed by sum alone).

### 4.3 Layer 3: AI Anomaly Detector
- **Inputs (Strict No-Leakage Contract)**: Only observable features—hardware event counter deltas, activation mean/std/min/max/zeros, execution time/op counts. **Never** receives fault-injection flags, fault type, or golden outputs.
- **Models**:
  1. Statistical threshold baseline (z-score / IQR).
  2. Isolation Forest.
  3. Neural Autoencoder (only adopted if it measurably outperforms Isolation Forest on unseen fault types).

### 4.4 Layer 4: Response & Recovery
- **Selective Re-execution**: Triggered when Layer 1, 2, or 3 raises an alert.
- **Majority Vote**: Re-runs the suspicious operation (up to 3x); takes majority/median if results agree, or flags unrecoverable if all disagree.
- **Explainable Alert Log**: Records timestamp, workload, triggered layer(s), feature/counter values, and recovery outcome.

---

## 5. Evaluation Plan

- **Baselines**: (1) No protection, (2) Hardware monitor only, (3) Algorithmic checks only, (4) AI detector only, (5) Combined system, (6) Full duplication (DMR/TMR).
- **Metrics**: Silent-error detection rate (recall on `silent_corruption`), missed errors (false negatives), false positive rate (on `masked` / clean runs), detection latency, runtime overhead, and FPGA resource estimates (LUTs, FFs, DSPs, BRAMs).
- **Generalization Split**: Train/tune AI detector on a subset of fault types and seeds; test on **held-out fault types** and **held-out random seeds**.
