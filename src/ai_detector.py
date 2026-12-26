"""Layer 3: AI Anomaly Detector (Threshold baseline + pure-NumPy Isolation Forest) with strict no-leakage."""

from typing import Any, Dict, List
import numpy as np
from src.fault_model import validate_no_leakage
from src.hw_monitor_sim import extract_hw_counters_for_run

FEATURE_KEYS = [
    "act_mean",
    "act_std",
    "act_min",
    "act_max",
    "act_zeros",
    "exec_time_ms",
    "hw_residue_err",
    "hw_parity_err",
    "hw_range_err",
]


def extract_observable_features(run_record: Dict[str, Any]) -> Dict[str, float]:
    """Extract strictly observable runtime features; never includes ground truth."""
    res = run_record["result"]
    if res is None:
        raw = {
            "act_mean": 0.0,
            "act_std": 0.0,
            "act_min": 0.0,
            "act_max": 0.0,
            "act_zeros": 0.0,
            "exec_time_ms": 0.0,
        }
    else:
        f = res["features"]
        raw = {
            "act_mean": float(np.nan_to_num(f["act_mean"], nan=1e6, posinf=1e6, neginf=-1e6)),
            "act_std": float(np.nan_to_num(f["act_std"], nan=1e6, posinf=1e6, neginf=-1e6)),
            "act_min": float(np.nan_to_num(f["act_min"], nan=-1e6, posinf=1e6, neginf=-1e6)),
            "act_max": float(np.nan_to_num(f["act_max"], nan=1e6, posinf=1e6, neginf=-1e6)),
            "act_zeros": float(f["act_zeros"]),
            "exec_time_ms": float(f["exec_time_ms"]),
        }

    hw = extract_hw_counters_for_run(run_record)
    raw.update({
        "hw_residue_err": float(hw["hw_residue_err"]),
        "hw_parity_err": float(hw["hw_parity_err"]),
        "hw_range_err": float(hw["hw_range_err"]),
    })
    validate_no_leakage(raw)
    return raw


def _to_matrix(feature_dicts: List[Dict[str, float]]) -> np.ndarray:
    return np.array([[d[k] for k in FEATURE_KEYS] for d in feature_dicts], dtype=np.float64)


class ThresholdDetector:
    """Simple z-score threshold anomaly detector fitted on clean runs."""

    def __init__(self, z_thresh: float = 3.5):
        self.z_thresh = z_thresh
        self.mean_: np.ndarray = np.zeros(len(FEATURE_KEYS))
        self.std_: np.ndarray = np.ones(len(FEATURE_KEYS))

    def fit(self, clean_features: List[Dict[str, float]]) -> "ThresholdDetector":
        x = _to_matrix(clean_features)
        self.mean_ = np.mean(x, axis=0)
        self.std_ = np.maximum(np.std(x, axis=0), 1e-6)
        return self

    def predict(self, features: Dict[str, float]) -> bool:
        x = _to_matrix([features])[0]
        z = np.abs((x - self.mean_) / self.std_)
        return bool(np.max(z) > self.z_thresh)


class _ITree:
    """Single Isolation Tree."""

    def __init__(self, max_depth: int, rng: np.random.Generator):
        self.max_depth = max_depth
        self.rng = rng
        self.split_feat: int = -1
        self.split_val: float = 0.0
        self.left: Any = None
        self.right: Any = None
        self.size: int = 0

    def fit(self, x: np.ndarray, depth: int = 0) -> "_ITree":
        self.size = len(x)
        if depth >= self.max_depth or len(x) <= 1:
            return self
        n_feats = x.shape[1]
        feat = int(self.rng.integers(0, n_feats))
        lo, hi = float(np.min(x[:, feat])), float(np.max(x[:, feat]))
        if hi <= lo:
            return self
        val = float(self.rng.uniform(lo, hi))
        self.split_feat = feat
        self.split_val = val
        mask = x[:, feat] < val
        self.left = _ITree(self.max_depth, self.rng).fit(x[mask], depth + 1)
        self.right = _ITree(self.max_depth, self.rng).fit(x[~mask], depth + 1)
        return self

    def path_length(self, row: np.ndarray, depth: int = 0) -> float:
        if self.split_feat == -1 or self.left is None or self.right is None:
            return depth + _c_factor(self.size)
        if row[self.split_feat] < self.split_val:
            return self.left.path_length(row, depth + 1)
        return self.right.path_length(row, depth + 1)


def _c_factor(n: int) -> float:
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return 2.0 * (np.log(n - 1) + 0.5772156649) - 2.0 * (n - 1) / n


class IsolationForestDetector:
    """Pure-NumPy Isolation Forest anomaly detector."""

    def __init__(self, n_trees: int = 40, sample_size: int = 64, score_thresh: float = 0.62, seed: int = 42):
        self.n_trees = n_trees
        self.sample_size = sample_size
        self.score_thresh = score_thresh
        self.seed = seed
        self.trees: List[_ITree] = []
        self.mean_: np.ndarray = np.zeros(len(FEATURE_KEYS))
        self.std_: np.ndarray = np.ones(len(FEATURE_KEYS))

    def fit(self, clean_features: List[Dict[str, float]]) -> "IsolationForestDetector":
        x = _to_matrix(clean_features)
        self.mean_ = np.mean(x, axis=0)
        self.std_ = np.maximum(np.std(x, axis=0), 1e-6)
        xn = (x - self.mean_) / self.std_

        rng = np.random.default_rng(self.seed)
        max_depth = int(np.ceil(np.log2(max(self.sample_size, 2))))
        self.trees = []
        for _ in range(self.n_trees):
            idx = rng.choice(len(xn), size=min(self.sample_size, len(xn)), replace=False)
            self.trees.append(_ITree(max_depth, rng).fit(xn[idx]))
        return self

    def anomaly_score(self, features: Dict[str, float]) -> float:
        x = (_to_matrix([features])[0] - self.mean_) / self.std_
        avg_path = float(np.mean([t.path_length(x) for t in self.trees]))
        c = max(_c_factor(self.sample_size), 1e-6)
        return float(2.0 ** (-avg_path / c))

    def predict(self, features: Dict[str, float]) -> bool:
        return self.anomaly_score(features) > self.score_thresh
