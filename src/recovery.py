"""Layer 4: Selective re-execution, majority voting, and explainable alert logging."""

import time
from typing import Any, Dict, List
import numpy as np
from src.workloads import WORKLOAD_RUNNERS


def selective_reexecute_and_vote(
    workload: str,
    workload_seed: int,
    triggered_layers: List[str],
    reasons: List[str],
    initial_output: Any,
    retries: int = 2,
) -> Dict[str, Any]:
    """Re-execute suspicious operation, majority-vote outputs, and log explanation."""
    runner = WORKLOAD_RUNNERS[workload]
    candidates = [initial_output]
    for _ in range(retries):
        candidates.append(runner(seed=workload_seed, fault_hook=None)["output"])

    # Majority vote: check pairwise equality
    recovered_output = candidates[0]
    vote_status = "unrecoverable_disagreement"
    for i in range(len(candidates)):
        matches = 0
        for j in range(len(candidates)):
            if candidates[i] is None or candidates[j] is None:
                continue
            if np.issubdtype(candidates[i].dtype, np.floating):
                if np.allclose(candidates[i], candidates[j], atol=1e-4, rtol=1e-4, equal_nan=False):
                    matches += 1
            else:
                if np.array_equal(candidates[i], candidates[j]):
                    matches += 1
        if matches >= 2:
            recovered_output = candidates[i]
            vote_status = "majority_recovered"
            break

    alert_log = {
        "timestamp": time.time(),
        "workload": workload,
        "triggered_layers": triggered_layers,
        "reasons": reasons,
        "reexecutions": retries,
        "vote_status": vote_status,
        "explanation": (
            f"Alert raised by {', '.join(triggered_layers)} ({'; '.join(reasons)}). "
            f"Re-executed {retries}x -> {vote_status}."
        ),
    }
    return {
        "recovered_output": recovered_output,
        "alert_log": alert_log,
    }
