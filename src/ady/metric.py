"""Official competition metric: trip-weighted RMSE.

score = sqrt( sum_i w_i * (y_i - yhat_i)^2 / sum_i w_i ),  w_i = 1 / n_segments_i
Predictions below 0 are scored as 0 (competition rules).
Source: specs/competition_intelligence.md §3.
"""

from __future__ import annotations

import numpy as np


def segment_weights(n_segments) -> np.ndarray:
    n = np.asarray(n_segments, dtype=float)
    if np.any(~np.isfinite(n)) or np.any(n < 1):
        raise ValueError("n_segments must be finite and >= 1")
    return 1.0 / n


def weighted_rmse(y_true, y_pred, n_segments) -> float:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    if y.shape != p.shape or y.ndim != 1:
        raise ValueError(f"shape mismatch: {y.shape} vs {p.shape}")
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(p)):
        raise ValueError("non-finite values in y_true or y_pred")
    w = segment_weights(n_segments)
    if w.shape != y.shape:
        raise ValueError("n_segments length mismatch")
    p = np.clip(p, 0.0, None)  # platform treats negatives as 0
    return float(np.sqrt(np.sum(w * (y - p) ** 2) / np.sum(w)))
