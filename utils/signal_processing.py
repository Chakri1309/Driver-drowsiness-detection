# utils/signal_processing.py
"""
Temporal signal smoothing utilities for EAR / MAR time-series.
"""

from collections import deque
import numpy as np


class RollingStats:
    """
    Maintains a fixed-size rolling window and provides
    mean, std, min, max, and a z-score for anomaly detection.
    """

    def __init__(self, window: int = 30):
        self.window  = window
        self._buffer = deque(maxlen=window)

    def push(self, value: float) -> None:
        self._buffer.append(value)

    def mean(self) -> float:
        return float(np.mean(self._buffer)) if self._buffer else 0.0

    def std(self) -> float:
        return float(np.std(self._buffer)) if len(self._buffer) > 1 else 0.0

    def z_score(self, value: float) -> float:
        """How many std-devs is `value` below the rolling mean."""
        s = self.std()
        if s < 1e-6:
            return 0.0
        return (self.mean() - value) / s    # positive → value < mean

    def is_ready(self, min_samples: int = 10) -> bool:
        return len(self._buffer) >= min_samples

    def percentile(self, p: float) -> float:
        if not self._buffer:
            return 0.0
        return float(np.percentile(list(self._buffer), p))


class ExponentialSmoothing:
    """
    Simple exponential smoothing  s[t] = α·x[t] + (1−α)·s[t−1]
    Fast response at high α; more smoothing at low α.
    """

    def __init__(self, alpha: float = 0.3):
        assert 0.0 < alpha <= 1.0
        self.alpha = alpha
        self._state = None

    def update(self, value: float) -> float:
        if self._state is None:
            self._state = value
        else:
            self._state = self.alpha * value + (1.0 - self.alpha) * self._state
        return float(self._state)

    def reset(self):
        self._state = None


class TemporalBuffer:
    """
    A rolling frame counter that tracks how many consecutive frames
    a condition (e.g. EAR < threshold) has been True.
    """

    def __init__(self):
        self._count = 0
        self._total = 0

    def tick(self, condition: bool) -> int:
        """
        Update the counter.

        Args:
            condition : True if the state is active this frame

        Returns:
            Number of consecutive frames condition has been True
        """
        if condition:
            self._count += 1
            self._total += 1
        else:
            self._count = 0
        return self._count

    @property
    def consecutive(self) -> int:
        return self._count

    @property
    def total(self) -> int:
        return self._total

    def reset(self):
        self._count = 0
        self._total = 0
