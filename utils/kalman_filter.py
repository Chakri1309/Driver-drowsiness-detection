# utils/kalman_filter.py
"""
1-D Kalman Filter for smoothing the Eye Aspect Ratio (EAR) signal.

Model:
    x[k] = x[k-1] + w[k]          (state: true EAR)
    z[k] = x[k]   + v[k]          (measurement)

where w ~ N(0, Q) process noise and v ~ N(0, R) measurement noise.
"""

import numpy as np


class KalmanFilter1D:
    """Lightweight scalar Kalman filter – no external dependencies needed."""

    def __init__(self, process_noise: float = 1e-4,
                 measurement_noise: float = 1e-2,
                 initial_error_cov: float = 1.0):
        """
        Args:
            process_noise       : Q – how fast the true EAR can change
            measurement_noise   : R – how noisy the raw EAR measurement is
            initial_error_cov   : P0 – initial uncertainty
        """
        self.Q  = process_noise
        self.R  = measurement_noise
        self.P  = initial_error_cov
        self.x  = None   # state estimate (initialised on first measurement)

    def update(self, measurement: float) -> float:
        """
        Feed a new EAR measurement, returns the filtered (smoothed) EAR.

        Args:
            measurement : raw EAR value

        Returns:
            Filtered EAR estimate
        """
        if self.x is None:          # cold-start: trust first measurement
            self.x = measurement
            return self.x

        # ── Predict ──────────────────────────────────────────────────────
        x_pred = self.x             # constant-velocity model (no change)
        P_pred = self.P + self.Q    # grow uncertainty

        # ── Update ───────────────────────────────────────────────────────
        K      = P_pred / (P_pred + self.R)          # Kalman gain
        self.x = x_pred + K * (measurement - x_pred) # state update
        self.P = (1.0 - K) * P_pred                  # covariance update

        return float(self.x)

    def reset(self):
        """Reset filter state (e.g. when switching camera)."""
        self.x = None
        self.P = 1.0


class AdaptiveKalmanFilter1D(KalmanFilter1D):
    """
    Kalman filter that adapts R based on recent measurement variance.
    Useful for scenes with changing lighting / motion blur.
    """

    def __init__(self, process_noise: float = 1e-4,
                 measurement_noise: float = 1e-2,
                 initial_error_cov: float = 1.0,
                 adapt_window: int = 10):
        super().__init__(process_noise, measurement_noise, initial_error_cov)
        self._window  = adapt_window
        self._history = []

    def update(self, measurement: float) -> float:
        self._history.append(measurement)
        if len(self._history) > self._window:
            self._history.pop(0)

        # Adapt R to recent variance so the filter stays responsive
        if len(self._history) >= 3:
            self.R = max(float(np.var(self._history)), 1e-5)

        return super().update(measurement)
