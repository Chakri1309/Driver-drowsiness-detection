# tests/test_core.py
"""
Unit tests for the core algorithms.
Run with:  pytest tests/ -v
"""

import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from utils.kalman_filter    import KalmanFilter1D, AdaptiveKalmanFilter1D
from utils.signal_processing import RollingStats, ExponentialSmoothing, TemporalBuffer


# ─── Kalman Filter ────────────────────────────────────────────────────────────

class TestKalmanFilter1D:

    def test_first_update_returns_measurement(self):
        kf = KalmanFilter1D()
        out = kf.update(0.30)
        assert out == pytest.approx(0.30, abs=1e-6)

    def test_smooths_spike(self):
        kf = KalmanFilter1D(process_noise=1e-5, measurement_noise=0.1)
        # warm up
        for _ in range(20):
            kf.update(0.30)
        # sudden spike
        out = kf.update(0.10)
        # should NOT jump all the way to 0.10
        assert out > 0.15

    def test_converges_to_constant(self):
        kf  = KalmanFilter1D()
        val = 0.28
        for _ in range(50):
            out = kf.update(val)
        assert out == pytest.approx(val, abs=0.005)

    def test_reset_reinitialises(self):
        kf = KalmanFilter1D()
        kf.update(0.25)
        kf.reset()
        assert kf.x is None
        out = kf.update(0.35)
        assert out == pytest.approx(0.35, abs=1e-6)

    def test_adaptive_variant_updates_noise(self):
        akf = AdaptiveKalmanFilter1D(adapt_window=5)
        vals = [0.30, 0.28, 0.31, 0.29, 0.30]
        outputs = [akf.update(v) for v in vals]
        # All outputs should be within a small range of the inputs
        for o, v in zip(outputs, vals):
            assert abs(o - v) < 0.05


# ─── Rolling Stats ────────────────────────────────────────────────────────────

class TestRollingStats:

    def test_mean_correct(self):
        rs = RollingStats(window=5)
        for v in [1, 2, 3, 4, 5]:
            rs.push(v)
        assert rs.mean() == pytest.approx(3.0)

    def test_window_evicts_old(self):
        rs = RollingStats(window=3)
        for v in [10, 20, 30, 1, 2, 3]:
            rs.push(v)
        assert rs.mean() == pytest.approx(2.0)

    def test_z_score_direction(self):
        rs = RollingStats(window=50)
        # Push values with natural variation so std > 0
        rng = [0.28, 0.30, 0.29, 0.31, 0.30] * 10
        for v in rng:
            rs.push(v)
        # EAR drops well below mean → positive z-score
        z = rs.z_score(0.15)
        assert z > 2.0

    def test_is_ready(self):
        rs = RollingStats(window=30)
        for i in range(9):
            rs.push(0.3)
        assert not rs.is_ready(10)
        rs.push(0.3)
        assert rs.is_ready(10)


# ─── Exponential Smoothing ────────────────────────────────────────────────────

class TestExponentialSmoothing:

    def test_cold_start(self):
        es = ExponentialSmoothing(alpha=0.5)
        assert es.update(0.4) == pytest.approx(0.4)

    def test_smooths(self):
        es = ExponentialSmoothing(alpha=0.1)
        for _ in range(100):
            es.update(0.30)
        # Feed a very different value; output should lag
        out = es.update(0.10)
        assert out > 0.25

    def test_reset(self):
        es = ExponentialSmoothing()
        es.update(0.5)
        es.reset()
        assert es._state is None


# ─── Temporal Buffer ──────────────────────────────────────────────────────────

class TestTemporalBuffer:

    def test_consecutive_counting(self):
        tb = TemporalBuffer()
        for _ in range(5):
            tb.tick(True)
        assert tb.consecutive == 5

    def test_reset_on_false(self):
        tb = TemporalBuffer()
        for _ in range(5):
            tb.tick(True)
        tb.tick(False)
        assert tb.consecutive == 0

    def test_total_accumulates(self):
        tb = TemporalBuffer()
        tb.tick(True)
        tb.tick(False)
        tb.tick(True)
        assert tb.total == 2

    def test_reset(self):
        tb = TemporalBuffer()
        for _ in range(10):
            tb.tick(True)
        tb.reset()
        assert tb.consecutive == 0 and tb.total == 0


# ─── EAR / MAR functions ─────────────────────────────────────────────────────

class TestFacialUtils:

    def _open_eye(self) -> np.ndarray:
        """Synthetic open-eye coords (EAR ≈ 0.30)."""
        return np.array([
            [0, 0], [1, 2], [3, 2],   # top row
            [4, 0], [3, -2], [1, -2]  # bottom row
        ], dtype=np.float32)

    def _closed_eye(self) -> np.ndarray:
        """Synthetic closed-eye coords (EAR ≈ 0.00)."""
        return np.array([
            [0, 0], [1, 0], [3, 0],
            [4, 0], [3, 0], [1, 0]
        ], dtype=np.float32)

    def test_ear_open(self):
        from utils.facial_utils import eye_aspect_ratio
        ear = eye_aspect_ratio(self._open_eye())
        assert ear > 0.20

    def test_ear_closed(self):
        from utils.facial_utils import eye_aspect_ratio
        ear = eye_aspect_ratio(self._closed_eye())
        assert ear < 0.05


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
