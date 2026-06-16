# src/detector.py
"""
DrowsinessDetector – core detection engine.

Pipeline per frame:
  1. Detect face (dlib HOG)
  2. Predict 68 landmarks
  3. Compute EAR → Kalman filter → rolling baseline
  4. Compute MAR (yawn)
  5. Estimate head pose (pitch / yaw / roll)
  6. Update fatigue score
  7. Return DetectionResult dataclass
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple

import cv2
import dlib
import numpy as np

from config import settings as cfg
from utils  import (
    AdaptiveKalmanFilter1D, RollingStats, ExponentialSmoothing,
    TemporalBuffer, average_ear, mouth_aspect_ratio, brow_eye_ratio,
    estimate_head_pose, draw_head_pose_axes, shape_to_np,
    LEFT_EYE_IDX, RIGHT_EYE_IDX, AlertSystem
)

logger = logging.getLogger(__name__)


# ─── Result dataclass ─────────────────────────────────────────────────────────

@dataclass
class DetectionResult:
    # Raw signals
    ear_left:   float = 0.0
    ear_right:  float = 0.0
    ear_avg:    float = 0.0
    ear_filtered: float = 0.0
    mar:        float = 0.0
    brow_ratio: float = 0.0
    pitch:      float = 0.0
    yaw:        float = 0.0
    roll:       float = 0.0

    # State flags
    eyes_closed:  bool = False
    yawning:      bool = False
    head_nodding: bool = False

    # Counters
    eye_close_frames: int = 0
    yawn_frames:      int = 0
    head_nod_frames:  int = 0

    # Fatigue score (0–100)
    fatigue_score: float = 0.0

    # Alert
    alert_level: int = 0     # 0=normal, 1=warning, 2=danger

    # Landmarks
    landmarks: Optional[np.ndarray] = None
    face_rect: Optional[tuple]      = None

    # Head pose vectors (for axis drawing)
    rvec: Optional[np.ndarray] = None
    tvec: Optional[np.ndarray] = None

    # Diagnostics
    fps:            float = 0.0
    face_detected:  bool  = False
    timestamp:      float = field(default_factory=time.time)


# ─── Detector ────────────────────────────────────────────────────────────────

class DrowsinessDetector:
    """
    Stateful detector object; call `process_frame(frame)` each iteration.
    """

    def __init__(self, landmark_model_path: Optional[str] = None):
        model_path = landmark_model_path or cfg.LANDMARK_MODEL_PATH

        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"dlib landmark model not found at '{model_path}'.\n"
                "Download it with:\n"
                "  python scripts/download_model.py\n"
                "or manually from:\n"
                "  http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
            )

        logger.info(f"Loading landmark model from {model_path}")
        self._detector  = dlib.get_frontal_face_detector()
        self._predictor = dlib.shape_predictor(model_path)

        # Signal processing
        self._kf          = AdaptiveKalmanFilter1D(
            process_noise    = cfg.KALMAN_PROCESS_NOISE,
            measurement_noise= cfg.KALMAN_MEASURE_NOISE,
            initial_error_cov= cfg.KALMAN_ERROR_COV
        )
        self._ear_smoother = ExponentialSmoothing(alpha=0.3)
        self._ear_stats    = RollingStats(window=90)   # ~3 s at 30 fps

        # Temporal counters
        self._eye_buf  = TemporalBuffer()
        self._yawn_buf = TemporalBuffer()
        self._nod_buf  = TemporalBuffer()

        # Fatigue score state
        self._fatigue_score: float = 0.0

        # Alert
        self._alert = AlertSystem(
            cooldown_sec = cfg.ALERT_COOLDOWN_SEC,
            sound_dir    = cfg.SOUND_DIR
        )

        # FPS tracking
        self._fps_t = time.time()
        self._fps   = 0.0
        self._frame_count = 0

    # ── Public API ────────────────────────────────────────────────────────

    def process_frame(self, frame: np.ndarray) -> DetectionResult:
        """
        Run the full detection pipeline on a single BGR frame.

        Args:
            frame : H×W×3 BGR image (from OpenCV)

        Returns:
            DetectionResult with all signals, flags, and fatigue score
        """
        self._frame_count += 1
        result = DetectionResult()

        # FPS
        now  = time.time()
        dt   = now - self._fps_t
        if dt >= 1.0:
            self._fps    = self._frame_count / dt
            self._frame_count = 0
            self._fps_t  = now
        result.fps = self._fps

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = frame.shape[:2]

        # ── Face detection ────────────────────────────────────────────────
        faces = self._detector(gray, 0)
        if not faces:
            # Decay fatigue score when no face is visible
            self._fatigue_score *= cfg.FATIGUE_SCORE_DECAY
            result.fatigue_score = self._fatigue_score
            return result

        # Use largest face
        face = max(faces, key=lambda r: r.width() * r.height())
        result.face_detected = True
        result.face_rect = (face.left(), face.top(),
                            face.right(), face.bottom())

        # ── Landmarks ─────────────────────────────────────────────────────
        shape = self._predictor(gray, face)
        lm    = shape_to_np(shape)
        result.landmarks = lm

        # ── EAR ───────────────────────────────────────────────────────────
        l_ear, r_ear, ear = average_ear(lm)
        ear_kf    = self._kf.update(ear)
        ear_smooth= self._ear_smoother.update(ear_kf)
        self._ear_stats.push(ear_smooth)

        result.ear_left     = float(l_ear)
        result.ear_right    = float(r_ear)
        result.ear_avg      = float(ear)
        result.ear_filtered = float(ear_smooth)

        # ── MAR (yawn) ────────────────────────────────────────────────────
        result.mar = float(mouth_aspect_ratio(lm))

        # ── Brow ratio ────────────────────────────────────────────────────
        result.brow_ratio = float(brow_eye_ratio(lm))

        # ── Head pose ─────────────────────────────────────────────────────
        pitch, yaw, roll, rvec, tvec = estimate_head_pose(lm, w, h)
        result.pitch = float(pitch)
        result.yaw   = float(yaw)
        result.roll  = float(roll)
        result.rvec  = rvec
        result.tvec  = tvec

        # ── State flags ───────────────────────────────────────────────────
        result.eyes_closed  = ear_smooth < cfg.EAR_THRESHOLD
        result.yawning      = result.mar > cfg.MAR_THRESHOLD
        result.head_nodding = abs(pitch) > cfg.PITCH_THRESHOLD

        # ── Temporal counters ─────────────────────────────────────────────
        result.eye_close_frames = self._eye_buf.tick(result.eyes_closed)
        result.yawn_frames      = self._yawn_buf.tick(result.yawning)
        result.head_nod_frames  = self._nod_buf.tick(result.head_nodding)

        # ── Fatigue score ─────────────────────────────────────────────────
        self._fatigue_score *= cfg.FATIGUE_SCORE_DECAY

        if result.eyes_closed:
            self._fatigue_score += cfg.EYE_CLOSE_WEIGHT
        if result.yawning:
            self._fatigue_score += cfg.YAWN_WEIGHT
        if result.head_nodding:
            self._fatigue_score += cfg.HEAD_NOD_WEIGHT

        # Clamp to [0, 100]
        self._fatigue_score = min(100.0, self._fatigue_score)
        result.fatigue_score = self._fatigue_score

        # ── Alert level ───────────────────────────────────────────────────
        if self._fatigue_score >= cfg.FATIGUE_ALERT_THRESH:
            result.alert_level = AlertSystem.LEVEL_DANGER
        elif self._fatigue_score >= cfg.FATIGUE_WARN_THRESH:
            result.alert_level = AlertSystem.LEVEL_WARNING
        else:
            result.alert_level = AlertSystem.LEVEL_NORMAL

        # Also trigger immediate alert for long eye-closure
        if result.eye_close_frames >= cfg.EAR_CONSEC_FRAMES:
            result.alert_level = max(result.alert_level,
                                     AlertSystem.LEVEL_DANGER)

        self._alert.trigger(result.alert_level)

        return result

    def reset(self):
        """Reset all counters and state (e.g. driver change)."""
        self._kf.reset()
        self._ear_smoother.reset()
        self._ear_stats    = RollingStats(window=90)
        self._eye_buf.reset()
        self._yawn_buf.reset()
        self._nod_buf.reset()
        self._fatigue_score = 0.0
        logger.info("Detector state reset.")
