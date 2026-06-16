# src/visualizer.py
"""
HUD renderer – draws all overlays, landmarks, EAR bars, and
the fatigue gauge onto the live frame.
"""

from __future__ import annotations

import cv2
import numpy as np
import time
from typing import Optional

from config import settings as cfg
from utils  import (
    LEFT_EYE_IDX, RIGHT_EYE_IDX, AlertSystem
)

try:
    from src.detector import DetectionResult
except ImportError:
    from detector import DetectionResult


# Colour palette (BGR)
C_WHITE   = (255, 255, 255)
C_GREEN   = ( 50, 205,  50)
C_YELLOW  = (  0, 200, 255)
C_ORANGE  = (  0, 140, 255)
C_RED     = (  0,   0, 220)
C_CYAN    = (255, 200,   0)
C_GRAY    = (150, 150, 150)
C_BLACK   = (  0,   0,   0)


class HUDRenderer:
    """Stateless renderer – all drawing methods are pure functions."""

    # ── Main entry point ─────────────────────────────────────────────────

    @staticmethod
    def render(frame: np.ndarray, result: DetectionResult) -> np.ndarray:
        """Apply all HUD elements and return the annotated frame."""
        h, w = frame.shape[:2]

        # Alert overlay (background border)
        if result.alert_level == AlertSystem.LEVEL_WARNING:
            AlertSystem.overlay_warning(frame, "⚠  DROWSINESS WARNING", level=1)
        elif result.alert_level == AlertSystem.LEVEL_DANGER:
            AlertSystem.overlay_warning(frame, "🚨  DANGER – PULL OVER!", level=2)

        if result.face_detected and result.landmarks is not None:
            lm = result.landmarks

            # Face bounding box
            if result.face_rect:
                x1, y1, x2, y2 = result.face_rect
                HUDRenderer._draw_face_box(frame, x1, y1, x2, y2,
                                           result.alert_level)

            # Landmarks
            if cfg.SHOW_LANDMARKS:
                HUDRenderer._draw_landmarks(frame, lm, result)

            # Head pose axes
            if cfg.SHOW_HEAD_AXES and result.rvec is not None:
                fh, fw = frame.shape[:2]
                focal  = fw
                cam_mtx = np.array([
                    [focal, 0, fw / 2],
                    [0, focal, fh / 2],
                    [0, 0, 1]
                ], dtype=np.float64)
                draw_head_pose_axes_safe(frame, result.rvec, result.tvec,
                                         cam_mtx)

        # Info panel (top-left)
        HUDRenderer._draw_info_panel(frame, result)

        # Fatigue gauge (right side)
        HUDRenderer._draw_fatigue_gauge(frame, result.fatigue_score)

        # EAR bars (bottom-left)
        HUDRenderer._draw_ear_bars(frame, result)

        # FPS (top-right)
        cv2.putText(frame, f"FPS: {result.fps:.1f}",
                    (w - 120, 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, C_GRAY, 1, cv2.LINE_AA)

        return frame

    # ── Sub-renderers ─────────────────────────────────────────────────────

    @staticmethod
    def _draw_face_box(frame, x1, y1, x2, y2, alert_level):
        color = [C_GREEN, C_YELLOW, C_RED][alert_level]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    @staticmethod
    def _draw_landmarks(frame, lm, result: DetectionResult):
        # All 68 points – tiny gray dots
        for (x, y) in lm.astype(int):
            cv2.circle(frame, (x, y), 1, C_GRAY, -1)

        # Highlight eyes
        eye_color = C_RED if result.eyes_closed else C_GREEN
        for idx in LEFT_EYE_IDX + RIGHT_EYE_IDX:
            cv2.circle(frame, tuple(lm[idx].astype(int)), 2, eye_color, -1)

        # Draw eye contours
        for eye_idx in [LEFT_EYE_IDX, RIGHT_EYE_IDX]:
            pts = lm[eye_idx].astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(frame, [pts], True, eye_color, 1, cv2.LINE_AA)

    @staticmethod
    def _draw_info_panel(frame, result: DetectionResult):
        h, w = frame.shape[:2]
        panel_w = 230
        panel_h = 200
        overlay = frame.copy()
        cv2.rectangle(overlay, (8, 8), (8 + panel_w, 8 + panel_h),
                      C_BLACK, -1)
        cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)

        lines = [
            ("DROWSINESS DETECTOR", C_CYAN, 0.55, True),
            (f"EAR (raw)  : {result.ear_avg:.3f}",   C_WHITE, 0.48, False),
            (f"EAR (filt) : {result.ear_filtered:.3f}", C_GREEN if result.ear_filtered > cfg.EAR_THRESHOLD else C_RED, 0.48, False),
            (f"MAR (yawn) : {result.mar:.3f}",
             C_ORANGE if result.yawning else C_WHITE, 0.48, False),
            (f"Pitch: {result.pitch:+.1f}°  Yaw: {result.yaw:+.1f}°",
             C_YELLOW if result.head_nodding else C_WHITE, 0.44, False),
            (f"Eye closed: {result.eye_close_frames:3d} fr",
             C_RED if result.eyes_closed else C_WHITE, 0.48, False),
            (f"Yawn fr  : {result.yawn_frames:3d}",
             C_ORANGE if result.yawning else C_WHITE, 0.48, False),
            (f"Fatigue  : {result.fatigue_score:5.1f} / 100",
             _fatigue_color(result.fatigue_score), 0.50, False),
        ]

        y = 28
        for (text, color, scale, bold) in lines:
            thickness = 2 if bold else 1
            cv2.putText(frame, text, (14, y),
                        cv2.FONT_HERSHEY_SIMPLEX, scale, color,
                        thickness, cv2.LINE_AA)
            y += 22

    @staticmethod
    def _draw_fatigue_gauge(frame, score: float):
        h, w = frame.shape[:2]
        gx, gy = w - 40, 40
        gw, gh = 20, int(h * 0.55)

        # Background
        cv2.rectangle(frame, (gx, gy), (gx + gw, gy + gh), C_GRAY, 1)

        # Fill
        fill_h = int(gh * (score / 100.0))
        if fill_h > 0:
            fill_color = _fatigue_color(score)
            cv2.rectangle(frame, (gx + 1, gy + gh - fill_h),
                          (gx + gw - 1, gy + gh), fill_color, -1)

        # Threshold markers
        for thresh, label, color in [
            (cfg.FATIGUE_WARN_THRESH,  "W", C_YELLOW),
            (cfg.FATIGUE_ALERT_THRESH, "D", C_RED),
        ]:
            ty = gy + gh - int(gh * (thresh / 100.0))
            cv2.line(frame, (gx - 5, ty), (gx + gw + 5, ty), color, 1)
            cv2.putText(frame, label, (gx + gw + 7, ty + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

        cv2.putText(frame, "RISK", (gx - 2, gy - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, C_GRAY, 1)

    @staticmethod
    def _draw_ear_bars(frame, result: DetectionResult):
        h, w = frame.shape[:2]
        bx, by = 10, h - 80
        bar_w, bar_h = 60, 60
        gap = 10

        for i, (ear_val, label) in enumerate([
            (result.ear_left,  "L-EYE"),
            (result.ear_right, "R-EYE"),
            (result.ear_filtered, "FILT"),
        ]):
            x = bx + i * (bar_w + gap)
            ratio = min(ear_val / 0.4, 1.0)
            fill_h = int(bar_h * ratio)
            color  = C_RED if ear_val < cfg.EAR_THRESHOLD else C_GREEN

            cv2.rectangle(frame, (x, by), (x + bar_w, by + bar_h), C_GRAY, 1)
            if fill_h > 0:
                cv2.rectangle(frame, (x + 1, by + bar_h - fill_h),
                              (x + bar_w - 1, by + bar_h), color, -1)
            cv2.putText(frame, label, (x, by + bar_h + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, C_GRAY, 1)
            cv2.putText(frame, f"{ear_val:.2f}", (x, by - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _fatigue_color(score: float):
    if score >= cfg.FATIGUE_ALERT_THRESH:
        return C_RED
    if score >= cfg.FATIGUE_WARN_THRESH:
        return C_ORANGE
    return C_GREEN


def draw_head_pose_axes_safe(frame, rvec, tvec, camera_matrix):
    try:
        dist_coeffs = np.zeros((4, 1))
        length = 50.0
        axis   = np.float32([[length, 0, 0], [0, length, 0], [0, 0, length]])
        nose   = np.float32([[0, 0, 0]])

        nose_pt, _  = cv2.projectPoints(nose,  rvec, tvec, camera_matrix, dist_coeffs)
        end_pts, _  = cv2.projectPoints(axis,  rvec, tvec, camera_matrix, dist_coeffs)

        p0 = tuple(nose_pt[0].ravel().astype(int))
        colors = [(0, 0, 200), (0, 200, 0), (200, 0, 0)]
        for i, c in enumerate(colors):
            p1 = tuple(end_pts[i].ravel().astype(int))
            cv2.arrowedLine(frame, p0, p1, c, 2, tipLength=0.25)
    except Exception:
        pass
