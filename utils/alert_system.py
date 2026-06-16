# utils/alert_system.py
"""
Alert manager: handles audio + visual alerting with cooldown logic.
"""

import time
import logging
import os
import numpy as np
import cv2
from typing import Optional

logger = logging.getLogger(__name__)


class AlertSystem:
    """
    Three-level alert system:
      Level 0 – Normal     : no alert
      Level 1 – Warning    : yellow overlay + soft beep
      Level 2 – Danger     : red overlay + loud alarm
    """

    LEVEL_NORMAL  = 0
    LEVEL_WARNING = 1
    LEVEL_DANGER  = 2

    def __init__(self, cooldown_sec: float = 5.0,
                 sound_dir: str = "sounds"):
        self.cooldown_sec  = cooldown_sec
        self._last_alert_t = 0.0
        self._sound_dir    = sound_dir
        self._pygame_ok    = False
        self._init_audio()

    # ── Audio init ────────────────────────────────────────────────────────

    def _init_audio(self):
        try:
            import pygame
            pygame.mixer.init(frequency=22050, size=-16, channels=1, buffer=512)
            self._pygame_ok = True
            logger.info("Audio system initialised.")
        except Exception as e:
            logger.warning(f"Audio unavailable: {e}")

    def _play_beep(self, frequency: int = 880, duration_ms: int = 500,
                   volume: float = 0.8):
        """Synthesise a beep without needing an external sound file."""
        if not self._pygame_ok:
            return
        try:
            import pygame
            sample_rate = 22050
            n_samples   = int(sample_rate * duration_ms / 1000)
            t           = np.linspace(0, duration_ms / 1000, n_samples)
            wave        = (volume * 32767 *
                           np.sin(2 * np.pi * frequency * t)).astype(np.int16)
            sound       = pygame.sndarray.make_sound(wave)
            sound.play()
        except Exception as e:
            logger.debug(f"Beep failed: {e}")

    # ── Public API ────────────────────────────────────────────────────────

    def trigger(self, level: int) -> bool:
        """
        Trigger an alert at the given level, respecting cooldown.

        Returns:
            True if an alert was actually fired.
        """
        if level == self.LEVEL_NORMAL:
            return False

        now = time.time()
        if now - self._last_alert_t < self.cooldown_sec:
            return False     # still in cooldown

        self._last_alert_t = now

        if level == self.LEVEL_WARNING:
            self._play_beep(frequency=660, duration_ms=300, volume=0.5)
        elif level == self.LEVEL_DANGER:
            self._play_beep(frequency=880, duration_ms=800, volume=1.0)

        logger.info(f"Alert fired – level {level}")
        return True

    def in_cooldown(self) -> bool:
        return (time.time() - self._last_alert_t) < self.cooldown_sec

    # ── Visual overlays ───────────────────────────────────────────────────

    @staticmethod
    def overlay_warning(frame: np.ndarray,
                        message: str = "DROWSINESS WARNING",
                        level: int = 1) -> np.ndarray:
        """
        Draw a semi-transparent coloured border + bold message on `frame`.
        """
        h, w = frame.shape[:2]
        overlay = frame.copy()

        color = (0, 165, 255) if level == 1 else (0, 0, 255)  # orange / red

        # Border
        thickness = 8 if level == 1 else 14
        cv2.rectangle(overlay, (0, 0), (w - 1, h - 1), color, thickness)

        # Pulsing alpha (sinusoidal with wall-clock time)
        alpha = 0.3 + 0.15 * np.sin(time.time() * 6)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

        # Text
        font_scale = 1.2 if level == 1 else 1.6
        text_size, _ = cv2.getTextSize(
            message, cv2.FONT_HERSHEY_DUPLEX, font_scale, 2)
        tx = (w - text_size[0]) // 2
        ty = h - 30

        # Shadow
        cv2.putText(frame, message, (tx + 2, ty + 2),
                    cv2.FONT_HERSHEY_DUPLEX, font_scale, (0, 0, 0), 3)
        cv2.putText(frame, message, (tx, ty),
                    cv2.FONT_HERSHEY_DUPLEX, font_scale, color, 2)

        return frame
