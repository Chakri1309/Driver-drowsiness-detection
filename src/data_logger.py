# src/data_logger.py
"""
CSV-based session logger.
Writes one row per frame with all signals for post-analysis.
"""

from __future__ import annotations

import csv
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

COLUMNS = [
    "timestamp", "fps",
    "ear_left", "ear_right", "ear_avg", "ear_filtered",
    "mar", "brow_ratio",
    "pitch", "yaw", "roll",
    "eyes_closed", "yawning", "head_nodding",
    "eye_close_frames", "yawn_frames", "head_nod_frames",
    "fatigue_score", "alert_level",
]


class SessionLogger:
    """Logs detection results to a timestamped CSV file."""

    def __init__(self, log_dir: str = "logs"):
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._path = Path(log_dir) / f"session_{ts}.csv"
        self._fh   = open(self._path, "w", newline="")
        self._writer = csv.DictWriter(self._fh, fieldnames=COLUMNS)
        self._writer.writeheader()
        self._rows = 0
        logger.info(f"Session log started: {self._path}")

    def log(self, result) -> None:
        row = {col: getattr(result, col, "") for col in COLUMNS}
        self._writer.writerow(row)
        self._rows += 1
        if self._rows % 300 == 0:    # flush every ~10 s at 30 fps
            self._fh.flush()

    def close(self) -> str:
        self._fh.flush()
        self._fh.close()
        logger.info(f"Session log closed ({self._rows} frames): {self._path}")
        return str(self._path)

    @property
    def path(self) -> str:
        return str(self._path)
