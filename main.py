#!/usr/bin/env python3
# main.py
"""
Real-Time Driver Drowsiness Detection System
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Usage:
    python main.py                        # webcam (default)
    python main.py --source 0             # explicit webcam index
    python main.py --source video.mp4     # video file
    python main.py --no-display           # headless (log only)
    python main.py --no-log               # skip CSV logging
    python main.py --record output.avi    # save annotated video

Controls (while window is active):
    Q  – quit
    R  – reset detector state
    S  – save current frame screenshot
    L  – toggle landmark display
    H  – toggle head-pose axes
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import cv2

from config import settings as cfg
from src    import DrowsinessDetector, HUDRenderer, SessionLogger

logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s  %(levelname)-8s  %(name)s: %(message)s",
    datefmt = "%H:%M:%S",
)
logger = logging.getLogger("main")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Real-Time Driver Drowsiness Detection"
    )
    parser.add_argument("--source",     default=str(cfg.CAMERA_INDEX),
                        help="Camera index or video file path")
    parser.add_argument("--model",      default=cfg.LANDMARK_MODEL_PATH,
                        help="Path to dlib 68-point landmark model")
    parser.add_argument("--no-display", action="store_true",
                        help="Run headless (no GUI window)")
    parser.add_argument("--no-log",     action="store_true",
                        help="Disable CSV session logging")
    parser.add_argument("--record",     default=None,
                        help="Save annotated output video to this path")
    parser.add_argument("--width",      type=int, default=cfg.FRAME_WIDTH)
    parser.add_argument("--height",     type=int, default=cfg.FRAME_HEIGHT)
    return parser.parse_args()


def open_capture(source: str) -> cv2.VideoCapture:
    """Open webcam or video file and configure resolution."""
    try:
        idx = int(source)
        cap = cv2.VideoCapture(idx)
    except ValueError:
        cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        logger.error(f"Cannot open video source: {source}")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  cfg.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS,          cfg.FPS_TARGET)
    return cap


def main():
    args = parse_args()

    # ── Detector ──────────────────────────────────────────────────────────
    logger.info("Initialising DrowsinessDetector …")
    try:
        detector = DrowsinessDetector(landmark_model_path=args.model)
    except FileNotFoundError as e:
        logger.error(str(e))
        sys.exit(1)

    # ── Camera ────────────────────────────────────────────────────────────
    logger.info(f"Opening video source: {args.source}")
    cap = open_capture(args.source)

    # ── Optional logger ───────────────────────────────────────────────────
    session_log = None if args.no_log else SessionLogger(cfg.LOG_DIR)

    # ── Optional video writer ─────────────────────────────────────────────
    writer = None
    if args.record:
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        writer = cv2.VideoWriter(
            args.record, fourcc, cfg.FPS_TARGET,
            (args.width, args.height)
        )
        logger.info(f"Recording to {args.record}")

    # ── Main loop ─────────────────────────────────────────────────────────
    logger.info("Detection running. Press Q to quit, R to reset, S to screenshot.")
    screenshot_idx = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                logger.info("End of stream.")
                break

            frame = cv2.resize(frame, (args.width, args.height))

            # ── Detection ─────────────────────────────────────────────────
            result = detector.process_frame(frame)

            # ── HUD ───────────────────────────────────────────────────────
            annotated = HUDRenderer.render(frame.copy(), result)

            # ── Log ───────────────────────────────────────────────────────
            if session_log:
                session_log.log(result)

            # ── Write ─────────────────────────────────────────────────────
            if writer:
                writer.write(annotated)

            # ── Display ───────────────────────────────────────────────────
            if not args.no_display:
                cv2.imshow("Driver Drowsiness Detection", annotated)
                key = cv2.waitKey(1) & 0xFF

                if key == ord('q'):
                    logger.info("Quit requested.")
                    break
                elif key == ord('r'):
                    detector.reset()
                    logger.info("Detector reset.")
                elif key == ord('s'):
                    fn = f"screenshot_{screenshot_idx:04d}.jpg"
                    cv2.imwrite(fn, annotated)
                    logger.info(f"Saved screenshot: {fn}")
                    screenshot_idx += 1
                elif key == ord('l'):
                    cfg.SHOW_LANDMARKS = not cfg.SHOW_LANDMARKS
                elif key == ord('h'):
                    cfg.SHOW_HEAD_AXES = not cfg.SHOW_HEAD_AXES
            else:
                # Headless – print summary every 30 frames
                if result.fps > 0 and int(time.time()) % 2 == 0:
                    status = ["NORMAL", "WARNING", "DANGER"][result.alert_level]
                    print(f"[{status:7s}] EAR={result.ear_filtered:.3f}  "
                          f"MAR={result.mar:.3f}  "
                          f"Fatigue={result.fatigue_score:5.1f}  "
                          f"FPS={result.fps:.1f}", flush=True)

    except KeyboardInterrupt:
        logger.info("Interrupted.")
    finally:
        cap.release()
        if writer:
            writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()
        if session_log:
            log_path = session_log.close()
            logger.info(f"Session data saved to: {log_path}")

    logger.info("Done.")


if __name__ == "__main__":
    main()
