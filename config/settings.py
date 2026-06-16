# config/settings.py
"""
Central configuration for the Drowsiness Detection System.
Tune these parameters based on your camera, lighting, and use-case.
"""

# ─────────────────────────────────────────────
# Camera / Video Source
# ─────────────────────────────────────────────
CAMERA_INDEX = 0          # 0 = default webcam; set path for video file
FRAME_WIDTH  = 640
FRAME_HEIGHT = 480
FPS_TARGET   = 30

# ─────────────────────────────────────────────
# dlib Landmark Model
# ─────────────────────────────────────────────
LANDMARK_MODEL_PATH = "models/shape_predictor_68_face_landmarks.dat"

# ─────────────────────────────────────────────
# Eye Aspect Ratio (EAR)
# ─────────────────────────────────────────────
EAR_THRESHOLD       = 0.25   # Below this → eye considered closed
EAR_CONSEC_FRAMES   = 15     # Consecutive low-EAR frames before alert
EAR_BLINK_FRAMES    = 4      # Short blinks (< this) are filtered as normal

# ─────────────────────────────────────────────
# Mouth Aspect Ratio (MAR) – Yawn Detection
# ─────────────────────────────────────────────
MAR_THRESHOLD       = 0.60   # Above this → yawn detected
MAR_CONSEC_FRAMES   = 20     # Frames yawn must persist

# ─────────────────────────────────────────────
# Head Pose Estimation
# ─────────────────────────────────────────────
PITCH_THRESHOLD     = 15.0   # degrees – head nodding forward
ROLL_THRESHOLD      = 20.0   # degrees – head tilting sideways
YAW_THRESHOLD       = 30.0   # degrees – head turning
HEAD_POSE_FRAMES    = 20     # Frames before head-pose alert

# ─────────────────────────────────────────────
# Kalman Filter (EAR smoothing)
# ─────────────────────────────────────────────
KALMAN_PROCESS_NOISE    = 1e-4
KALMAN_MEASURE_NOISE    = 1e-2
KALMAN_ERROR_COV        = 1.0

# ─────────────────────────────────────────────
# Temporal Signal Smoothing
# ─────────────────────────────────────────────
SMOOTH_WINDOW_SIZE  = 5      # Rolling average window for EAR

# ─────────────────────────────────────────────
# Fatigue Scoring
# ─────────────────────────────────────────────
FATIGUE_SCORE_DECAY = 0.95   # Score decays each frame without event
EYE_CLOSE_WEIGHT    = 3.0    # Weight added per closed-eye frame
YAWN_WEIGHT         = 5.0    # Weight added per yawn frame
HEAD_NOD_WEIGHT     = 4.0    # Weight added per head-nod frame
FATIGUE_WARN_THRESH = 30.0   # Score → WARNING level
FATIGUE_ALERT_THRESH= 60.0   # Score → ALERT level

# ─────────────────────────────────────────────
# Alert Cooldown (seconds)
# ─────────────────────────────────────────────
ALERT_COOLDOWN_SEC  = 5.0

# ─────────────────────────────────────────────
# Display & Logging
# ─────────────────────────────────────────────
SHOW_LANDMARKS      = True
SHOW_EAR_PLOT       = False   # Set True to show live EAR graph
SHOW_HEAD_AXES      = True
LOG_DIR             = "logs"
SOUND_DIR           = "sounds"
ALERT_SOUND_FILE    = "sounds/alert.wav"
