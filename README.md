# 🚗 Real-Time Driver Drowsiness Detection System

**Python · OpenCV · dlib · Kalman Filter · scikit-learn**

A production-grade computer vision pipeline that detects early signs of driver fatigue in real time using facial landmarks, Eye Aspect Ratio (EAR), yawn detection, and head pose estimation — with Kalman filtering to suppress false positives.

---

## Table of Contents

1. [System Architecture](#architecture)
2. [Project Structure](#structure)
3. [Step-by-Step Setup](#setup)
4. [Running the System](#running)
5. [Configuration Tuning](#config)
6. [How It Works](#how-it-works)
7. [Testing](#testing)
8. [Post-Session Analysis](#analysis)
9. [Troubleshooting](#troubleshooting)

---

## System Architecture <a name="architecture"></a>

```
Live Camera Frame
       │
       ▼
┌─────────────────────────────────────────────────────────────┐
│                    DETECTION PIPELINE                        │
│                                                             │
│  Frame → dlib HOG Face Detector → 68-Point Landmarks       │
│                ↓                         ↓                  │
│         Head Pose (PnP)          EAR + MAR Computation      │
│         Pitch / Yaw / Roll       Left & Right Eyes          │
│                ↓                         ↓                  │
│         ┌──────────────────────────────────┐               │
│         │   Adaptive Kalman Filter (EAR)   │               │
│         │   Exponential Smoother           │               │
│         │   Rolling Baseline Stats         │               │
│         └──────────────────────────────────┘               │
│                            ↓                                │
│              Temporal Counters (consecutive frames)         │
│                            ↓                                │
│              Composite Fatigue Score (0–100)                │
│                            ↓                                │
│           Normal → Warning (30) → Danger (60)              │
└─────────────────────────────────────────────────────────────┘
       │
       ▼
 HUD Overlay + Audio Alert + CSV Logger
```

---

## Project Structure <a name="structure"></a>

```
drowsiness_detection/
│
├── main.py                      # Entry point – run this
├── setup.py
├── requirements.txt
│
├── config/
│   └── settings.py              # All tunable parameters
│
├── src/
│   ├── detector.py              # DrowsinessDetector class
│   ├── visualizer.py            # HUD renderer
│   └── data_logger.py           # CSV session logger
│
├── utils/
│   ├── kalman_filter.py         # 1-D Kalman + Adaptive variant
│   ├── signal_processing.py     # Rolling stats, EMA, temporal buffer
│   ├── facial_utils.py          # EAR, MAR, head pose, landmarks
│   └── alert_system.py          # Audio + visual alerts
│
├── scripts/
│   ├── download_model.py        # Downloads dlib model (~100 MB)
│   └── analyze_session.py       # Post-session matplotlib plots
│
├── models/                      # dlib .dat model placed here
├── logs/                        # Auto-created CSV session logs
├── sounds/                      # Optional custom alert .wav files
│
└── tests/
    └── test_core.py             # pytest unit tests
```

---

## Step-by-Step Setup <a name="setup"></a>

### Step 1 – Prerequisites

| Requirement | Version |
|-------------|---------|
| Python      | 3.8 – 3.11 ✅ |
| pip         | latest |
| cmake       | required by dlib |
| C++ build tools | required by dlib |

**macOS:**
```bash
brew install cmake
xcode-select --install
```

**Ubuntu / Debian:**
```bash
sudo apt update
sudo apt install -y cmake build-essential libopenblas-dev liblapack-dev
sudo apt install -y libx11-dev libgtk-3-dev python3-dev
```

**Windows:**
- Install [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)
- Install [CMake](https://cmake.org/download/) and add to PATH
- Or use WSL2 with Ubuntu (recommended)

---

### Step 2 – Clone / Extract the project

```bash
cd ~/projects          # or wherever you keep code
# If cloning from git:
git clone https://github.com/yourname/drowsiness_detection.git
# Or just extract the zip
unzip drowsiness_detection.zip
cd drowsiness_detection
```

---

### Step 3 – Create a virtual environment

```bash
# Python 3 built-in venv (recommended)
python3 -m venv venv

# Activate it
# macOS / Linux:
source venv/bin/activate

# Windows CMD:
venv\Scripts\activate.bat

# Windows PowerShell:
venv\Scripts\Activate.ps1
```

You should see `(venv)` in your prompt.

---

### Step 4 – Install dependencies

```bash
pip install --upgrade pip wheel setuptools
pip install -r requirements.txt
```

> ⚠️ **dlib** takes 5–15 minutes to compile from source.  
> If compilation fails, try the pre-built wheel:  
> `pip install dlib --find-links https://github.com/jloh02/dlib/releases`  
> Or on Windows: `pip install dlib` (uses pre-built binary on Python 3.8–3.10)

---

### Step 5 – Download the dlib landmark model

```bash
python scripts/download_model.py
```

This downloads and decompresses `shape_predictor_68_face_landmarks.dat` (~99 MB)
into the `models/` folder.  The script shows a progress bar and verifies the checksum.

Alternatively, download manually:
```
http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2
```
Then extract to `models/shape_predictor_68_face_landmarks.dat`

---

### Step 6 – Run the unit tests

```bash
pytest tests/ -v
```

All tests should pass before running live detection.

---

## Running the System <a name="running"></a>

### Quick start (default webcam)

```bash
python main.py
```

### With a specific camera

```bash
python main.py --source 0    # built-in webcam
python main.py --source 1    # external USB camera
```

### With a video file

```bash
python main.py --source path/to/video.mp4
```

### Headless mode (no GUI, e.g. Raspberry Pi)

```bash
python main.py --no-display
```

### Record the annotated output

```bash
python main.py --record output_session.avi
```

### All options

```
python main.py --help

  --source     Camera index or video file path  [default: 0]
  --model      Path to dlib landmark .dat model
  --no-display Run headless (no GUI window)
  --no-log     Disable CSV session logging
  --record     Path to save annotated video
  --width      Frame width  [default: 640]
  --height     Frame height [default: 480]
```

### Keyboard controls (while window is open)

| Key | Action |
|-----|--------|
| `Q` | Quit |
| `R` | Reset detector / fatigue score |
| `S` | Save screenshot |
| `L` | Toggle landmark display |
| `H` | Toggle head-pose axes |

---

## Configuration Tuning <a name="config"></a>

Edit `config/settings.py` to tune the detector for your camera and lighting:

```python
# Lower EAR_THRESHOLD if you get too many false alerts
EAR_THRESHOLD = 0.25        # typical range: 0.20 – 0.28

# Increase EAR_CONSEC_FRAMES for fewer false positives (more lag)
EAR_CONSEC_FRAMES = 15      # typical range: 10 – 25

# Yawn sensitivity
MAR_THRESHOLD = 0.60        # typical range: 0.55 – 0.70

# Fatigue score weights
EYE_CLOSE_WEIGHT = 3.0
YAWN_WEIGHT      = 5.0
HEAD_NOD_WEIGHT  = 4.0

# Alert levels
FATIGUE_WARN_THRESH  = 30.0
FATIGUE_ALERT_THRESH = 60.0
```

**Calibration tip:** Run the system and watch the `EAR (filt)` reading when your
eyes are fully open.  Set `EAR_THRESHOLD` to about 75% of that baseline value.

---

## How It Works <a name="how-it-works"></a>

### 1. Eye Aspect Ratio (EAR)

```
EAR = (||p2-p6|| + ||p3-p5||) / (2 × ||p1-p4||)

p1 ─────────────── p4
     p2       p5
     p3       p6

Open eye  → EAR ≈ 0.25 – 0.35
Closed eye → EAR ≈ 0.0 – 0.12
```

### 2. Kalman Filtering

Raw EAR is noisy due to lighting changes, head movement, and camera jitter.
An Adaptive 1-D Kalman Filter tracks the true EAR state, with measurement
noise R auto-tuned from recent variance.  This removes high-frequency
false positive spikes without introducing much lag.

### 3. Mouth Aspect Ratio (MAR / Yawn Detection)

```
MAR = (||p62-p66|| + ||p63-p65||) / (2 × ||p60-p64||)
```
Uses inner mouth landmarks.  MAR > 0.60 sustained for 20+ frames = yawn.

### 4. Head Pose Estimation

`cv2.solvePnP` maps 6 canonical 3-D face model points to their 2-D image
coordinates to recover pitch (nodding), yaw (turning), and roll (tilting).
Pitch > 15° = head nod (microsleep indicator).

### 5. Composite Fatigue Score

```
score[t] = score[t-1] × 0.95         # exponential decay when alert
         + eye_weight  (if eyes closed)
         + yawn_weight (if yawning)
         + nod_weight  (if head nodding)
```

Score ≥ 30 → Warning  
Score ≥ 60 → Danger (alarm + red overlay)

---

## Post-Session Analysis <a name="analysis"></a>

Each session is logged to `logs/session_YYYYMMDD_HHMMSS.csv`.

Generate a 4-panel analysis plot:

```bash
python scripts/analyze_session.py logs/session_20241120_143022.csv

# Save plot as PNG instead of displaying:
python scripts/analyze_session.py logs/session_20241120_143022.csv --out report.png
```

The plot shows:
- EAR (raw + filtered) with eye-closed regions highlighted
- MAR with yawn regions highlighted
- Head pitch over time
- Composite fatigue score vs thresholds

---

## Testing <a name="testing"></a>

```bash
# Run all unit tests
pytest tests/ -v

# Run with coverage report
pip install pytest-cov
pytest tests/ --cov=utils --cov=src -v
```

---

## Troubleshooting <a name="troubleshooting"></a>

### `FileNotFoundError: dlib landmark model not found`
→ Run `python scripts/download_model.py`

### `dlib` build fails
→ See Step 4 above; ensure cmake and C++ tools are installed.  
→ Try pre-built wheel: `pip install dlib --find-links https://github.com/jloh02/dlib/releases`

### Camera not opening
→ Try `--source 1`, `--source 2`, etc.  
→ On Linux: `ls /dev/video*` to list devices.  
→ Ensure no other app is using the camera.

### Too many false alerts (eyes not closed but alarms fire)
→ Increase `EAR_THRESHOLD` slightly (try 0.22).  
→ Improve lighting (face should be evenly lit, no strong backlighting).

### Head pose axes look wrong / erratic
→ Ensure camera is roughly centred in front of the face.  
→ The focal length assumption (`focal = frame_width`) works best at ≥0.5 m distance.

### No audio alert
→ pygame audio requires a sound device. Check system audio settings.  
→ On headless servers this is expected – visual alerts still work.

---

## Performance

| Component         | Typical latency |
|-------------------|-----------------|
| Face detection    | 8 – 15 ms       |
| Landmark pred.    | 2 – 5 ms        |
| EAR + KF          | < 1 ms          |
| Head pose (PnP)   | < 1 ms          |
| HUD rendering     | 2 – 4 ms        |
| **Total**         | **~15 – 25 ms (40–66 fps)** |

Tested on: Intel Core i7-10th gen, Python 3.10, OpenCV 4.8.

---

## License

MIT License – free to use, modify, and distribute.
