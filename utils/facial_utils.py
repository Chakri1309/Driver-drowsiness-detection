# utils/facial_utils.py
"""
Facial feature extraction utilities.

Landmarks follow the 68-point dlib convention:
    36-41 : left eye
    42-47 : right eye
    48-67 : mouth (inner: 60-67)
    17-21 : left eyebrow
    22-26 : right eyebrow
    27-35 : nose
"""

import numpy as np
from scipy.spatial import distance as dist
from typing import Tuple, List


# ─── Index maps ──────────────────────────────────────────────────────────────
LEFT_EYE_IDX  = list(range(36, 42))   # 6 points
RIGHT_EYE_IDX = list(range(42, 48))
MOUTH_IDX     = list(range(48, 68))   # 20 points
INNER_MOUTH   = list(range(60, 68))
NOSE_IDX      = list(range(27, 36))
L_BROW_IDX    = list(range(17, 22))
R_BROW_IDX    = list(range(22, 27))

# Head pose – 6 canonical 3-D model points (mm)
MODEL_POINTS_3D = np.array([
    (  0.0,    0.0,    0.0),   # nose tip          [30]
    (  0.0,  -330.0, -65.0),   # chin              [8]
    (-225.0,  170.0, -135.0),  # left eye corner   [36]
    ( 225.0,  170.0, -135.0),  # right eye corner  [45]
    (-150.0, -150.0, -125.0),  # left mouth corner [48]
    ( 150.0, -150.0, -125.0),  # right mouth corner[54]
], dtype=np.float64)

POSE_LANDMARK_IDX = [30, 8, 36, 45, 48, 54]


# ─── EAR ─────────────────────────────────────────────────────────────────────

def eye_aspect_ratio(eye: np.ndarray) -> float:
    """
    Compute Eye Aspect Ratio (EAR).

    EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)

    Args:
        eye : (6, 2) array of (x, y) landmark coordinates

    Returns:
        EAR scalar ∈ [0, ~0.4]
    """
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C + 1e-6)


def average_ear(landmarks: np.ndarray) -> Tuple[float, float, float]:
    """
    Returns (left_ear, right_ear, avg_ear).
    """
    l_ear = eye_aspect_ratio(landmarks[LEFT_EYE_IDX])
    r_ear = eye_aspect_ratio(landmarks[RIGHT_EYE_IDX])
    return l_ear, r_ear, (l_ear + r_ear) / 2.0


# ─── MAR (Mouth Aspect Ratio / Yawn) ─────────────────────────────────────────

def mouth_aspect_ratio(landmarks: np.ndarray) -> float:
    """
    MAR = vertical opening / horizontal width of the mouth.
    Uses inner mouth landmarks (60-67) for better yawn sensitivity.
    """
    mouth = landmarks[INNER_MOUTH]
    # Vertical distances
    A = dist.euclidean(mouth[2], mouth[6])   # 62-66
    B = dist.euclidean(mouth[3], mouth[5])   # 63-65
    # Horizontal distance
    C = dist.euclidean(mouth[0], mouth[4])   # 60-64
    return (A + B) / (2.0 * C + 1e-6)


# ─── Brow-Eye Distance (fatigue indicator) ───────────────────────────────────

def brow_eye_ratio(landmarks: np.ndarray) -> float:
    """
    Ratio of brow-to-eye distance vs face height.
    Drooping eyelids → decreasing ratio.
    """
    l_brow_center = landmarks[L_BROW_IDX].mean(axis=0)
    r_brow_center = landmarks[R_BROW_IDX].mean(axis=0)
    l_eye_center  = landmarks[LEFT_EYE_IDX].mean(axis=0)
    r_eye_center  = landmarks[RIGHT_EYE_IDX].mean(axis=0)

    brow_eye_dist = (dist.euclidean(l_brow_center, l_eye_center) +
                     dist.euclidean(r_brow_center, r_eye_center)) / 2.0
    face_height   = dist.euclidean(landmarks[8],  landmarks[27])   # chin-to-nose
    return brow_eye_dist / (face_height + 1e-6)


# ─── Head Pose ────────────────────────────────────────────────────────────────

def estimate_head_pose(
    landmarks: np.ndarray,
    frame_w: int,
    frame_h: int
) -> Tuple[float, float, float, np.ndarray, np.ndarray]:
    """
    Estimate head pitch, yaw, roll using solvePnP.

    Returns:
        pitch, yaw, roll (degrees), rotation_vector, translation_vector
    """
    import cv2

    focal_length = frame_w
    center       = (frame_w / 2, frame_h / 2)
    camera_matrix = np.array([
        [focal_length, 0,            center[0]],
        [0,            focal_length, center[1]],
        [0,            0,            1        ]
    ], dtype=np.float64)
    dist_coeffs = np.zeros((4, 1))   # Assume no lens distortion

    image_points = np.array(
        [landmarks[i] for i in POSE_LANDMARK_IDX], dtype=np.float64
    )

    success, rvec, tvec = cv2.solvePnP(
        MODEL_POINTS_3D, image_points,
        camera_matrix, dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        return 0.0, 0.0, 0.0, np.zeros((3, 1)), np.zeros((3, 1))

    rmat, _ = cv2.Rodrigues(rvec)
    proj_mat = np.hstack([rmat, tvec])
    _, _, _, _, _, _, euler = cv2.decomposeProjectionMatrix(proj_mat)

    euler = np.array(euler).flatten()
    pitch = float(euler[0])
    yaw   = float(euler[1])
    roll  = float(euler[2])

    return pitch, yaw, roll, rvec, tvec


def draw_head_pose_axes(
    frame, rvec, tvec, camera_matrix, dist_coeffs, length: float = 50.0
):
    """Project 3-D axes onto the frame for visual feedback."""
    import cv2

    axis = np.float32([
        [length, 0, 0],
        [0, length, 0],
        [0, 0, length],
    ])
    nose_end_2d, _ = cv2.projectPoints(
        axis, rvec, tvec, camera_matrix, dist_coeffs
    )

    nose_tip_2d, _ = cv2.projectPoints(
        np.array([[0.0, 0.0, 0.0]]),
        rvec, tvec, camera_matrix, dist_coeffs
    )
    p0 = tuple(nose_tip_2d[0].ravel().astype(int))
    colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0)]   # X=red, Y=green, Z=blue

    for i, color in enumerate(colors):
        p1 = tuple(nose_end_2d[i].ravel().astype(int))
        cv2.arrowedLine(frame, p0, p1, color, 2, tipLength=0.2)

    return frame


# ─── Landmark array helper ────────────────────────────────────────────────────

def shape_to_np(shape, dtype=np.float32) -> np.ndarray:
    """Convert dlib full_object_detection → (68, 2) NumPy array."""
    coords = np.zeros((68, 2), dtype=dtype)
    for i in range(68):
        coords[i] = (shape.part(i).x, shape.part(i).y)
    return coords