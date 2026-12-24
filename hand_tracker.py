"""MediaPipe hand landmark detection and gesture classification helpers.

This module wraps MediaPipe cleanly so the rest of the app only works with
simple pixel coordinates and named gestures.

Supported gestures:
  - DRAW          : Index finger only
  - STOP          : Two fingers (index + middle)
  - THREE_FINGERS : Three fingers (index + middle + ring)
  - OPEN_PALM     : All five fingers extended
  - FIST          : Closed fist (all four fingers curled, thumb not raised)
  - THUMBS_UP     : Thumb pointing upward with other four fingers curled
  - NONE          : Unrecognized / transitional hand pose

It supports both:
  1. Modern MediaPipe Tasks API (``mediapipe.tasks.python.vision.HandLandmarker``)
  2. Legacy MediaPipe Solutions API (``mp.solutions.hands``)
"""

from dataclasses import dataclass
import math
import urllib.request
import cv2
import numpy as np

from config import (
    DRAW_HAND_LANDMARKS,
    HAND_LANDMARKER_MODEL_PATH,
    HAND_LANDMARKER_MODEL_URL,
    MAX_NUM_HANDS,
    MIN_DETECTION_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
    MODELS_DIR,
)

# Landmark indices defined by MediaPipe's 21-point hand model.
INDEX_TIP = 8
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (0, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (0, 13), (13, 14), (14, 15), (15, 16), # Ring
    (0, 17), (17, 18), (18, 19), (19, 20), # Pinky
    (5, 9), (9, 13), (13, 17),             # Palm knuckles
]

# Human-readable labels for each detected gesture.
GESTURE_DRAW = "DRAW"
GESTURE_STOP = "STOP"
GESTURE_THREE_FINGERS = "THREE_FINGERS"
GESTURE_OPEN_PALM = "OPEN_PALM"
GESTURE_FIST = "FIST"
GESTURE_THUMBS_UP = "THUMBS_UP"
GESTURE_NONE = "NONE"

GESTURE_LABELS = {
    GESTURE_DRAW: "Index Finger (Draw)",
    GESTURE_STOP: "Two Fingers (Stop)",
    GESTURE_THREE_FINGERS: "Three Fingers (Color)",
    GESTURE_OPEN_PALM: "Open Palm (Clear)",
    GESTURE_FIST: "Closed Fist (Eraser)",
    GESTURE_THUMBS_UP: "Thumbs Up (Save)",
    GESTURE_NONE: "No Gesture",
}


@dataclass(frozen=True)
class HandResult:
    """Processed hand information for a single video frame."""

    landmarks: list[tuple[int, int]]  # 21 (x, y) pixel points
    fingers_up: list[bool]            # [thumb, index, middle, ring, pinky]
    gesture: str                      # One of the GESTURE_* constants

    @property
    def index_tip(self) -> tuple[int, int]:
        """Return the (x, y) pixel position of the index fingertip."""
        return self.landmarks[INDEX_TIP]

    @property
    def gesture_label(self) -> str:
        """Return a friendly display label for the detected gesture."""
        return GESTURE_LABELS.get(self.gesture, GESTURE_LABELS[GESTURE_NONE])

    @property
    def is_drawing_pose(self) -> bool:
        return self.gesture == GESTURE_DRAW

    @property
    def is_hover_pose(self) -> bool:
        return self.gesture == GESTURE_STOP

    @property
    def is_open_palm(self) -> bool:
        return self.gesture == GESTURE_OPEN_PALM

    @property
    def is_fist(self) -> bool:
        return self.gesture == GESTURE_FIST

    @property
    def is_three_fingers(self) -> bool:
        return self.gesture == GESTURE_THREE_FINGERS

    @property
    def is_thumbs_up(self) -> bool:
        return self.gesture == GESTURE_THUMBS_UP


def _distance(p1: tuple[int, int], p2: tuple[int, int]) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def detect_fingers_up(landmarks: list[tuple[int, int]]) -> list[bool]:
    """Determine which fingers are raised from 21 (x, y) pixel landmarks.

    Returns a list of five booleans: ``[thumb, index, middle, ring, pinky]``.
    """
    if len(landmarks) != 21:
        return [False, False, False, False, False]

    wrist = landmarks[0]
    thumb_ip = landmarks[3]
    thumb_tip = landmarks[4]
    index_mcp = landmarks[5]
    middle_mcp = landmarks[9]
    pinky_mcp = landmarks[17]

    palm_scale = max(1.0, _distance(wrist, middle_mcp))
    # Thumb check works for both left and right hands regardless of mirroring.
    thumb_extended = (
        _distance(thumb_tip, pinky_mcp) > _distance(thumb_ip, pinky_mcp) * 1.05
        and _distance(thumb_tip, index_mcp) > palm_scale * 0.40
    )

    # Other 4 fingers: raised when tip is higher than PIP joint AND farther from wrist.
    finger_specs = [(8, 6), (12, 10), (16, 14), (20, 18)]
    fingers = [thumb_extended]
    for tip_id, pip_id in finger_specs:
        tip_above_pip = landmarks[tip_id][1] < landmarks[pip_id][1]
        tip_farther = _distance(landmarks[tip_id], wrist) > _distance(landmarks[pip_id], wrist) * 1.02
        fingers.append(tip_above_pip and tip_farther)

    return fingers


def _are_four_fingers_curled(landmarks: list[tuple[int, int]]) -> bool:
    """Check whether index, middle, ring, and pinky are curled (orientation-safe).

    Using distances from the wrist works even when the hand is held sideways,
    such as during a thumbs-up gesture.
    """
    wrist = landmarks[0]
    finger_joints = [(8, 6, 5), (12, 10, 9), (16, 14, 13), (20, 18, 17)]
    for tip_id, pip_id, mcp_id in finger_joints:
        tip_dist = _distance(landmarks[tip_id], wrist)
        pip_dist = _distance(landmarks[pip_id], wrist)
        mcp_dist = _distance(landmarks[mcp_id], wrist)
        if tip_dist > pip_dist * 1.08 and tip_dist > mcp_dist * 1.25:
            return False
    return True


def _is_tight_fist(landmarks: list[tuple[int, int]]) -> bool:
    """Strict closed-fist check so pointing to draw never falsely triggers Eraser."""
    wrist = landmarks[0]
    middle_mcp = landmarks[9]
    palm_scale = max(1.0, _distance(wrist, middle_mcp))

    # Every one of the 4 fingers must be curled closely back past its PIP joint.
    finger_joints = [(8, 6, 5), (12, 10, 9), (16, 14, 13), (20, 18, 17)]
    for tip_id, pip_id, mcp_id in finger_joints:
        tip = landmarks[tip_id]
        pip = landmarks[pip_id]
        mcp = landmarks[mcp_id]
        if _distance(tip, wrist) > _distance(pip, wrist) * 1.03:
            return False
        # Tip must not stick well above its own knuckle (guards foreshortened pointing).
        if tip[1] < mcp[1] - palm_scale * 0.25:
            return False

    return True


def _is_index_pointing_clearly(landmarks: list[tuple[int, int]]) -> bool:
    """Fallback drawing detector when the index finger is tilted toward the camera."""
    wrist = landmarks[0]
    index_tip = landmarks[8]
    index_pip = landmarks[6]
    middle_mcp = landmarks[9]
    palm_scale = max(1.0, _distance(wrist, middle_mcp))

    other_tips_y = min(landmarks[12][1], landmarks[16][1], landmarks[20][1])
    index_highest = other_tips_y - index_tip[1] > palm_scale * 0.35
    return index_tip[1] < index_pip[1] and index_highest


def _is_thumbs_up_pose(landmarks: list[tuple[int, int]]) -> bool:
    """Detect a clear thumbs-up gesture (thumb pointing up, 4 fingers curled)."""
    if not _are_four_fingers_curled(landmarks):
        return False

    wrist = landmarks[0]
    thumb_mcp = landmarks[2]
    thumb_ip = landmarks[3]
    thumb_tip = landmarks[4]
    index_mcp = landmarks[5]
    middle_mcp = landmarks[9]

    palm_scale = max(1.0, _distance(wrist, middle_mcp))

    # Thumb must climb steadily upward: tip higher than IP, IP higher than MCP.
    thumb_rising = thumb_tip[1] < thumb_ip[1] < thumb_mcp[1]
    vertical_rise = thumb_mcp[1] - thumb_tip[1]
    horizontal_shift = abs(thumb_tip[0] - thumb_mcp[0])

    # Keep clear vertical dominance so sideways fists don't trigger Save.
    strongly_vertical = vertical_rise > horizontal_shift * 1.05 and vertical_rise > palm_scale * 0.42
    # Thumb tip should also sit clearly above the index knuckle.
    above_knuckle = thumb_tip[1] < index_mcp[1] - palm_scale * 0.18

    return thumb_rising and strongly_vertical and above_knuckle


def classify_gesture(landmarks: list[tuple[int, int]], fingers_up: list[bool] | None = None) -> str:
    """Classify the 21 hand landmarks into one of the supported GESTURE_* states."""
    if len(landmarks) != 21:
        return GESTURE_NONE

    if fingers_up is None:
        fingers_up = detect_fingers_up(landmarks)

    thumb_up, index_up, middle_up, ring_up, pinky_up = fingers_up

    # 1. Check thumbs-up first (orientation-safe for sideways hands).
    if _is_thumbs_up_pose(landmarks):
        return GESTURE_THUMBS_UP

    # 2. Open palm: all five fingers clearly extended.
    if thumb_up and index_up and middle_up and ring_up and pinky_up:
        return GESTURE_OPEN_PALM

    # 3. Three fingers: index, middle, ring up; pinky down (cycle colors).
    if index_up and middle_up and ring_up and not pinky_up:
        return GESTURE_THREE_FINGERS

    # 4. Two fingers: index + middle up; ring + pinky down (stop / hover).
    if index_up and middle_up and not ring_up and not pinky_up:
        return GESTURE_STOP

    # 5. Index finger only: draw / write (also tolerates slight forward tilt).
    if not middle_up and not ring_up and not pinky_up:
        if index_up or _is_index_pointing_clearly(landmarks):
            return GESTURE_DRAW

    # 6. Closed fist: strict check so tilted/foreshortened drawing never flips to Eraser.
    if not index_up and not middle_up and not ring_up and not pinky_up and _is_tight_fist(landmarks):
        return GESTURE_FIST

    return GESTURE_NONE


def ensure_hand_landmarker_model() -> str:
    """Download the official MediaPipe HandLandmarker model if missing."""
    if HAND_LANDMARKER_MODEL_PATH.exists():
        return str(HAND_LANDMARKER_MODEL_PATH)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading MediaPipe model to {HAND_LANDMARKER_MODEL_PATH}...")
    try:
        urllib.request.urlretrieve(HAND_LANDMARKER_MODEL_URL, HAND_LANDMARKER_MODEL_PATH)
    except Exception as exc:
        raise RuntimeError(
            "Could not download 'hand_landmarker.task'. Check your internet "
            "connection and try again, or place the file manually at:\n"
            f"  {HAND_LANDMARKER_MODEL_PATH}\n"
            f"Original error: {exc}"
        ) from exc
    print("Model downloaded successfully.")
    return str(HAND_LANDMARKER_MODEL_PATH)


def draw_landmarks_on_frame(frame: np.ndarray, landmarks: list[tuple[int, int]]) -> None:
    """Draw a clean, subtle skeleton overlay for hand tracking feedback."""
    for start_id, end_id in HAND_CONNECTIONS:
        cv2.line(frame, landmarks[start_id], landmarks[end_id], (170, 220, 170), 2, cv2.LINE_AA)
    for idx, point in enumerate(landmarks):
        color = (0, 255, 255) if idx == INDEX_TIP else (255, 255, 255)
        radius = 5 if idx == INDEX_TIP else 3
        cv2.circle(frame, point, radius, color, -1, cv2.LINE_AA)


class HandTracker:
    """Detects a single hand from webcam BGR frames using MediaPipe."""

    def __init__(
        self,
        max_num_hands: int = MAX_NUM_HANDS,
        min_detection_confidence: float = MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence: float = MIN_TRACKING_CONFIDENCE,
    ) -> None:
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise ImportError(
                "MediaPipe is not installed. Run 'pip install -r requirements.txt' "
                "inside your project virtual environment."
            ) from exc

        self._mp = mp
        self._use_solutions_api = hasattr(mp, "solutions") and hasattr(mp.solutions, "hands")
        self._timestamp_ms = 0

        if self._use_solutions_api:
            self._detector = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=max_num_hands,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self.api_name = "MediaPipe Solutions API"
        else:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            model_path = ensure_hand_landmarker_model()
            base_options = mp_python.BaseOptions(model_asset_path=model_path)
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.VIDEO,
                num_hands=max_num_hands,
                min_hand_detection_confidence=min_detection_confidence,
                min_hand_presence_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._detector = vision.HandLandmarker.create_from_options(options)
            self.api_name = "MediaPipe Tasks API (HandLandmarker)"

    def detect(self, bgr_frame: np.ndarray, draw: bool = DRAW_HAND_LANDMARKS) -> HandResult | None:
        """Analyze one BGR webcam frame and return the first detected hand."""
        height, width = bgr_frame.shape[:2]
        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)

        raw_landmarks = self._run_inference(rgb_frame)
        if not raw_landmarks:
            return None

        pixel_points = [
            (
                min(max(int(lm.x * width), 0), width - 1),
                min(max(int(lm.y * height), 0), height - 1),
            )
            for lm in raw_landmarks
        ]

        if draw:
            draw_landmarks_on_frame(bgr_frame, pixel_points)

        fingers = detect_fingers_up(pixel_points)
        gesture = classify_gesture(pixel_points, fingers)
        return HandResult(landmarks=pixel_points, fingers_up=fingers, gesture=gesture)

    def _run_inference(self, rgb_frame: np.ndarray):
        if self._use_solutions_api:
            results = self._detector.process(rgb_frame)
            if not results.multi_hand_landmarks:
                return None
            return results.multi_hand_landmarks[0].landmark

        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb_frame)
        self._timestamp_ms += 33  # Monotonic timestamp (~30 FPS) required by VIDEO mode
        results = self._detector.detect_for_video(mp_image, self._timestamp_ms)
        if not results.hand_landmarks:
            return None
        return results.hand_landmarks[0]

    def close(self) -> None:
        """Release MediaPipe detector resources."""
        if hasattr(self._detector, "close"):
            self._detector.close()
