"""Configuration settings for the AI Virtual Air Writer application.

Edit these values to tweak the camera, colors, brush sizes, and gesture
sensitivity without changing the core program logic.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Camera & Window Settings
# ---------------------------------------------------------------------------
CAMERA_INDEX = 0          # 0 is usually the built-in laptop webcam
FRAME_WIDTH = 1280        # Preferred capture width in pixels
FRAME_HEIGHT = 720        # Preferred capture height in pixels
WINDOW_NAME = "AI Virtual Air Writer"

# ---------------------------------------------------------------------------
# Color Palette (OpenCV uses BGR format: Blue, Green, Red)
# ---------------------------------------------------------------------------
PEN_COLORS = [
    ("Blue", (255, 130, 0)),
    ("Green", (60, 215, 60)),
    ("Red", (40, 50, 255)),
    ("Yellow", (0, 230, 255)),
    ("Purple", (220, 70, 190)),
]

DEFAULT_COLOR_INDEX = 0
ERASER_COLOR = (0, 0, 0)  # Black on the drawing canvas = transparent on video

# ---------------------------------------------------------------------------
# Drawing & Smoothing Settings
# ---------------------------------------------------------------------------
BRUSH_THICKNESS = 8         # Line thickness when drawing (pixels)
ERASER_THICKNESS = 48       # Diameter of the eraser stroke (pixels)
SMOOTHING_ALPHA = 0.65      # Base smoothing factor (fallback)
MIN_SMOOTHING_ALPHA = 0.32  # Strong smoothing for slow, careful letters
MAX_SMOOTHING_ALPHA = 0.80  # Snappy response for fast strokes
FAST_MOVE_DISTANCE = 35.0   # Pixels/frame where smoothing reaches max speed
MAX_JUMP_DISTANCE = 150     # Ignore sudden tracking jumps larger than this (pixels)
PEN_LIFT_GRACE_FRAMES = 2   # Ignore tiny 1-2 frame glitches mid-stroke
MASK_THRESHOLD = 10         # Pixel brightness cutoff for blending canvas onto video

# ---------------------------------------------------------------------------
# Gesture & Toolbar Settings
# ---------------------------------------------------------------------------
TOOLBAR_HEIGHT = 82
BUTTON_COOLDOWN_SECONDS = 0.65       # Wait time before re-triggering a toolbar button
CLEAR_HOLD_SECONDS = 2.0             # Hold open palm for 2 seconds to clear canvas
CLEAR_COOLDOWN_SECONDS = 1.5         # Cooldown after clearing before restarting timer
ERASER_HOLD_SECONDS = 0.6            # Hold a tight fist briefly to avoid accidental erase
DRAW_TO_ERASER_BLOCK_SECONDS = 0.35  # Brief grace period right after drawing
COLOR_CYCLE_COOLDOWN_SECONDS = 1.0   # Cooldown between 3-finger color cycles
ERASER_COOLDOWN_SECONDS = 0.8        # Cooldown for closed-fist eraser notification
SAVE_COOLDOWN_SECONDS = 2.5          # Cooldown between thumbs-up PNG saves
GESTURE_STABLE_FRAMES = 4            # Consecutive frames required for action gestures
NOTIFICATION_DURATION_SECONDS = 2.0  # How long action toast notifications stay visible
DRAW_HAND_LANDMARKS = True           # Show subtle hand skeleton overlay on webcam feed

# Where thumbs-up / Save button PNGs are stored.
SAVED_DRAWINGS_DIR = Path(__file__).resolve().parent / "saved_drawings"
SAVED_CANVAS_BACKGROUND = (18, 18, 22)  # Dark slate BGR background for crisp PNGs

# ---------------------------------------------------------------------------
# MediaPipe Hand Tracking Settings
# ---------------------------------------------------------------------------
MAX_NUM_HANDS = 1
MIN_DETECTION_CONFIDENCE = 0.7
MIN_TRACKING_CONFIDENCE = 0.6

# Used automatically when MediaPipe Tasks API (HandLandmarker) is installed.
MODELS_DIR = Path(__file__).resolve().parent / "models"
HAND_LANDMARKER_MODEL_PATH = MODELS_DIR / "hand_landmarker.task"
HAND_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
