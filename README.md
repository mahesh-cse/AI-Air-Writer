# AI Virtual Air Writer

Draw and write in mid-air using your laptop's built-in webcam, **OpenCV**, and **MediaPipe** hand tracking — with complete hands-free gesture controls plus mouse and keyboard backups.

## Features

- Real-time hand landmark detection using your laptop's live webcam (no sample videos or images)
- Full hands-free gesture control (draw, stop, clear with countdown, eraser, color cycle, save PNG)
- Live gesture indicator badge and action toast notifications
- Stability debounce & cooldowns to prevent accidental repeated actions
- 5 pen colors (**Blue, Green, Red, Yellow, Purple**)
- **Eraser** mode with live eraser-size cursor
- **Save as PNG** to `saved_drawings/` with timestamped filenames
- Mouse click/drag and keyboard shortcuts as backups

## Project Structure

```text
AI-Air-Writer/
├── main.py              # App entry point: webcam loop, gestures, mouse & keyboard backups
├── config.py            # Easy-to-edit settings (colors, brush sizes, cooldowns, thresholds)
├── hand_tracker.py      # MediaPipe hand detection & 6-gesture classification
├── canvas.py            # Drawing canvas, smoothing, erasing, blending, PNG export
├── ui.py                # Top toolbar, gesture badge, countdown bar, toast notifications
├── models/              # Stores hand_landmarker.task (MediaPipe Tasks API)
├── saved_drawings/      # Created automatically when saving PNG drawings
├── requirements.txt     # Python dependencies
└── README.md            # Setup & usage guide
```

## Setup

Verified on **Python 3.13** with **MediaPipe 1.5**, **OpenCV 5.1**, and **NumPy 2.5**.

1. Open a terminal in the `AI-Air-Writer` folder.
2. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
3. Install the dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
4. Run the application:
   ```powershell
   python main.py
   ```

*(If MediaPipe uses the Tasks API, it automatically downloads `hand_landmarker.task` into `models/` on the first run.)*

## How to Use

### Hand Gestures

| Gesture | Action | Notes |
| --- | --- | --- |
| **Index finger only** | **Draw / Write** | Also erases when Eraser mode is active |
| **Two fingers** (index + middle) | **Stop drawing** | Hover over top bar to click Colors, Eraser, Clear, or Save |
| **Open palm** (all 5 fingers) | **Clear canvas** | Hold for **2.0 seconds**; a countdown bar confirms before clearing |
| **Closed fist** | **Activate eraser mode** | Then point with your **index finger** to erase |
| **Three fingers** (index, middle, ring) | **Cycle pen colors** | Switches to the next color and exits Eraser mode |
| **Thumbs up** | **Save drawing as PNG** | Saves to `saved_drawings/air_drawing_<timestamp>.png` |

### Backup Mouse & Keyboard Controls

- **Mouse:** Click any top toolbar button (**Colors, Eraser, Clear, Save**), or left-click and drag below the toolbar to draw/erase.
- **Keyboard:**
  - `1` – `5` : Select color (Blue, Green, Red, Yellow, Purple)
  - `E` : Toggle Eraser mode
  - `C` : Clear canvas
  - `S` : Save current drawing as PNG
  - `Q` or `Esc` : Quit cleanly

## Troubleshooting

- **Webcam does not open:** Close other apps using the camera (Zoom, Teams, browser tabs), and confirm Windows Settings → Privacy & security → Camera allows desktop apps. If you have multiple cameras, change `CAMERA_INDEX` in `config.py` (e.g., `1`).
- **Strokes feel jittery or laggy:** Adjust `SMOOTHING_ALPHA` in `config.py` (lower = smoother, higher = snappier). Good room lighting greatly improves gesture accuracy.
- **Gesture sensitivity:** Adjust cooldown timers, `CLEAR_HOLD_SECONDS`, or `GESTURE_STABLE_FRAMES` in `config.py`.
