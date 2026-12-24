"""Main entry point for the AI Virtual Air Writer application.

Run this file to launch the live webcam air-writing window:
    python main.py
"""

import sys
import time
import cv2

from canvas import DrawingCanvas
from config import (
    BRUSH_THICKNESS,
    BUTTON_COOLDOWN_SECONDS,
    CAMERA_INDEX,
    CLEAR_COOLDOWN_SECONDS,
    CLEAR_HOLD_SECONDS,
    COLOR_CYCLE_COOLDOWN_SECONDS,
    DEFAULT_COLOR_INDEX,
    DRAW_TO_ERASER_BLOCK_SECONDS,
    ERASER_COOLDOWN_SECONDS,
    ERASER_HOLD_SECONDS,
    ERASER_THICKNESS,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    GESTURE_STABLE_FRAMES,
    NOTIFICATION_DURATION_SECONDS,
    PEN_COLORS,
    PEN_LIFT_GRACE_FRAMES,
    SAVE_COOLDOWN_SECONDS,
    SAVED_DRAWINGS_DIR,
    WINDOW_NAME,
)
from hand_tracker import (
    GESTURE_DRAW,
    GESTURE_FIST,
    GESTURE_LABELS,
    GESTURE_NONE,
    GESTURE_OPEN_PALM,
    GESTURE_STOP,
    GESTURE_THUMBS_UP,
    GESTURE_THREE_FINGERS,
    HandTracker,
)
from ui import ToolbarUI


def open_webcam(camera_index: int, width: int, height: int) -> cv2.VideoCapture:
    """Open the laptop webcam, preferring DirectShow on Windows for fast startup."""
    if sys.platform.startswith("win"):
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(camera_index)
    else:
        cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open webcam (index {camera_index}).\n"
            "Make sure your laptop camera is connected, enabled in Privacy Settings, "
            "and not currently being used by another app (like Zoom or Teams)."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def main() -> None:
    """Initialize webcam, tracker, canvas, and run the real-time loop."""
    cap = open_webcam(CAMERA_INDEX, FRAME_WIDTH, FRAME_HEIGHT)
    tracker = HandTracker()
    print(f"Started AI Virtual Air Writer using {tracker.api_name}.")
    print("Hand Gestures:")
    print("  1. Index finger only      -> Draw / Erase")
    print("  2. Two fingers            -> Stop drawing / Hover toolbar")
    print("  3. Open palm (hold 2.0s)  -> Clear canvas (with countdown)")
    print("  4. Closed fist            -> Activate eraser mode")
    print("  5. Three fingers          -> Cycle pen colors")
    print("  6. Thumbs up              -> Save drawing as PNG")
    print("Backup Controls: Mouse clicks/drag | Keys: 1-5 Colors | E Eraser | C Clear | S Save | Q/Esc Quit")

    ok, first_frame = cap.read()
    if not ok or first_frame is None:
        cap.release()
        tracker.close()
        raise RuntimeError("Webcam opened, but failed to capture the first video frame.")

    frame_height, frame_width = first_frame.shape[:2]
    canvas = DrawingCanvas(frame_width, frame_height)
    ui = ToolbarUI(frame_width)

    # Current drawing tool state.
    color_index = DEFAULT_COLOR_INDEX
    erase_mode = False

    # Notification banner state.
    status_message = ""
    status_color: tuple[int, int, int] = (80, 235, 180)
    status_until = 0.0

    # Per-action cooldowns and gesture stability counters.
    last_button_time = 0.0
    last_color_cycle_time = 0.0
    last_eraser_time = 0.0
    last_save_time = 0.0
    last_clear_time = 0.0
    last_draw_time = 0.0
    palm_hold_start: float | None = None
    fist_hold_start: float | None = None
    none_frames_while_drawing = 0

    last_raw_gesture = GESTURE_NONE
    stable_frame_count = 0

    # Backup mouse drawing state.
    mouse_drawing = False

    def notify(text: str, accent: tuple[int, int, int] = (80, 235, 180), duration: float = NOTIFICATION_DURATION_SECONDS) -> None:
        nonlocal status_message, status_color, status_until
        status_message = text
        status_color = accent
        status_until = time.monotonic() + duration

    def set_color(index: int) -> None:
        nonlocal color_index, erase_mode
        color_index = index % len(PEN_COLORS)
        erase_mode = False
        name, bgr = PEN_COLORS[color_index]
        notify(f"Color: {name}", accent=bgr)

    def cycle_color() -> None:
        set_color(color_index + 1)

    def activate_eraser(announce_if_active: bool = False) -> None:
        nonlocal erase_mode
        if not erase_mode:
            erase_mode = True
            notify("Eraser ON  (3 fingers = Color)", accent=(235, 235, 235), duration=2.4)
        elif announce_if_active:
            notify("Eraser ON  (3 fingers = Color)", accent=(235, 235, 235), duration=1.5)

    def clear_canvas() -> None:
        canvas.clear()
        notify("Canvas cleared!", accent=(60, 80, 255))

    def save_drawing() -> None:
        if not canvas.has_content():
            notify("Canvas is empty - nothing to save", accent=(0, 210, 255))
            return
        try:
            saved_path = canvas.save_as_png(SAVED_DRAWINGS_DIR)
        except OSError as exc:
            notify(f"Save failed: {exc}", accent=(40, 50, 255), duration=2.5)
            return
        notify(f"Saved: {saved_path.name}", accent=(90, 240, 140), duration=2.5)
        print(f"Saved drawing to {saved_path}")

    def trigger_toolbar_button(button) -> None:
        if button.kind == "color":
            idx = next(i for i, (name, _) in enumerate(PEN_COLORS) if name == button.label)
            set_color(idx)
        elif button.kind == "eraser":
            activate_eraser(announce_if_active=True)
        elif button.kind == "clear":
            clear_canvas()
        elif button.kind == "save":
            save_drawing()

    def on_mouse(event: int, x: int, y: int, _flags: int, _param) -> None:
        nonlocal mouse_drawing
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked = ui.hit_test(x, y)
            if clicked is not None:
                trigger_toolbar_button(clicked)
                mouse_drawing = False
            elif y > ui.toolbar_height:
                mouse_drawing = True
                canvas.reset_stroke()
                _, bgr = PEN_COLORS[color_index]
                thickness = ERASER_THICKNESS if erase_mode else BRUSH_THICKNESS
                canvas.draw_to(x, y, bgr, thickness, is_eraser=erase_mode)
        elif event == cv2.EVENT_MOUSEMOVE and mouse_drawing:
            if y > ui.toolbar_height:
                _, bgr = PEN_COLORS[color_index]
                thickness = ERASER_THICKNESS if erase_mode else BRUSH_THICKNESS
                canvas.draw_to(x, y, bgr, thickness, is_eraser=erase_mode)
        elif event == cv2.EVENT_LBUTTONUP:
            if mouse_drawing:
                mouse_drawing = False
                canvas.reset_stroke()

    cv2.namedWindow(WINDOW_NAME)
    cv2.setMouseCallback(WINDOW_NAME, on_mouse)

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Warning: Failed to grab webcam frame. Exiting.")
                break

            # Mirror horizontally so moving your hand right draws right.
            frame = cv2.flip(frame, 1)
            now = time.monotonic()

            hand = tracker.detect(frame)
            mode_text = "NO HAND"
            gesture_code = GESTURE_NONE
            gesture_label = GESTURE_LABELS[GESTURE_NONE]
            hover_button_id: str | None = None
            clear_progress = 0.0
            clear_remaining = 0.0
            eraser_progress = 0.0
            eraser_remaining = 0.0

            active_color_name, active_bgr = PEN_COLORS[color_index]

            if mouse_drawing:
                mode_text = "MOUSE ERASING" if erase_mode else "MOUSE DRAWING"
                palm_hold_start = None
                fist_hold_start = None
                none_frames_while_drawing = 0
                last_raw_gesture = GESTURE_NONE
                stable_frame_count = 0
            elif hand is None:
                canvas.reset_stroke()
                palm_hold_start = None
                fist_hold_start = None
                none_frames_while_drawing = 0
                last_raw_gesture = GESTURE_NONE
                stable_frame_count = 0
            else:
                gesture_code = hand.gesture
                gesture_label = hand.gesture_label
                tip_x, tip_y = hand.index_tip

                # Debounce gesture changes to prevent single-frame misfires.
                if gesture_code == last_raw_gesture:
                    stable_frame_count += 1
                else:
                    last_raw_gesture = gesture_code
                    stable_frame_count = 1
                is_stable = stable_frame_count >= GESTURE_STABLE_FRAMES

                if gesture_code != GESTURE_FIST:
                    fist_hold_start = None
                if gesture_code != GESTURE_DRAW and gesture_code != GESTURE_NONE:
                    none_frames_while_drawing = 0

                # ---------------------------------------------------------------
                # 1. Open palm -> Hold 2 seconds with confirmation countdown to clear
                # ---------------------------------------------------------------
                if gesture_code == GESTURE_OPEN_PALM:
                    canvas.reset_stroke()
                    if now - last_clear_time < CLEAR_COOLDOWN_SECONDS:
                        mode_text = "CLEARED"
                        palm_hold_start = None
                    else:
                        mode_text = "HOLD TO CLEAR"
                        if palm_hold_start is None:
                            palm_hold_start = now
                        elapsed = now - palm_hold_start
                        clear_progress = min(elapsed / CLEAR_HOLD_SECONDS, 1.0)
                        clear_remaining = max(0.0, CLEAR_HOLD_SECONDS - elapsed)
                        if elapsed >= CLEAR_HOLD_SECONDS:
                            clear_canvas()
                            palm_hold_start = None
                            clear_progress = 0.0
                            clear_remaining = 0.0
                            last_clear_time = now
                else:
                    palm_hold_start = None

                    # -----------------------------------------------------------
                    # 2. Closed fist -> Hold briefly to activate eraser mode
                    # -----------------------------------------------------------
                    if gesture_code == GESTURE_FIST:
                        canvas.reset_stroke()
                        if erase_mode:
                            mode_text = "ERASER READY"
                            fist_hold_start = None
                        elif now - last_draw_time < DRAW_TO_ERASER_BLOCK_SECONDS:
                            # Short grace window right after drawing prevents accidental erase.
                            mode_text = "PAUSED"
                            fist_hold_start = None
                        elif now - last_eraser_time < ERASER_COOLDOWN_SECONDS:
                            mode_text = "ERASER READY"
                            fist_hold_start = None
                        else:
                            mode_text = "HOLD FOR ERASER"
                            if fist_hold_start is None:
                                fist_hold_start = now
                            elapsed = now - fist_hold_start
                            eraser_progress = min(elapsed / ERASER_HOLD_SECONDS, 1.0)
                            eraser_remaining = max(0.0, ERASER_HOLD_SECONDS - elapsed)
                            if elapsed >= ERASER_HOLD_SECONDS:
                                last_eraser_time = now
                                fist_hold_start = None
                                eraser_progress = 0.0
                                eraser_remaining = 0.0
                                activate_eraser(announce_if_active=False)

                    # -----------------------------------------------------------
                    # 3. Three fingers -> Cycle through pen colors (with cooldown)
                    # -----------------------------------------------------------
                    elif gesture_code == GESTURE_THREE_FINGERS:
                        canvas.reset_stroke()
                        mode_text = "CYCLE COLOR"
                        if is_stable and (now - last_color_cycle_time >= COLOR_CYCLE_COOLDOWN_SECONDS):
                            last_color_cycle_time = now
                            cycle_color()

                    # -----------------------------------------------------------
                    # 4. Thumbs up -> Save drawing as PNG (with cooldown)
                    # -----------------------------------------------------------
                    elif gesture_code == GESTURE_THUMBS_UP:
                        canvas.reset_stroke()
                        mode_text = "SAVE DRAWING"
                        if is_stable and (now - last_save_time >= SAVE_COOLDOWN_SECONDS):
                            last_save_time = now
                            save_drawing()

                    # -----------------------------------------------------------
                    # 5. Two fingers -> Stop drawing & hover-select toolbar buttons
                    # -----------------------------------------------------------
                    elif gesture_code == GESTURE_STOP:
                        canvas.reset_stroke()
                        mode_text = "STOPPED / HOVER"

                        hovered = ui.hit_test(tip_x, tip_y)
                        if hovered is not None:
                            hover_button_id = hovered.button_id
                            if now - last_button_time >= BUTTON_COOLDOWN_SECONDS:
                                last_button_time = now
                                trigger_toolbar_button(hovered)

                        active_color_name, active_bgr = PEN_COLORS[color_index]
                        ui.draw_cursor(
                            frame,
                            (tip_x, tip_y),
                            active_bgr,
                            erase_mode=erase_mode,
                            is_drawing=False,
                            eraser_thickness=ERASER_THICKNESS,
                        )

                    # -----------------------------------------------------------
                    # 6. Index finger only -> Draw (or erase if eraser is active)
                    # -----------------------------------------------------------
                    elif gesture_code == GESTURE_DRAW:
                        none_frames_while_drawing = 0
                        if tip_y <= ui.toolbar_height:
                            canvas.reset_stroke()
                            mode_text = "HOVER (TOOLBAR)"
                            ui.draw_cursor(
                                frame,
                                (tip_x, tip_y),
                                active_bgr,
                                erase_mode=erase_mode,
                                is_drawing=False,
                                eraser_thickness=ERASER_THICKNESS,
                            )
                        else:
                            last_draw_time = now
                            mode_text = "ERASING" if erase_mode else "DRAWING"
                            thickness = ERASER_THICKNESS if erase_mode else BRUSH_THICKNESS
                            smoothed_pt = canvas.draw_to(
                                tip_x, tip_y, active_bgr, thickness, is_eraser=erase_mode
                            )
                            ui.draw_cursor(
                                frame,
                                smoothed_pt,
                                active_bgr,
                                erase_mode=erase_mode,
                                is_drawing=True,
                                eraser_thickness=ERASER_THICKNESS,
                            )
                    else:
                        # Bridge tiny 1-2 frame NONE blips mid-stroke so letters stay intact.
                        if canvas.prev_point is not None and none_frames_while_drawing < PEN_LIFT_GRACE_FRAMES:
                            none_frames_while_drawing += 1
                            mode_text = "ERASING" if erase_mode else "DRAWING"
                        else:
                            canvas.reset_stroke()
                            mode_text = "PAUSED"

            # Composite strokes solidly onto the live webcam feed.
            output = canvas.blend_with_frame(frame)

            active_color_name, _ = PEN_COLORS[color_index]
            tool_text = "Eraser" if erase_mode else active_color_name
            active_status = status_message if now < status_until else ""

            ui.draw_toolbar(output, active_color_name, erase_mode, hover_button_id)
            ui.draw_hud(
                output,
                mode_text=mode_text,
                tool_text=tool_text,
                gesture_code=gesture_code,
                gesture_label=gesture_label,
                clear_progress=clear_progress,
                clear_remaining=clear_remaining,
                eraser_progress=eraser_progress,
                eraser_remaining=eraser_remaining,
                status_message=active_status,
                status_color=status_color,
            )

            cv2.imshow(WINDOW_NAME, output)

            # Backup keyboard shortcuts.
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):  # Q or Esc
                break
            elif key in (ord("c"), ord("C")):
                clear_canvas()
            elif key in (ord("e"), ord("E")):
                if erase_mode:
                    set_color(color_index)
                else:
                    activate_eraser()
            elif key in (ord("s"), ord("S")):
                save_drawing()
            elif ord("1") <= key <= ord("0") + len(PEN_COLORS):
                set_color(key - ord("1"))
    finally:
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()
        print("Closed webcam and exited cleanly.")


if __name__ == "__main__":
    main()
