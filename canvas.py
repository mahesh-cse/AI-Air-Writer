"""Drawing canvas management and webcam overlay compositing."""

from datetime import datetime
import math
from pathlib import Path
import cv2
import numpy as np

from config import (
    ERASER_COLOR,
    FAST_MOVE_DISTANCE,
    MASK_THRESHOLD,
    MAX_JUMP_DISTANCE,
    MAX_SMOOTHING_ALPHA,
    MIN_SMOOTHING_ALPHA,
    SAVED_CANVAS_BACKGROUND,
    SAVED_DRAWINGS_DIR,
    SMOOTHING_ALPHA,
)


class DrawingCanvas:
    """Stores drawn strokes on a separate image layer and blends it with video.

    Keeping strokes on a black NumPy array makes drawing, erasing, and clearing
    fast and simple: any non-black pixel is painted crisply over the live feed,
    while black pixels stay completely transparent.
    """

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.canvas = np.zeros((height, width, 3), dtype=np.uint8)
        self.prev_point: tuple[int, int] | None = None
        self.smoothed_point: tuple[float, float] | None = None

    def resize_if_needed(self, width: int, height: int) -> None:
        """Resize the canvas safely if the webcam frame dimensions ever change."""
        if width == self.width and height == self.height:
            return
        self.canvas = cv2.resize(self.canvas, (width, height), interpolation=cv2.INTER_NEAREST)
        self.width = width
        self.height = height
        self.reset_stroke()

    def reset_stroke(self) -> None:
        """Lift the virtual pen so the next stroke won't connect to the last one."""
        self.prev_point = None
        self.smoothed_point = None

    def smooth_point(self, x: int, y: int, alpha: float | None = None) -> tuple[int, int]:
        """Apply adaptive velocity smoothing for crisp slow letters and snappy fast strokes."""
        if self.smoothed_point is None:
            self.smoothed_point = (float(x), float(y))
        else:
            if alpha is None:
                move_dist = math.hypot(x - self.smoothed_point[0], y - self.smoothed_point[1])
                speed_ratio = min(move_dist / max(1.0, FAST_MOVE_DISTANCE), 1.0)
                alpha = MIN_SMOOTHING_ALPHA + speed_ratio * (
                    MAX_SMOOTHING_ALPHA - MIN_SMOOTHING_ALPHA
                )
            sx = alpha * x + (1.0 - alpha) * self.smoothed_point[0]
            sy = alpha * y + (1.0 - alpha) * self.smoothed_point[1]
            self.smoothed_point = (sx, sy)

        return (int(round(self.smoothed_point[0])), int(round(self.smoothed_point[1])))

    def draw_to(
        self,
        x: int,
        y: int,
        color: tuple[int, int, int],
        thickness: int,
        is_eraser: bool = False,
    ) -> tuple[int, int]:
        """Draw or erase a smooth segment to the given fingertip position."""
        draw_color = ERASER_COLOR if is_eraser else color
        # Use non-antialiased lines when erasing so no faint colored halo remains.
        line_type = cv2.LINE_8 if is_eraser else cv2.LINE_AA

        # If tracking jumped abruptly, snap straight to the new fingertip and start fresh.
        if self.prev_point is not None:
            raw_distance = math.hypot(x - self.prev_point[0], y - self.prev_point[1])
            if raw_distance > MAX_JUMP_DISTANCE:
                self.reset_stroke()

        current = self.smooth_point(x, y)

        if self.prev_point is None:
            cv2.circle(self.canvas, current, max(1, thickness // 2), draw_color, -1, line_type)
        else:
            cv2.line(self.canvas, self.prev_point, current, draw_color, thickness, line_type)

        self.prev_point = current
        return current

    def clear(self) -> None:
        """Erase the entire canvas back to blank."""
        self.canvas[:] = 0
        self.reset_stroke()

    def has_content(self) -> bool:
        """Return True if at least one visible stroke exists on the canvas."""
        gray_canvas = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
        return bool(np.any(gray_canvas > MASK_THRESHOLD))

    def save_as_png(self, output_dir: Path = SAVED_DRAWINGS_DIR) -> Path:
        """Save the current drawing onto a clean dark background as a PNG file."""
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        target = output_dir / f"air_drawing_{timestamp}.png"
        counter = 1
        while target.exists():
            target = output_dir / f"air_drawing_{timestamp}_{counter}.png"
            counter += 1

        background = np.full(self.canvas.shape, SAVED_CANVAS_BACKGROUND, dtype=np.uint8)
        image = self.blend_with_frame(background)
        ok = cv2.imwrite(str(target), image)
        if not ok:
            raise OSError(f"Failed to write PNG file: {target}")
        return target

    def blend_with_frame(self, frame: np.ndarray) -> np.ndarray:
        """Overlay non-black canvas pixels solidly onto the live webcam frame."""
        height, width = frame.shape[:2]
        self.resize_if_needed(width, height)

        # Build a binary mask identifying everywhere the user has drawn.
        gray_canvas = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray_canvas, MASK_THRESHOLD, 255, cv2.THRESH_BINARY)
        mask_inv = cv2.bitwise_not(mask)

        # Cut out drawn pixels from the webcam frame, then drop the solid ink in.
        background = cv2.bitwise_and(frame, frame, mask=mask_inv)
        foreground = cv2.bitwise_and(self.canvas, self.canvas, mask=mask)
        return cv2.add(background, foreground)
