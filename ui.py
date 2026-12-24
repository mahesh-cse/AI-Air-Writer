"""On-screen toolbar, gesture indicator, cursor, and toast notification UI."""

from dataclasses import dataclass
import cv2
import numpy as np

from config import PEN_COLORS, TOOLBAR_HEIGHT
from hand_tracker import (
    GESTURE_DRAW,
    GESTURE_FIST,
    GESTURE_NONE,
    GESTURE_OPEN_PALM,
    GESTURE_STOP,
    GESTURE_THUMBS_UP,
    GESTURE_THREE_FINGERS,
)

# Color-coded dots (BGR) for the live gesture badge.
GESTURE_BADGE_COLORS = {
    GESTURE_DRAW: (80, 220, 80),
    GESTURE_STOP: (240, 200, 60),
    GESTURE_OPEN_PALM: (60, 75, 255),
    GESTURE_FIST: (235, 235, 235),
    GESTURE_THREE_FINGERS: (0, 230, 255),
    GESTURE_THUMBS_UP: (100, 255, 160),
    GESTURE_NONE: (140, 140, 150),
}


@dataclass(frozen=True)
class ToolbarButton:
    """Represents a clickable/hoverable button on the top toolbar."""

    button_id: str
    label: str
    x1: int
    y1: int
    x2: int
    y2: int
    color: tuple[int, int, int]
    kind: str  # "color", "eraser", "clear", or "save"

    def contains(self, x: int, y: int) -> bool:
        """Return True if point (x, y) lies inside this button rectangle."""
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2


class ToolbarUI:
    """Draws the interactive top bar, gesture indicator, cursor, and HUD."""

    def __init__(self, frame_width: int, toolbar_height: int = TOOLBAR_HEIGHT) -> None:
        self.frame_width = frame_width
        self.toolbar_height = toolbar_height
        self.buttons = self._build_buttons(frame_width)

    def update_width(self, frame_width: int) -> None:
        """Recalculate button layout if the webcam frame width changes."""
        if frame_width != self.frame_width:
            self.frame_width = frame_width
            self.buttons = self._build_buttons(frame_width)

    def _build_buttons(self, frame_width: int) -> list[ToolbarButton]:
        """Distribute color swatches, Eraser, Clear, and Save across the top."""
        total_items = len(PEN_COLORS) + 3  # colors + Eraser + Clear + Save
        margin_x = 14
        gap = 10
        top_y = 12
        bottom_y = self.toolbar_height - 12

        available_width = max(320, frame_width - 2 * margin_x - gap * (total_items - 1))
        btn_width = available_width // total_items

        buttons: list[ToolbarButton] = []
        x = margin_x

        for name, bgr_color in PEN_COLORS:
            buttons.append(
                ToolbarButton(
                    button_id=f"color:{name}",
                    label=name,
                    x1=x,
                    y1=top_y,
                    x2=x + btn_width,
                    y2=bottom_y,
                    color=bgr_color,
                    kind="color",
                )
            )
            x += btn_width + gap

        for button_id, label, color, kind in [
            ("eraser", "Eraser", (230, 230, 230), "eraser"),
            ("clear", "Clear", (70, 70, 200), "clear"),
            ("save", "Save", (60, 175, 95), "save"),
        ]:
            buttons.append(
                ToolbarButton(
                    button_id=button_id,
                    label=label,
                    x1=x,
                    y1=top_y,
                    x2=x + btn_width,
                    y2=bottom_y,
                    color=color,
                    kind=kind,
                )
            )
            x += btn_width + gap

        return buttons

    def hit_test(self, x: int, y: int) -> ToolbarButton | None:
        """Return the button currently under point (x, y), if any."""
        for button in self.buttons:
            if button.contains(x, y):
                return button
        return None

    def draw_toolbar(
        self,
        frame: np.ndarray,
        active_color_name: str,
        erase_mode: bool,
        hover_button_id: str | None = None,
    ) -> None:
        """Render the semi-transparent top toolbar with active highlights."""
        _, width = frame.shape[:2]
        self.update_width(width)

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (width, self.toolbar_height), (24, 24, 28), -1)
        cv2.addWeighted(overlay, 0.68, frame, 0.32, 0, frame)
        cv2.line(frame, (0, self.toolbar_height), (width, self.toolbar_height), (90, 90, 100), 1)

        font_scale = 0.56 if width >= 960 else 0.42
        for btn in self.buttons:
            is_active = (
                (btn.kind == "eraser" and erase_mode)
                or (btn.kind == "color" and not erase_mode and btn.label == active_color_name)
            )
            is_hovered = btn.button_id == hover_button_id

            cv2.rectangle(frame, (btn.x1, btn.y1), (btn.x2, btn.y2), btn.color, -1, cv2.LINE_AA)

            if is_active:
                border_color = (255, 255, 255)
                border_thickness = 4
            elif is_hovered:
                border_color = (220, 255, 220)
                border_thickness = 3
            else:
                border_color = (45, 45, 50)
                border_thickness = 2

            cv2.rectangle(
                frame, (btn.x1, btn.y1), (btn.x2, btn.y2), border_color, border_thickness, cv2.LINE_AA
            )

            luminance = 0.114 * btn.color[0] + 0.587 * btn.color[1] + 0.299 * btn.color[2]
            text_color = (20, 20, 20) if luminance > 150 else (255, 255, 255)

            (text_w, text_h), _ = cv2.getTextSize(
                btn.label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2
            )
            text_x = btn.x1 + (btn.x2 - btn.x1 - text_w) // 2
            text_y = btn.y1 + (btn.y2 - btn.y1 + text_h) // 2

            cv2.putText(
                frame,
                btn.label,
                (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                text_color,
                2,
                cv2.LINE_AA,
            )

    def draw_cursor(
        self,
        frame: np.ndarray,
        point: tuple[int, int],
        color: tuple[int, int, int],
        erase_mode: bool,
        is_drawing: bool,
        eraser_thickness: int,
    ) -> None:
        """Draw a visual cursor at the index fingertip matching the current tool."""
        x, y = point
        if erase_mode:
            radius = max(10, eraser_thickness // 2)
            cv2.circle(frame, (x, y), radius, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.circle(frame, (x, y), 3, (255, 255, 255), -1, cv2.LINE_AA)
        elif is_drawing:
            cv2.circle(frame, (x, y), 10, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.circle(frame, (x, y), 7, color, -1, cv2.LINE_AA)
        else:
            cv2.circle(frame, (x, y), 13, color, 2, cv2.LINE_AA)
            cv2.circle(frame, (x, y), 4, (255, 255, 255), -1, cv2.LINE_AA)

    def draw_gesture_badge(
        self,
        frame: np.ndarray,
        gesture_code: str,
        gesture_label: str,
    ) -> None:
        """Draw a live badge showing the currently detected hand gesture."""
        badge_text = f"Gesture: {gesture_label}"
        font_scale = 0.55 if self.frame_width >= 900 else 0.45
        (text_w, text_h), _ = cv2.getTextSize(
            badge_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
        )

        x1 = 14
        y1 = self.toolbar_height + 12
        x2 = x1 + text_w + 40
        y2 = y1 + text_h + 18

        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (24, 24, 30), -1)
        cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

        dot_color = GESTURE_BADGE_COLORS.get(gesture_code, (140, 140, 150))
        cv2.rectangle(frame, (x1, y1), (x2, y2), (95, 95, 110), 1, cv2.LINE_AA)
        cv2.circle(frame, (x1 + 16, (y1 + y2) // 2), 6, dot_color, -1, cv2.LINE_AA)
        cv2.putText(
            frame,
            badge_text,
            (x1 + 30, y2 - 9),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    def draw_notification(
        self,
        frame: np.ndarray,
        message: str,
        accent_color: tuple[int, int, int] = (80, 235, 180),
    ) -> None:
        """Draw a small toast notification near top-center for triggered actions."""
        if not message:
            return

        _, width = frame.shape[:2]
        font_scale = 0.60 if width >= 900 else 0.48
        (text_w, text_h), _ = cv2.getTextSize(
            message, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2
        )

        pad_x = 18
        box_w = text_w + pad_x * 2 + 6
        box_h = text_h + 22
        x1 = max(14, (width - box_w) // 2)
        y1 = self.toolbar_height + 12
        x2 = min(width - 14, x1 + box_w)
        y2 = y1 + box_h

        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (24, 26, 32), -1)
        cv2.addWeighted(overlay, 0.84, frame, 0.16, 0, frame)

        # Colored left accent stripe makes notifications easy to spot at a glance.
        cv2.rectangle(frame, (x1, y1), (x1 + 6, y2), accent_color, -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (120, 120, 135), 1, cv2.LINE_AA)
        cv2.putText(
            frame,
            message,
            (x1 + 18, y2 - 11),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    def draw_hold_bar(
        self,
        frame: np.ndarray,
        prompt: str,
        progress: float,
        bar_color: tuple[int, int, int] = (55, 70, 255),
    ) -> None:
        """Draw a confirmation countdown progress bar for hold-based gestures."""
        _, width = frame.shape[:2]
        bar_w = min(380, width - 80)
        bx1 = (width - bar_w) // 2
        by1 = self.toolbar_height + 58
        by2 = by1 + 30
        fill_w = int(bar_w * max(0.0, min(1.0, progress)))

        overlay = frame.copy()
        cv2.rectangle(overlay, (bx1 - 12, by1 - 28), (bx1 + bar_w + 12, by2 + 10), (22, 22, 28), -1)
        cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

        cv2.putText(
            frame,
            prompt,
            (bx1, by1 - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 240, 240),
            1,
            cv2.LINE_AA,
        )

        cv2.rectangle(frame, (bx1, by1), (bx1 + bar_w, by2), (45, 45, 55), -1, cv2.LINE_AA)
        if fill_w > 0:
            cv2.rectangle(frame, (bx1, by1), (bx1 + fill_w, by2), bar_color, -1, cv2.LINE_AA)
        cv2.rectangle(frame, (bx1, by1), (bx1 + bar_w, by2), (255, 255, 255), 1, cv2.LINE_AA)

    def draw_clear_countdown(
        self,
        frame: np.ndarray,
        progress: float,
        remaining_seconds: float,
    ) -> None:
        """Draw a clear 2-second confirmation countdown bar under the toolbar."""
        prompt = f"Clear canvas? Hold open palm: {remaining_seconds:.1f}s"
        self.draw_hold_bar(frame, prompt, progress, bar_color=(55, 70, 255))

    def draw_hud(
        self,
        frame: np.ndarray,
        mode_text: str,
        tool_text: str,
        gesture_code: str = GESTURE_NONE,
        gesture_label: str = "No Gesture",
        clear_progress: float = 0.0,
        clear_remaining: float = 0.0,
        eraser_progress: float = 0.0,
        eraser_remaining: float = 0.0,
        status_message: str = "",
        status_color: tuple[int, int, int] = (80, 235, 180),
    ) -> None:
        """Draw the gesture indicator, notifications, hold countdowns, and bottom bar."""
        height, width = frame.shape[:2]

        # Top-left live gesture indicator.
        self.draw_gesture_badge(frame, gesture_code, gesture_label)

        # Show hold confirmation bar (clear or eraser) OR the latest action toast.
        if 0.0 < clear_progress <= 1.0:
            self.draw_clear_countdown(frame, clear_progress, clear_remaining)
        elif 0.0 < eraser_progress <= 1.0:
            self.draw_hold_bar(
                frame,
                f"Hold closed fist for Eraser: {eraser_remaining:.1f}s",
                eraser_progress,
                bar_color=(230, 230, 235),
            )
        elif status_message:
            self.draw_notification(frame, status_message, accent_color=status_color)

        # Bottom status & shortcut legend bar.
        bar_h = 40
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, height - bar_h), (width, height), (24, 24, 28), -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

        left_text = f"Mode: {mode_text}  |  Tool: {tool_text}"
        cv2.putText(
            frame,
            left_text,
            (16, height - 13),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        hint_text = "1-5: Colors | E: Eraser | C: Clear | S: Save | Q: Quit"
        font_scale = 0.48 if width >= 960 else 0.38
        (hint_w, _), _ = cv2.getTextSize(hint_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        cv2.putText(
            frame,
            hint_text,
            (max(width - hint_w - 16, 16), height - 13),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (205, 205, 215),
            1,
            cv2.LINE_AA,
        )
