# core/app_controller.py
# The central state machine.  Wires all components together and drives the
# per-frame update loop.
#
# ┌──────────────────────────────────────────────────────────┐
# │                    State Machine                          │
# │                                                          │
# │  IDLE ──[index up]──► DRAWING                            │
# │                          │                               │
# │  DRAWING ──[pinch]──► SELECT (try to select nearest obj) │
# │  DRAWING ──[no hand]──► IDLE                             │
# │                          │                               │
# │  SELECT ──[pinch held+move]──► MOVE                      │
# │  SELECT ──[two-finger spread]──► RESIZE                  │
# │  SELECT ──[open hand / idle]──► IDLE (deselect)          │
# │                                                          │
# │  MOVE ──[pinch released]──► SELECT                       │
# │  RESIZE ──[two-finger released]──► SELECT                │
# └──────────────────────────────────────────────────────────┘

from __future__ import annotations
import time
import cv2
import numpy as np
from enum import Enum, auto
from typing import Optional

from core.hand_tracker      import HandTracker, HandResult
from core.gesture_detector  import GestureDetector, Gesture
from core.drawing_canvas    import DrawingCanvas
from core.object_selector   import ObjectSelector
from utils.smoother         import PointSmoother
from config import (
    CAMERA_INDEX, FRAME_WIDTH, FRAME_HEIGHT,
    WINDOW_TITLE,
    KEY_CLEAR, KEY_UNDO, KEY_SAVE, KEY_NEXT_COLOR, KEY_QUIT,
    HUD_FONT_SCALE, HUD_THICKNESS, HUD_COLOR,
)


class AppState(Enum):
    IDLE    = auto()
    DRAWING = auto()
    SELECT  = auto()   # attempting to select / just selected
    MOVE    = auto()   # dragging a selected object
    RESIZE  = auto()   # scaling a selected object


# How many consecutive pinch frames before we commit to MOVE (debounce)
PINCH_CONFIRM_FRAMES = 4
# How many consecutive non-pinch frames before we release a move
RELEASE_CONFIRM_FRAMES = 5


class AppController:
    """
    Main application controller.  Call `run()` to start the event loop.
    """

    def __init__(self) -> None:
        self._tracker   = HandTracker()
        self._detector  = GestureDetector()
        self._smoother  = PointSmoother()

        self._cap       = self._init_camera()
        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        self._canvas    = DrawingCanvas(w, h)
        self._selector  = ObjectSelector(self._canvas)

        self._state     : AppState = AppState.IDLE
        self._prev_gesture : Optional[Gesture] = None

        # Debounce counters
        self._pinch_frames   = 0
        self._release_frames = 0

        # Resize anchor
        self._resize_ref_dist : Optional[float] = None

        self._frame_count = 0

    # ── public entry point ────────────────────────────────────────────────────

    def run(self) -> None:
        """Main loop.  Exits when user presses Q or closes the window."""
        print(f"[AppController] Running. Press '{chr(KEY_QUIT)}' to quit.")
        try:
            while True:
                ok, frame = self._cap.read()
                if not ok:
                    print("[AppController] Camera read failed – retrying…")
                    continue

                # Mirror the frame so it feels natural (like a mirror)
                frame = cv2.flip(frame, 1)

                hand = self._tracker.process(frame)
                self._update_state(hand)

                # Render strokes on a black background (camera feed hidden)
                black = np.zeros_like(frame)
                output = self._canvas.render(black)

                # Draw glowing hand skeleton
                if hand is not None:
                    self._tracker.draw_landmarks(output, hand)

                # Overlay HUD text
                self._draw_hud(output, hand_detected=hand is not None)

                cv2.imshow(WINDOW_TITLE, output)

                key = cv2.waitKey(1) & 0xFF
                if not self._handle_key(key):
                    break

                self._frame_count += 1

        except Exception as exc:
            print(f"[AppController] Fatal error: {exc}")
            raise
        finally:
            self._cleanup()

    # ── state machine ─────────────────────────────────────────────────────────

    def _update_state(self, hand: Optional[HandResult]) -> None:
        if hand is None:
            self._on_no_hand()
            return

        gesture = self._detector.detect(hand)
        self._handle_gesture(hand, gesture)
        self._prev_gesture = gesture

    def _on_no_hand(self) -> None:
        self._smoother.reset()
        if self._state == AppState.DRAWING:
            self._canvas.finish_stroke()
        self._state = AppState.IDLE
        self._pinch_frames   = 0
        self._release_frames = 0

    def _handle_gesture(self, hand: HandResult, gesture: Gesture) -> None:
        # ── DRAWING state ─────────────────────────────────────────────────────
        if self._state == AppState.DRAWING:
            if gesture == Gesture.DRAW:
                sx, sy = self._smoother.update(
                    *self._detector.index_tip(hand))
                self._canvas.add_point(sx, sy)

            elif gesture == Gesture.PINCH:
                # Lift pen → save stroke → try to select
                self._canvas.finish_stroke()
                self._state = AppState.IDLE
                # Fall through to IDLE → PINCH handling below
                self._handle_gesture(hand, gesture)
                return

            else:  # IDLE or RESIZE while drawing
                self._canvas.finish_stroke()
                self._state = AppState.IDLE

        # ── IDLE state ────────────────────────────────────────────────────────
        if self._state == AppState.IDLE:
            if gesture == Gesture.DRAW:
                sx, sy = self._smoother.update(
                    *self._detector.index_tip(hand))
                self._canvas.start_stroke()
                self._canvas.add_point(sx, sy)
                self._state = AppState.DRAWING

            elif gesture == Gesture.PINCH:
                mx, my = self._detector.pinch_midpoint(hand)
                obj = self._selector.try_select(mx, my)
                if obj:
                    self._state = AppState.SELECT
                    self._pinch_frames = 1

            elif gesture == Gesture.RESIZE:
                # Two-finger spread in IDLE – no-op unless something selected
                pass

        # ── SELECT state ──────────────────────────────────────────────────────
        elif self._state == AppState.SELECT:
            if gesture == Gesture.PINCH:
                self._pinch_frames += 1
                mx, my = self._detector.pinch_midpoint(hand)

                if self._pinch_frames == PINCH_CONFIRM_FRAMES:
                    # Confirmed: start moving
                    self._selector.begin_move(mx, my)
                    self._state = AppState.MOVE

            elif gesture == Gesture.RESIZE:
                dist = self._detector.two_finger_distance(hand)
                self._selector.begin_resize(dist)
                self._state = AppState.RESIZE

            else:
                # Hand opened – deselect
                self._selector.deselect()
                self._state = AppState.IDLE
                self._pinch_frames = 0

        # ── MOVE state ────────────────────────────────────────────────────────
        elif self._state == AppState.MOVE:
            if gesture == Gesture.PINCH:
                mx, my = self._detector.pinch_midpoint(hand)
                self._selector.update_move(mx, my)
                self._release_frames = 0

            else:
                # Pinch released
                self._release_frames += 1
                if self._release_frames >= RELEASE_CONFIRM_FRAMES:
                    self._selector.end_move()
                    self._state = AppState.SELECT
                    self._release_frames = 0

        # ── RESIZE state ──────────────────────────────────────────────────────
        elif self._state == AppState.RESIZE:
            if gesture == Gesture.RESIZE:
                dist = self._detector.two_finger_distance(hand)
                self._selector.update_resize(dist)

            else:
                self._selector.end_resize()
                self._state = AppState.SELECT

    # ── keyboard handling ─────────────────────────────────────────────────────

    def _handle_key(self, key: int) -> bool:
        """Returns False to signal quit."""
        if key == KEY_QUIT or key == 27:   # Q or ESC
            return False
        elif key == KEY_CLEAR:
            self._canvas.clear()
            self._selector.deselect()
            self._state = AppState.IDLE
        elif key == KEY_UNDO:
            self._canvas.undo()
            self._selector.deselect()
        elif key == KEY_SAVE:
            self._save_screenshot()
        elif key == KEY_NEXT_COLOR:
            self._canvas.next_color()
        elif key == ord('d') and self._selector.selected_obj:
            self._selector.delete_selected()
            self._state = AppState.IDLE
        return True

    # ── rendering helpers ─────────────────────────────────────────────────────

    def _draw_hud(self, frame: np.ndarray, hand_detected: bool = False) -> None:
        """Render state + controls in the top-left corner."""
        color_dot   = self._canvas.current_color
        hand_label  = "Hand: DETECTED" if hand_detected else "Hand: NOT DETECTED"
        hand_color  = (0, 220, 80) if hand_detected else (0, 60, 220)
        lines = [
            f"State: {self._state.name}",
            f"Objects: {len(self._canvas.objects)}",
            f"[C]lear  [Z]Undo  [S]ave  [N]color  [D]elete  [Q]uit",
        ]
        y = 30
        for line in lines:
            cv2.putText(frame, line, (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, HUD_FONT_SCALE,
                        (0, 0, 0), HUD_THICKNESS + 2, cv2.LINE_AA)
            cv2.putText(frame, line, (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, HUD_FONT_SCALE,
                        HUD_COLOR, HUD_THICKNESS, cv2.LINE_AA)
            y += 25

        # Hand detection status
        cv2.putText(frame, hand_label, (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, HUD_FONT_SCALE,
                    (0, 0, 0), HUD_THICKNESS + 2, cv2.LINE_AA)
        cv2.putText(frame, hand_label, (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, HUD_FONT_SCALE,
                    hand_color, HUD_THICKNESS, cv2.LINE_AA)
        y += 25

        # Colour swatch
        cv2.rectangle(frame, (10, y), (40, y + 20), color_dot, -1)
        cv2.rectangle(frame, (10, y), (40, y + 20), HUD_COLOR, 1)
        cv2.putText(frame, "color", (46, y + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, HUD_COLOR, 1, cv2.LINE_AA)

    def _draw_cursor(self, frame: np.ndarray, hand: HandResult) -> None:
        """Draw a small circle at the index finger tip."""
        from core.gesture_detector import INDEX_TIP
        tip = hand.tip(INDEX_TIP)
        if tip:
            cv2.circle(frame, tip, 8, self._canvas.current_color, 2, cv2.LINE_AA)
            cv2.circle(frame, tip, 3, (255, 255, 255),              -1, cv2.LINE_AA)

    # ── utilities ─────────────────────────────────────────────────────────────

    def _save_screenshot(self) -> None:
        ts = time.strftime("%Y%m%d_%H%M%S")
        filename = f"ar_drawing_{ts}.png"
        ok, frame = self._cap.read()
        if ok:
            frame = cv2.flip(frame, 1)
            hand  = self._tracker.process(frame)
            if hand:
                self._update_state(hand)
            out = self._canvas.render(frame)
            cv2.imwrite(filename, out)
            print(f"[AppController] Screenshot saved: {filename}")

    @staticmethod
    def _init_camera() -> cv2.VideoCapture:
        cap = cv2.VideoCapture(CAMERA_INDEX)
        if not cap.isOpened():
            raise RuntimeError(
                f"Cannot open camera index {CAMERA_INDEX}. "
                "Check that your webcam is connected and not in use."
            )
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, 30)
        return cap

    def _cleanup(self) -> None:
        print("[AppController] Shutting down…")
        self._cap.release()
        self._tracker.close()
        cv2.destroyAllWindows()
