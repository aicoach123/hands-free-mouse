# core/object_selector.py
# Handles hit-testing, selection, movement, and scaling of DrawableObjects.
#
# Selection logic:
#   - On PINCH gesture, find the object whose stroke is closest to the
#     pinch midpoint within SELECT_RADIUS.
#   - While pinching, track delta of pinch midpoint to move the object.
#   - On RESIZE gesture, track the two-finger spread distance and derive
#     a scale factor relative to the spread at gesture onset.

from __future__ import annotations
from typing import Optional, Tuple
from core.drawable_object import DrawableObject
from core.drawing_canvas   import DrawingCanvas
from config import SELECT_RADIUS, RESIZE_SAMPLE_FRAMES


class ObjectSelector:
    """
    Manages which object is currently selected and applies transforms to it.

    State
    -----
    selected_obj      – the currently selected DrawableObject (or None)
    _last_pinch       – previous pinch midpoint for delta-move calculation
    _resize_ref_dist  – two-finger distance captured at resize gesture onset
    _resize_ref_scale – object scale captured at resize gesture onset
    _resize_frame_ctr – rate-limiter for scale updates
    """

    def __init__(self, canvas: DrawingCanvas) -> None:
        self._canvas            : DrawingCanvas          = canvas
        self.selected_obj       : Optional[DrawableObject] = None
        self._last_pinch        : Optional[Tuple[int, int]] = None
        self._resize_ref_dist   : Optional[float]           = None
        self._resize_ref_scale  : float                     = 1.0
        self._resize_frame_ctr  : int                       = 0

    # ── public API ────────────────────────────────────────────────────────────

    def try_select(self, px: int, py: int) -> Optional[DrawableObject]:
        """
        Attempt to select the object nearest to (px, py).
        Returns the selected object or None if nothing is close enough.
        Deselects all other objects.
        """
        best_obj  = None
        best_dist = float("inf")

        for obj in self._canvas.objects:
            for (ox, oy) in obj.transformed_points():
                d = ((ox - px) ** 2 + (oy - py) ** 2) ** 0.5
                if d < best_dist:
                    best_dist = d
                    best_obj  = obj

        # Deselect all
        for obj in self._canvas.objects:
            obj.selected = False

        if best_obj is not None and best_dist <= SELECT_RADIUS:
            best_obj.selected = True
            self.selected_obj = best_obj
            return best_obj

        self.selected_obj = None
        return None

    def begin_move(self, pinch_x: int, pinch_y: int) -> None:
        """Call once when the pinch-move interaction starts."""
        self._last_pinch = (pinch_x, pinch_y)

    def update_move(self, pinch_x: int, pinch_y: int) -> None:
        """Call every frame while the user is dragging a selected object."""
        if self.selected_obj is None or self._last_pinch is None:
            return
        dx = pinch_x - self._last_pinch[0]
        dy = pinch_y - self._last_pinch[1]
        self.selected_obj.move_by(dx, dy)
        self._last_pinch = (pinch_x, pinch_y)

    def end_move(self) -> None:
        self._last_pinch = None

    def begin_resize(self, dist: float) -> None:
        """
        Call once when the resize gesture starts.
        `dist` is the current two-finger spread in pixels.
        """
        if self.selected_obj is None:
            return
        self._resize_ref_dist  = dist
        self._resize_ref_scale = self.selected_obj.scale
        self._resize_frame_ctr = 0

    def update_resize(self, dist: float) -> None:
        """Call every frame during the resize gesture."""
        if self.selected_obj is None or self._resize_ref_dist is None:
            return

        self._resize_frame_ctr += 1
        if self._resize_frame_ctr < RESIZE_SAMPLE_FRAMES:
            return
        self._resize_frame_ctr = 0

        if self._resize_ref_dist < 1:
            return

        factor = dist / self._resize_ref_dist
        # Apply relative to the scale captured at gesture onset
        self.selected_obj.scale = max(
            0.1, min(10.0, self._resize_ref_scale * factor)
        )

    def end_resize(self) -> None:
        self._resize_ref_dist  = None
        self._resize_ref_scale = 1.0

    def deselect(self) -> None:
        if self.selected_obj:
            self.selected_obj.selected = False
        self.selected_obj = None
        self._last_pinch  = None
        self.end_resize()

    def delete_selected(self) -> None:
        if self.selected_obj:
            self._canvas.remove_object(self.selected_obj)
            self.selected_obj = None
