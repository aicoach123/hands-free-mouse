# core/drawing_canvas.py
# Manages the list of completed DrawableObjects and the in-progress stroke.
#
# Rendering pipeline:
#   1.  Draw each completed object onto a transparent overlay.
#   2.  Draw the active (in-progress) stroke on the same overlay.
#   3.  Produce a glow effect by blurring a copy of the overlay and blending.
#   4.  Alpha-composite the overlay onto the camera frame.

from __future__ import annotations
import cv2
import numpy as np
from typing import List, Optional, Tuple
from core.drawable_object  import DrawableObject
from config import (
    DEFAULT_COLOR,
    STROKE_THICKNESS,
    MIN_STROKE_LENGTH,
    GLOW_LAYERS,
    GLOW_KERNEL_SIZE,
    COLORS,
)


class DrawingCanvas:
    """
    Owns all drawn objects and the current active stroke.

    Public interface
    ----------------
    start_stroke(color)          – begin a new stroke
    add_point(x, y)              – append to active stroke
    finish_stroke() -> obj|None  – commit active stroke as a DrawableObject
    cancel_stroke()              – discard active stroke without saving
    render(bgr_frame) -> frame   – composite all strokes onto the camera frame
    undo()                       – remove the most-recently-added object
    clear()                      – remove all objects
    """

    def __init__(self, width: int, height: int) -> None:
        self._w = width
        self._h = height
        self._objects   : List[DrawableObject] = []
        self._active    : Optional[List[Tuple[int, int]]] = None
        self._color     : Tuple[int, int, int] = DEFAULT_COLOR
        self._color_idx : int = 0

    # ── stroke lifecycle ──────────────────────────────────────────────────────

    def start_stroke(self, color: Optional[Tuple[int, int, int]] = None) -> None:
        self._active = []
        if color:
            self._color = color

    def add_point(self, x: int, y: int) -> None:
        if self._active is not None:
            # Only append if the point differs from the last stored point
            if not self._active or (x, y) != self._active[-1]:
                self._active.append((x, y))

    def finish_stroke(self) -> Optional[DrawableObject]:
        """
        Commit the active stroke as-is, no modification.
        Returns the new DrawableObject, or None if the stroke was too short.
        """
        if self._active is None:
            return None

        pts = self._active
        self._active = None

        if len(pts) < 2 or self._stroke_length(pts) < MIN_STROKE_LENGTH:
            return None

        obj = DrawableObject(points=pts, color=self._color,
                             thickness=STROKE_THICKNESS)
        self._objects.append(obj)
        return obj

    def cancel_stroke(self) -> None:
        self._active = None

    # ── object management ─────────────────────────────────────────────────────

    def add_object(self, obj: DrawableObject) -> None:
        """External code can also inject objects directly."""
        self._objects.append(obj)

    def remove_object(self, obj: DrawableObject) -> None:
        if obj in self._objects:
            self._objects.remove(obj)

    def undo(self) -> None:
        if self._objects:
            self._objects.pop()

    def clear(self) -> None:
        self._objects.clear()
        self._active = None

    def next_color(self) -> Tuple[int, int, int]:
        self._color_idx = (self._color_idx + 1) % len(COLORS)
        self._color = COLORS[self._color_idx]
        return self._color

    @property
    def objects(self) -> List[DrawableObject]:
        return self._objects

    @property
    def active_points(self) -> Optional[List[Tuple[int, int]]]:
        return self._active

    @property
    def current_color(self) -> Tuple[int, int, int]:
        return self._color

    # ── rendering ─────────────────────────────────────────────────────────────

    def render(self, bgr_frame: np.ndarray) -> np.ndarray:
        """
        Returns a new frame with all strokes composited on top.
        Does NOT modify bgr_frame in place.
        """
        # Stroke layer: black background, all strokes drawn here
        stroke_layer = np.zeros((self._h, self._w, 3), dtype=np.uint8)

        for obj in self._objects:
            if obj.selected:
                obj.draw_selected(stroke_layer)
            else:
                obj.draw(stroke_layer)

        # Active (in-progress) stroke
        if self._active and len(self._active) >= 2:
            pts = np.array(self._active, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(stroke_layer, [pts], False, self._color,
                          STROKE_THICKNESS, cv2.LINE_AA)

        # Glow effect: blur the stroke layer and add it back
        glow = self._make_glow(stroke_layer)

        # Composite: camera frame + glow + crisp stroke on top
        out = bgr_frame.copy()
        mask = cv2.cvtColor(glow, cv2.COLOR_BGR2GRAY)
        _, alpha = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)
        alpha3 = cv2.merge([alpha, alpha, alpha])

        # Blend glow
        glow_blend = cv2.addWeighted(out, 1.0, glow, 0.6, 0)
        np.copyto(out, glow_blend,
                  where=alpha3.astype(bool))

        # Blend crisp strokes on top
        stroke_mask  = cv2.cvtColor(stroke_layer, cv2.COLOR_BGR2GRAY)
        _, sm = cv2.threshold(stroke_mask, 1, 255, cv2.THRESH_BINARY)
        sm3  = cv2.merge([sm, sm, sm])
        np.copyto(out, stroke_layer, where=sm3.astype(bool))

        return out

    # ── private ───────────────────────────────────────────────────────────────

    @staticmethod
    def _stroke_length(pts: List[Tuple[int, int]]) -> float:
        total = 0.0
        for i in range(1, len(pts)):
            dx = pts[i][0] - pts[i - 1][0]
            dy = pts[i][1] - pts[i - 1][1]
            total += (dx * dx + dy * dy) ** 0.5
        return total

    @staticmethod
    def _make_glow(stroke_layer: np.ndarray) -> np.ndarray:
        """
        Stack GLOW_LAYERS successive Gaussian blurs and accumulate.
        Each layer uses a progressively larger kernel to spread the light.
        """
        glow = np.zeros_like(stroke_layer, dtype=np.float32)
        k = GLOW_KERNEL_SIZE
        for i in range(GLOW_LAYERS):
            kernel = k + i * 10
            if kernel % 2 == 0:
                kernel += 1
            blurred = cv2.GaussianBlur(stroke_layer, (kernel, kernel), 0)
            alpha_i = 0.4 / (i + 1)   # strongest for first layer
            glow = cv2.addWeighted(glow, 1.0,
                                   blurred.astype(np.float32), alpha_i, 0)
        return np.clip(glow, 0, 255).astype(np.uint8)
