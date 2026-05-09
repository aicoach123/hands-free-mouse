# core/drawable_object.py
# A single completed stroke stored as an editable object.
#
# Each DrawableObject holds:
#   - its original polyline (list of (x,y) points)
#   - a transform (translation + uniform scale) applied at render time
#   - colour + thickness
#
# The transform is kept separate from the raw points so we can
# round-trip scale/move without accumulating float drift.

from __future__ import annotations
import numpy as np
import cv2
from dataclasses import dataclass
from typing import List, Tuple
from config import STROKE_THICKNESS, BBOX_PADDING, HANDLE_RADIUS


@dataclass
class DrawableObject:
    """
    An immutable-point stroke that can be moved and scaled non-destructively.

    points      – pixel points (may be regularised by ShapeRecognizer)
    color       – BGR tuple
    shape_label – human-readable shape name set by ShapeRecognizer
    tx, ty      – translation offset applied at render time
    scale       – uniform scale factor applied around the stroke centroid
    """

    points    : List[Tuple[int, int]]
    color     : Tuple[int, int, int]
    thickness : int  = STROKE_THICKNESS
    tx          : float = 0.0
    ty          : float = 0.0
    scale       : float = 1.0
    selected    : bool  = False

    # ── geometry ──────────────────────────────────────────────────────────────

    @property
    def centroid(self) -> Tuple[float, float]:
        """Mean of raw points (before transform)."""
        if not self.points:
            return (0.0, 0.0)
        xs = [p[0] for p in self.points]
        ys = [p[1] for p in self.points]
        return (sum(xs) / len(xs), sum(ys) / len(ys))

    def transformed_points(self) -> List[Tuple[int, int]]:
        """
        Apply scale (around centroid) then translate.
        Returns integer pixel coords ready for cv2.polylines.
        """
        cx, cy = self.centroid
        result = []
        for px, py in self.points:
            # scale around centroid
            sx = cx + (px - cx) * self.scale
            sy = cy + (py - cy) * self.scale
            # translate
            result.append((int(sx + self.tx), int(sy + self.ty)))
        return result

    def bounding_box(self) -> Tuple[int, int, int, int]:
        """
        Returns (x1, y1, x2, y2) of the axis-aligned bounding box
        of the transformed points, with BBOX_PADDING applied.
        """
        pts = self.transformed_points()
        if not pts:
            return (0, 0, 0, 0)
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return (
            min(xs) - BBOX_PADDING,
            min(ys) - BBOX_PADDING,
            max(xs) + BBOX_PADDING,
            max(ys) + BBOX_PADDING,
        )

    def contains_point(self, x: int, y: int, radius: float) -> bool:
        """
        True if (x, y) is within `radius` pixels of any transformed point.
        Used for hit-testing during selection.
        """
        for px, py in self.transformed_points():
            if (px - x) ** 2 + (py - y) ** 2 <= radius ** 2:
                return True
        return False

    # ── transform mutators ────────────────────────────────────────────────────

    def move_by(self, dx: float, dy: float) -> None:
        self.tx += dx
        self.ty += dy

    def apply_scale(self, factor: float) -> None:
        """Multiply current scale by factor, clamped to [0.1, 10]."""
        self.scale = max(0.1, min(10.0, self.scale * factor))

    # ── rendering ─────────────────────────────────────────────────────────────

    def draw(self, canvas: np.ndarray) -> None:
        """Draw the stroke onto canvas in-place."""
        pts = self.transformed_points()
        if len(pts) < 2:
            return
        pts_arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [pts_arr], False, self.color,
                      self.thickness, cv2.LINE_AA)

    def draw_selected(self, canvas: np.ndarray) -> None:
        """Draw stroke + selection bounding box + corner handles."""
        self.draw(canvas)
        x1, y1, x2, y2 = self.bounding_box()

        # Dashed bounding box (drawn as 4 separate segments for simplicity)
        box_color = (255, 255, 255)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, 1, cv2.LINE_AA)

        # Corner handles
        for cx, cy in [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]:
            cv2.circle(canvas, (cx, cy), HANDLE_RADIUS, self.color, -1, cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), HANDLE_RADIUS, box_color,  1,  cv2.LINE_AA)
