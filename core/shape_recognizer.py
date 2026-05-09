# core/shape_recognizer.py
# Analyses a completed freehand stroke and snaps it to the nearest
# known shape when confidence is high enough.
#
# Supported shapes
# ────────────────
#   LINE       – PCA linearity + open-stroke check
#   CIRCLE     – ellipse-fit residual + polygon-corner gate
#   TRIANGLE   – 3-corner approximation + polygon-fit score
#   RECTANGLE  – 4-corner approximation + right-angle + polygon-fit
#   STAR       – radial-distance peak analysis (~5 outer tips)

from __future__ import annotations
import math
from enum import Enum
from typing import List, Optional, Tuple

import cv2
import numpy as np

from config import SHAPE_SNAP_CONFIDENCE


class ShapeType(Enum):
    FREEFORM   = "freeform"
    LINE       = "line"
    CIRCLE     = "circle"
    TRIANGLE   = "triangle"
    RECTANGLE  = "rectangle"
    STAR       = "star"


class ShapeRecognizer:
    """
    Stateless shape recogniser / regulariser.

    Usage
    -----
    recognizer = ShapeRecognizer()
    clean_pts, shape = recognizer.recognize(raw_points)
    """

    def recognize(
        self, points: List[Tuple[int, int]]
    ) -> Tuple[List[Tuple[int, int]], ShapeType]:
        """
        Returns (regularised_points, ShapeType).
        Freeform strokes are smoothed but not snapped to a shape.
        """
        if len(points) < 6:
            return points, ShapeType.FREEFORM

        pts = np.array(points, dtype=np.float32)

        scores: dict[ShapeType, float] = {
            ShapeType.LINE:      self._score_line(pts),
            ShapeType.CIRCLE:    self._score_circle(pts),
            ShapeType.TRIANGLE:  self._score_triangle(pts),
            ShapeType.RECTANGLE: self._score_rectangle(pts),
            ShapeType.STAR:      self._score_star(pts),
        }

        best       = max(scores, key=scores.get)   # type: ignore[arg-type]
        confidence = scores[best]

        if confidence < SHAPE_SNAP_CONFIDENCE:
            return self._smooth_freeform(pts), ShapeType.FREEFORM

        generators = {
            ShapeType.LINE:      self._make_line,
            ShapeType.CIRCLE:    self._make_ellipse,
            ShapeType.TRIANGLE:  self._make_triangle,
            ShapeType.RECTANGLE: self._make_rectangle,
            ShapeType.STAR:      self._make_star,
        }
        return generators[best](pts), best

    # ── Scoring ────────────────────────────────────────────────────────────────

    @staticmethod
    def _score_line(pts: np.ndarray) -> float:
        """Linearity via PCA, penalised when the stroke is closed."""
        centered  = pts - pts.mean(axis=0)
        _, s, _   = np.linalg.svd(centered, full_matrices=False)
        linearity = float(s[0] / (s[0] + s[1] + 1e-6))

        bbox_diag     = float(np.linalg.norm(pts.max(0) - pts.min(0)))
        closure_ratio = float(np.linalg.norm(pts[0] - pts[-1])) / (bbox_diag + 1e-6)
        openness      = float(np.clip(closure_ratio * 2, 0.0, 1.0))

        return linearity * openness

    @staticmethod
    def _score_circle(pts: np.ndarray) -> float:
        """
        Two-gate circle detector:

        Gate 1 – polygon exclusion:
            Simplify the stroke with approxPolyDP.  If it collapses to ≤ 5
            corners, it's a polygon (rectangle, triangle, star …) not a circle.

        Gate 2 – ellipse-fit residual:
            Fit an ellipse via cv2.fitEllipse and measure how close every point
            is to the ellipse boundary in normalised coordinates.
            A rectangle's flat sides sit AWAY from the ellipse boundary
            (avg residual ≈ 0.11), while a hand-drawn circle sits ON it
            (avg residual ≈ 0.02–0.08). The two populations are well-separated.
        """
        if not ShapeRecognizer._is_closed(pts):
            return 0.0
        if len(pts) < 5:
            return 0.0

        # Gate 1 – reject polygons (rectangle / triangle / star …)
        # At eps=0.04 a circle gives ≥ 7 corners; a rectangle gives 4.
        contour = pts.astype(np.int32).reshape(-1, 1, 2)
        peri    = cv2.arcLength(contour, True)
        approx  = cv2.approxPolyDP(contour, 0.04 * peri, True)
        if len(approx) <= 6:
            return 0.0   # too few corners → polygon, not a circle

        # Gate 2 – ellipse residual
        try:
            (cx, cy), (ma, mb), angle = cv2.fitEllipse(pts.astype(np.int32))
        except Exception:
            return 0.0

        a = ma / 2
        b = mb / 2
        if a < 1 or b < 1:
            return 0.0

        ar    = math.radians(angle)
        cos_a = math.cos(ar)
        sin_a = math.sin(ar)

        residuals: List[float] = []
        for px, py in pts:
            dx = float(px) - cx
            dy = float(py) - cy
            # Rotate into ellipse-aligned frame, then normalise by semi-axes.
            # A point exactly on the ellipse has normalised radius = 1.
            u = ( dx * cos_a + dy * sin_a) / a
            v = (-dx * sin_a + dy * cos_a) / b
            residuals.append(abs(math.hypot(u, v) - 1.0))

        avg_residual = float(np.mean(residuals))

        # Hand-drawn circles: residual ≈ 0.03–0.10
        # Rectangles (already gated out above): ≈ 0.11
        # Threshold 0.35 keeps the scoring generous for rough hand-drawn circles
        return float(max(0.0, 1.0 - avg_residual / 0.35))

    def _score_triangle(self, pts: np.ndarray) -> float:
        if not self._is_closed(pts):
            return 0.0
        corners = self._approx_corners(pts, 3)
        if corners is None or len(corners) != 3:
            return 0.0
        return self._polygon_fit(pts, corners)

    def _score_rectangle(self, pts: np.ndarray) -> float:
        if not self._is_closed(pts):
            return 0.0

        # Reject circle-like shapes: a circle simplifies to ≥ 7 corners at
        # eps=0.04, while a rectangle stays at 4.  Gate before expensive scoring.
        contour = pts.astype(np.int32).reshape(-1, 1, 2)
        peri    = cv2.arcLength(contour, True)
        approx  = cv2.approxPolyDP(contour, 0.04 * peri, True)
        if len(approx) > 5:
            return 0.0   # too many corners → circular / star, not a rectangle

        corners = self._approx_corners(pts, 4)
        if corners is None or len(corners) != 4:
            return 0.0
        fit   = self._polygon_fit(pts, corners)
        right = self._right_angle_score(corners)
        return float((fit + right) / 2)

    @staticmethod
    def _score_star(pts: np.ndarray) -> float:
        """
        Score using two signals from the radial-distance time-series:

          1. Peak count  – sample the distance-from-centroid at each stroke point,
                           smooth it, and count local maxima that are above 55 % of
                           the signal range.  A 5-pointed star → ~5 peaks.

          2. Radius ratio – outer tip radius vs inner valley radius.
                           Canonical 5-pointed star: r_inner / r_outer ≈ 0.38.
                           Accept anything in [0.15, 0.75].

          3. Concavity   – star area / hull area.  Stars fill only ~40-60 % of
                           their convex hull.
        """
        if not ShapeRecognizer._is_closed(pts):
            return 0.0

        cx, cy   = map(float, pts.mean(axis=0))
        centroid = np.array([cx, cy], dtype=np.float32)

        # ── Radial distance signal ────────────────────────────────────────────
        dists = np.linalg.norm(pts - centroid, axis=1)

        # Smooth over ~1/15th of the stroke length to remove micro-jitter
        n = len(dists)
        k = max(3, n // 15)
        if k % 2 == 0:
            k += 1
        kernel = np.ones(k) / k
        smooth = np.convolve(dists, kernel, mode='same')

        d_max   = float(smooth.max())
        d_min   = float(smooth.min())
        d_range = d_max - d_min

        if d_range < 10:   # nearly flat → not a star
            return 0.0

        # Threshold for "significant" peaks / valleys
        peak_thresh   = d_min + d_range * 0.55
        valley_thresh = d_min + d_range * 0.45

        # Minimum separation between two recognised peaks (~1/7 of stroke)
        min_sep = max(3, n // 7)

        # ── Find peaks (outer tips) ───────────────────────────────────────────
        peaks: List[int] = []
        for i in range(1, n - 1):
            if smooth[i] > smooth[i - 1] and smooth[i] > smooth[i + 1] and smooth[i] > peak_thresh:
                if not peaks or (i - peaks[-1]) >= min_sep:
                    peaks.append(i)
                elif smooth[i] > smooth[peaks[-1]]:
                    peaks[-1] = i   # replace with the taller nearby peak

        # ── Find valleys (inner crossing points) ─────────────────────────────
        valleys: List[int] = []
        for i in range(1, n - 1):
            if smooth[i] < smooth[i - 1] and smooth[i] < smooth[i + 1] and smooth[i] < valley_thresh:
                valleys.append(i)

        n_peaks = len(peaks)
        if n_peaks < 4 or n_peaks > 7:
            return 0.0

        # ── Peak count score (optimal = 5) ────────────────────────────────────
        peak_score = float(max(0.0, 1.0 - abs(n_peaks - 5) / 3.0))

        # ── Radius ratio score ────────────────────────────────────────────────
        r_outer = float(np.mean([smooth[p] for p in peaks]))
        if not valleys:
            return 0.0
        r_inner = float(np.mean([smooth[v] for v in valleys]))
        ratio   = r_inner / (r_outer + 1e-6)

        if ratio < 0.15 or ratio > 0.75:
            return 0.0

        # Score peaks near the canonical 0.38 ratio for a regular star
        ratio_score = float(max(0.0, 1.0 - abs(ratio - 0.38) / 0.35))

        # ── Concavity score ───────────────────────────────────────────────────
        contour    = pts.astype(np.int32).reshape(-1, 1, 2)
        hull       = cv2.convexHull(contour)
        hull_area  = cv2.contourArea(hull)
        fill_area  = cv2.contourArea(contour)
        if hull_area < 1:
            return 0.0
        concavity = 1.0 - fill_area / hull_area    # 0 = convex, 1 = fully concave
        if concavity < 0.20:
            return 0.0
        concavity_score = float(min(1.0, concavity / 0.45))

        return float((peak_score + ratio_score + concavity_score) / 3)

    # ── Generators ─────────────────────────────────────────────────────────────

    @staticmethod
    def _make_line(pts: np.ndarray) -> List[Tuple[int, int]]:
        n    = max(30, len(pts) // 3)
        line = np.linspace(pts[0], pts[-1], n)
        return [(int(x), int(y)) for x, y in line]

    @staticmethod
    def _make_ellipse(pts: np.ndarray) -> List[Tuple[int, int]]:
        try:
            (cx, cy), (ma, mb), angle = cv2.fitEllipse(pts.astype(np.int32))
        except Exception:
            cx, cy = map(float, pts.mean(axis=0))
            ma     = float(pts[:, 0].max() - pts[:, 0].min())
            mb     = float(pts[:, 1].max() - pts[:, 1].min())
            angle  = 0.0
        a, b = ma / 2, mb / 2
        ar   = math.radians(angle)
        result: List[Tuple[int, int]] = []
        for i in range(81):
            t   = 2 * math.pi * i / 80
            x   =  a * math.cos(t)
            y   =  b * math.sin(t)
            rx_ = x * math.cos(ar) - y * math.sin(ar)
            ry_ = x * math.sin(ar) + y * math.cos(ar)
            result.append((int(cx + rx_), int(cy + ry_)))
        return result

    def _make_triangle(self, pts: np.ndarray) -> List[Tuple[int, int]]:
        corners = self._approx_corners(pts, 3)
        if corners is None:
            return self._smooth_freeform(pts)
        return self._corners_to_dense(corners, closed=True)

    def _make_rectangle(self, pts: np.ndarray) -> List[Tuple[int, int]]:
        """
        Use the detected corners directly so the user's proportions
        (rectangle vs square) are preserved exactly.
        """
        corners = self._approx_corners(pts, 4)
        if corners is None:
            return self._smooth_freeform(pts)
        return self._corners_to_dense(corners, closed=True)

    @staticmethod
    def _make_star(pts: np.ndarray) -> List[Tuple[int, int]]:
        """
        Clean 5-pointed star aligned to the drawn shape.

        Outer radius → average distance of the 5 convex-hull vertices
                       that are farthest from the centroid.
        Inner radius → outer × 0.38 (canonical regular-star ratio).
        Start angle  → direction of the single farthest point in the stroke.
        """
        cx, cy   = map(float, pts.mean(axis=0))
        centroid = np.array([cx, cy], dtype=np.float32)

        hull    = cv2.convexHull(pts.astype(np.int32)).reshape(-1, 2).astype(np.float32)
        h_dists = np.linalg.norm(hull - centroid, axis=1)
        r_outer = float(h_dists.mean())
        r_inner = r_outer * 0.38

        # Align to the farthest sampled stroke point
        all_dists   = np.linalg.norm(pts - centroid, axis=1)
        farthest    = pts[int(np.argmax(all_dists))]
        start_angle = math.atan2(float(farthest[1] - cy), float(farthest[0] - cx))

        # 10-point star: outer at even indices, inner at odd indices
        star_pts: List[Tuple[int, int]] = []
        for i in range(10):
            angle = start_angle + math.pi * i / 5   # 36° steps
            r     = r_outer if i % 2 == 0 else r_inner
            star_pts.append((int(cx + r * math.cos(angle)),
                             int(cy + r * math.sin(angle))))
        star_pts.append(star_pts[0])   # close the star

        result: List[Tuple[int, int]] = []
        for i in range(len(star_pts) - 1):
            p1, p2 = star_pts[i], star_pts[i + 1]
            for t in np.linspace(0, 1, 20, endpoint=False):
                result.append((int(p1[0] + t * (p2[0] - p1[0])),
                               int(p1[1] + t * (p2[1] - p1[1]))))
        result.append(star_pts[-1])
        return result

    @staticmethod
    def _smooth_freeform(pts: np.ndarray) -> List[Tuple[int, int]]:
        """Moving-average smooth – keeps intent, removes jitter."""
        n = len(pts)
        k = max(3, min(n // 6, 11))
        if k % 2 == 0:
            k += 1
        kernel = np.ones(k) / k
        xs = np.convolve(pts[:, 0], kernel, mode='same')
        ys = np.convolve(pts[:, 1], kernel, mode='same')
        return [(int(x), int(y)) for x, y in zip(xs, ys)]

    # ── Geometry helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _is_closed(pts: np.ndarray, threshold: float = 0.22) -> bool:
        bbox_diag = float(np.linalg.norm(pts.max(0) - pts.min(0)))
        return (
            bbox_diag > 0
            and float(np.linalg.norm(pts[0] - pts[-1])) / bbox_diag < threshold
        )

    @staticmethod
    def _approx_corners(pts: np.ndarray, target: int) -> Optional[np.ndarray]:
        """
        Binary-search Douglas-Peucker epsilon to land on exactly `target` corners.
        Returns (N, 2) float32 or None if we cannot get within ±1.
        """
        contour    = pts.astype(np.int32).reshape(-1, 1, 2)
        peri       = cv2.arcLength(contour, True)
        lo, hi     = 0.001, 0.5
        best, best_diff = None, float("inf")

        for _ in range(25):
            mid    = (lo + hi) / 2
            approx = cv2.approxPolyDP(contour, mid * peri, True)
            n      = len(approx)
            diff   = abs(n - target)
            if diff < best_diff:
                best_diff = diff
                best      = approx.reshape(-1, 2).astype(np.float32)
            if n > target:
                lo = mid
            elif n < target:
                hi = mid
            else:
                return approx.reshape(-1, 2).astype(np.float32)

        return best if best_diff <= 1 else None

    @staticmethod
    def _polygon_fit(pts: np.ndarray, corners: np.ndarray) -> float:
        """Mean proximity of every stroke point to its nearest polygon edge (0-1)."""
        n     = len(corners)
        edges = [(corners[i], corners[(i + 1) % n]) for i in range(n)]
        bbox  = float(np.linalg.norm(pts.max(0) - pts.min(0)))
        if bbox < 1:
            return 0.0
        total = sum(
            min(ShapeRecognizer._seg_dist(pt, p1, p2) for p1, p2 in edges)
            for pt in pts
        )
        return float(max(0.0, 1.0 - (total / len(pts)) / (bbox * 0.15)))

    @staticmethod
    def _right_angle_score(corners: np.ndarray) -> float:
        """How close are all interior angles to 90° (0-1)."""
        n    = len(corners)
        devs = []
        for i in range(n):
            v1    = corners[(i - 1) % n] - corners[i]
            v2    = corners[(i + 1) % n] - corners[i]
            cos_a = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
            angle = math.degrees(math.acos(float(np.clip(cos_a, -1.0, 1.0))))
            devs.append(abs(angle - 90))
        return float(max(0.0, 1.0 - float(np.mean(devs)) / 45))

    @staticmethod
    def _seg_dist(pt: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> float:
        seg = p2 - p1
        t   = float(np.clip(np.dot(pt - p1, seg) / (np.dot(seg, seg) + 1e-6), 0.0, 1.0))
        return float(np.linalg.norm(pt - (p1 + t * seg)))

    @staticmethod
    def _corners_to_dense(corners: np.ndarray, closed: bool,
                           ppe: int = 25) -> List[Tuple[int, int]]:
        """Interpolate `ppe` points along each polygon edge."""
        n     = len(corners)
        pairs = n if closed else n - 1
        result: List[Tuple[int, int]] = []
        for i in range(pairs):
            p1 = corners[i]
            p2 = corners[(i + 1) % n]
            ep = (i == pairs - 1)
            for t in np.linspace(0, 1, ppe, endpoint=ep):
                result.append((int(p1[0] + t * (p2[0] - p1[0])),
                                int(p1[1] + t * (p2[1] - p1[1]))))
        return result
