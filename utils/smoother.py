# utils/smoother.py
# Exponential Moving Average smoother + jitter gate.
#
# Why a custom smoother instead of a library?
#   MediaPipe already applies Kalman filtering internally, but the landmarks
#   still exhibit sub-pixel jitter that looks noisy when drawn as a line.
#   A light EMA on top gives perceptibly smoother strokes without adding lag.

import math
from config import SMOOTHER_ALPHA, JITTER_MIN_DIST


class PointSmoother:
    """
    Smooths a stream of (x, y) points using Exponential Moving Average.

    Also applies a jitter gate: if the new point is closer than
    JITTER_MIN_DIST pixels to the current estimate it is ignored,
    preventing microscopic drift from generating accidental strokes.
    """

    def __init__(self, alpha: float = SMOOTHER_ALPHA,
                 jitter_threshold: float = JITTER_MIN_DIST):
        self._alpha     = alpha
        self._jitter    = jitter_threshold
        self._sx: float | None = None   # smoothed x
        self._sy: float | None = None   # smoothed y

    # ── public ────────────────────────────────────────────────────────────────

    def update(self, x: float, y: float) -> tuple[int, int]:
        """
        Feed a raw landmark point; get back the smoothed pixel position.
        On first call the smoother initialises to the given point exactly.
        """
        if self._sx is None:
            self._sx, self._sy = float(x), float(y)
        else:
            dx = x - self._sx
            dy = y - self._sy
            if math.hypot(dx, dy) < self._jitter:
                # Movement is within jitter threshold – keep current estimate
                pass
            else:
                self._sx += self._alpha * dx
                self._sy += self._alpha * dy

        return int(self._sx), int(self._sy)

    def reset(self) -> None:
        """Forget history (e.g. when the hand disappears from frame)."""
        self._sx = None
        self._sy = None

    @property
    def is_initialised(self) -> bool:
        return self._sx is not None
