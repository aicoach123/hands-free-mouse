# core/gesture_detector.py
# Maps a HandResult → a named Gesture enum value.
#
# Gesture rules (all measured in pixel space):
#
#   DRAW    – index finger extended, all others folded.
#             Detected when index tip is clearly above its MCP joint
#             and other finger tips are below their respective MCP joints.
#
#   PINCH   – thumb tip and index tip are within PINCH_THRESHOLD pixels.
#
#   RESIZE  – this detector accepts an OPTIONAL second hand dict and fires
#             RESIZE when both hands are visible and both are pinching.
#             Single-hand resize: index + middle tips close together while
#             index tip distance to thumb > PINCH_THRESHOLD (open two-finger
#             spread).
#
#   IDLE    – everything else.

from __future__ import annotations
from enum import Enum, auto
import math
import numpy as np
from config import PINCH_THRESHOLD
from core.hand_tracker import (
    HandResult,
    THUMB_TIP, INDEX_TIP, INDEX_MCP,
    MIDDLE_TIP, MIDDLE_MCP,
    RING_TIP, PINKY_TIP,
)

# MCP joint indices not exported from hand_tracker
RING_MCP  = 13
PINKY_MCP = 17


class Gesture(Enum):
    IDLE   = auto()
    DRAW   = auto()   # index finger up, others down
    PINCH  = auto()   # thumb + index pinched
    RESIZE = auto()   # two-finger spread (index + middle up, spread wide)


class GestureDetector:
    """
    Stateless classifier: given a HandResult returns a Gesture.
    """

    # ── public ────────────────────────────────────────────────────────────────

    def detect(self, hand: HandResult) -> Gesture:
        """Return the dominant gesture for this hand in this frame."""
        # Pinch takes priority so selection works even when index is up
        if self._is_pinch(hand):
            return Gesture.PINCH

        # Two-finger spread → resize
        if self._is_two_finger_spread(hand):
            return Gesture.RESIZE

        # Index only → draw
        if self._is_index_up(hand):
            return Gesture.DRAW

        return Gesture.IDLE

    # ── internals ─────────────────────────────────────────────────────────────

    @staticmethod
    def _dist(hand: HandResult, a: int, b: int) -> float:
        """Euclidean pixel distance between two landmark indices."""
        pa, pb = hand.pixel[a], hand.pixel[b]
        return math.hypot(pa[0] - pb[0], pa[1] - pb[1])

    @staticmethod
    def _is_finger_up(hand: HandResult, tip: int, mcp: int) -> bool:
        """
        Returns True when the finger tip is higher (lower y value) than its MCP.
        We add a small margin so the finger must be clearly extended.
        """
        margin = 15  # pixels
        return hand.pixel[tip][1] < hand.pixel[mcp][1] - margin

    def _is_index_up(self, hand: HandResult) -> bool:
        index_up  = self._is_finger_up(hand, INDEX_TIP,  INDEX_MCP)
        middle_up = self._is_finger_up(hand, MIDDLE_TIP, MIDDLE_MCP)
        ring_up   = self._is_finger_up(hand, RING_TIP,   RING_MCP)
        pinky_up  = self._is_finger_up(hand, PINKY_TIP,  PINKY_MCP)

        # Only index must be up; others should be folded
        return index_up and not middle_up and not ring_up and not pinky_up

    def _is_pinch(self, hand: HandResult) -> bool:
        d = self._dist(hand, THUMB_TIP, INDEX_TIP)
        return d < PINCH_THRESHOLD

    def _is_two_finger_spread(self, hand: HandResult) -> bool:
        """
        Index AND middle both extended, with a notable spread between their tips.
        This is used as the single-hand resize gesture.
        """
        index_up  = self._is_finger_up(hand, INDEX_TIP,  INDEX_MCP)
        middle_up = self._is_finger_up(hand, MIDDLE_TIP, MIDDLE_MCP)
        ring_up   = self._is_finger_up(hand, RING_TIP,   RING_MCP)
        pinky_up  = self._is_finger_up(hand, PINKY_TIP,  PINKY_MCP)

        if not (index_up and middle_up) or ring_up or pinky_up:
            return False

        # Spread must be at least 2× the pinch threshold to avoid confusion
        spread = self._dist(hand, INDEX_TIP, MIDDLE_TIP)
        return spread > PINCH_THRESHOLD * 2

    # ── helpers used by AppController ─────────────────────────────────────────

    @staticmethod
    def index_tip(hand: HandResult) -> tuple[int, int]:
        return hand.tip(INDEX_TIP)

    @staticmethod
    def pinch_midpoint(hand: HandResult) -> tuple[int, int]:
        """Midpoint between thumb tip and index tip – the 'cursor' when pinching."""
        tx, ty = hand.pixel[THUMB_TIP]
        ix, iy = hand.pixel[INDEX_TIP]
        return int((tx + ix) / 2), int((ty + iy) / 2)

    @staticmethod
    def two_finger_distance(hand: HandResult) -> float:
        """Distance between index tip and middle tip (used for resize scaling)."""
        idx = hand.pixel[INDEX_TIP]
        mid = hand.pixel[MIDDLE_TIP]
        return math.hypot(idx[0] - mid[0], idx[1] - mid[1])

    @staticmethod
    def two_finger_midpoint(hand: HandResult) -> tuple[int, int]:
        idx = hand.pixel[INDEX_TIP]
        mid = hand.pixel[MIDDLE_TIP]
        return int((idx[0] + mid[0]) / 2), int((idx[1] + mid[1]) / 2)
