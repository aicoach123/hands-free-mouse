# core/hand_tracker.py
# Wraps the MediaPipe Tasks HandLandmarker (mp ≥ 0.10).
#
# The legacy mp.solutions.hands API was removed in 0.10+.
# This module uses the new mp.tasks.python.vision.HandLandmarker instead.

from __future__ import annotations
import time
import urllib.request
import os

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
import cv2

from config import (
    MP_MAX_HANDS,
    MP_MIN_DETECTION_CONF,
    MP_MIN_TRACKING_CONF,
)

# ── Landmark indices (MediaPipe canonical ordering) ────────────────────────────
WRIST        = 0
THUMB_TIP    = 4
INDEX_MCP    = 5
INDEX_TIP    = 8
MIDDLE_MCP   = 9
MIDDLE_TIP   = 12
RING_MCP     = 13
RING_TIP     = 16
PINKY_MCP    = 17
PINKY_TIP    = 20

# Skeleton edges for optional debug overlay
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # thumb
    (5, 6), (6, 7), (7, 8),                 # index
    (9, 10), (10, 11), (11, 12),            # middle
    (13, 14), (14, 15), (15, 16),           # ring
    (17, 18), (18, 19), (19, 20),           # pinky
    (0, 5), (5, 9), (9, 13), (13, 17), (0, 17),  # palm
]

_MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)
_MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "hand_landmarker.task")


class HandTracker:
    """
    Thin wrapper around mp.tasks.vision.HandLandmarker.

    Usage
    -----
    tracker = HandTracker()
    result  = tracker.process(bgr_frame)   # returns HandResult | None
    tracker.close()
    """

    def __init__(self, model_path: str = _MODEL_PATH) -> None:
        model_path = os.path.normpath(model_path)
        if not os.path.exists(model_path):
            self._download_model(model_path)

        base_options = mp_python.BaseOptions(model_asset_path=model_path)
        options = mp_vision.HandLandmarkerOptions(
            base_options               = base_options,
            running_mode               = mp_vision.RunningMode.VIDEO,
            num_hands                  = MP_MAX_HANDS,
            min_hand_detection_confidence = MP_MIN_DETECTION_CONF,
            min_hand_presence_confidence  = MP_MIN_TRACKING_CONF,
            min_tracking_confidence       = MP_MIN_TRACKING_CONF,
        )
        self._landmarker  = mp_vision.HandLandmarker.create_from_options(options)
        self._start_ms    = int(time.perf_counter() * 1000)

    # ── public API ─────────────────────────────────────────────────────────────

    def process(self, bgr_frame: np.ndarray) -> "HandResult | None":
        """
        Process one BGR frame.
        Returns a HandResult with pixel + normalised landmarks,
        or None if no hand is visible.
        """
        h, w = bgr_frame.shape[:2]
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        # MediaPipe requires a C-contiguous array
        if not rgb.flags['C_CONTIGUOUS']:
            rgb = np.ascontiguousarray(rgb)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # Timestamp must be strictly monotonically increasing (milliseconds)
        timestamp_ms = int(time.perf_counter() * 1000) - self._start_ms
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        if not result.hand_landmarks:
            return None

        raw_lms = result.hand_landmarks[0]   # list of NormalizedLandmark

        pixel = np.array(
            [(lm.x * w, lm.y * h) for lm in raw_lms],
            dtype=np.float32,
        )
        norm = np.array(
            [(lm.x, lm.y) for lm in raw_lms],
            dtype=np.float32,
        )

        return HandResult(pixel=pixel, norm=norm, w=w, h=h)

    def draw_landmarks(self, bgr_frame: np.ndarray,
                       hand_result: "HandResult") -> None:
        """
        Draw a neon glowing hand skeleton onto bgr_frame in-place.

        Pipeline:
          1. Draw thick connections + joint dots onto a black layer.
          2. Gaussian-blur that layer several times and add back (glow).
          3. Composite the crisp lines on top.
        """
        h, w = bgr_frame.shape[:2]
        bone_color  = (255, 210, 80)   # cyan-blue neon in BGR
        joint_color = (255, 255, 255)

        # ── 1. Crisp skeleton layer ───────────────────────────────────────────
        skeleton = np.zeros((h, w, 3), dtype=np.uint8)
        for a, b in HAND_CONNECTIONS:
            cv2.line(skeleton, hand_result.tip(a), hand_result.tip(b),
                     bone_color, 2, cv2.LINE_AA)
        for i in range(21):
            radius = 5 if i in (THUMB_TIP, INDEX_TIP, MIDDLE_TIP,
                                RING_TIP, PINKY_TIP) else 3
            cv2.circle(skeleton, hand_result.tip(i), radius,
                       joint_color, -1, cv2.LINE_AA)

        # ── 2. Glow: three blurred copies accumulated ─────────────────────────
        glow = np.zeros((h, w, 3), dtype=np.float32)
        for k, ksize in enumerate([15, 25, 35]):
            blurred = cv2.GaussianBlur(skeleton, (ksize, ksize), 0)
            alpha   = 0.45 / (k + 1)
            glow    = cv2.addWeighted(glow, 1.0,
                                      blurred.astype(np.float32), alpha, 0)
        glow_u8 = np.clip(glow, 0, 255).astype(np.uint8)

        # ── 3. Composite: glow first, then sharp skeleton on top ──────────────
        glow_mask = cv2.cvtColor(glow_u8, cv2.COLOR_BGR2GRAY)
        _, gm = cv2.threshold(glow_mask, 1, 255, cv2.THRESH_BINARY)
        gm3   = cv2.merge([gm, gm, gm])
        np.copyto(bgr_frame,
                  cv2.addWeighted(bgr_frame, 1.0, glow_u8, 0.7, 0),
                  where=gm3.astype(bool))

        skel_mask = cv2.cvtColor(skeleton, cv2.COLOR_BGR2GRAY)
        _, sm = cv2.threshold(skel_mask, 1, 255, cv2.THRESH_BINARY)
        sm3   = cv2.merge([sm, sm, sm])
        np.copyto(bgr_frame, skeleton, where=sm3.astype(bool))

    def close(self) -> None:
        self._landmarker.close()

    # ── private ────────────────────────────────────────────────────────────────

    @staticmethod
    def _download_model(path: str) -> None:
        import ssl, subprocess, shutil
        print(f"[HandTracker] Model not found. Downloading (~28 MB) → {path}")

        # 1. Try curl/wget via subprocess (macOS/Linux have correct system certs)
        for tool, args in [
            ("curl",  ["curl", "-L", "--progress-bar", _MODEL_URL, "-o", path]),
            ("wget",  ["wget", "-q", "--show-progress", _MODEL_URL, "-O", path]),
        ]:
            if shutil.which(tool):
                result = subprocess.run(args)
                if result.returncode == 0:
                    print("[HandTracker] Model downloaded successfully.")
                    return
                else:
                    # partial file – remove before trying next method
                    try: os.remove(path)
                    except OSError: pass

        # 2. urllib fallback – disable SSL verification (macOS Python cert issue)
        try:
            ctx = ssl.create_default_context()
            ctx.check_hostname = False
            ctx.verify_mode    = ssl.CERT_NONE
            with urllib.request.urlopen(_MODEL_URL, context=ctx) as resp:
                with open(path, "wb") as f:
                    f.write(resp.read())
            print("[HandTracker] Model downloaded successfully.")
        except Exception as exc:
            try: os.remove(path)
            except OSError: pass
            raise RuntimeError(
                f"Failed to download hand landmarker model: {exc}\n"
                f"Download it manually from:\n  {_MODEL_URL}\n"
                f"and save it to: {path}"
            ) from exc


# ── Data container ─────────────────────────────────────────────────────────────

class HandResult:
    """
    Immutable snapshot of one hand's landmarks for a single frame.

    Attributes
    ----------
    pixel : np.ndarray  shape (21, 2)  – landmark coords in image pixels
    norm  : np.ndarray  shape (21, 2)  – normalised [0,1] coords
    """

    __slots__ = ("pixel", "norm", "w", "h")

    def __init__(self, pixel: np.ndarray, norm: np.ndarray,
                 w: int, h: int) -> None:
        self.pixel = pixel
        self.norm  = norm
        self.w     = w
        self.h     = h

    def tip(self, idx: int) -> tuple[int, int]:
        """Return pixel position of landmark idx as (x, y) int tuple."""
        pt = self.pixel[idx]
        return int(pt[0]), int(pt[1])
