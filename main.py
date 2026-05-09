#!/usr/bin/env python3
# main.py  –  Entry point for the Gesture-Based AR Drawing App
#
# Usage:
#   python main.py
#
# Keyboard shortcuts (all work while the window is focused):
#   C  – clear canvas
#   Z  – undo last stroke
#   S  – save screenshot as PNG
#   N  – cycle to next colour
#   D  – delete the selected object
#   Q  – quit  (ESC also works)
#
# Hand gestures:
#   Index finger up (others folded)   → DRAWING mode
#   Thumb + index pinch               → SELECT / MOVE
#   Index + middle spread             → RESIZE selected object
#   Open hand / no gesture            → IDLE

import sys
import traceback


def main() -> None:
    # Lazy import so we get a clean error if dependencies are missing
    try:
        import cv2          # noqa: F401
        import mediapipe    # noqa: F401
        import numpy        # noqa: F401
    except ImportError as e:
        print(
            f"\n[ERROR] Missing dependency: {e}\n"
            "Install all dependencies with:\n"
            "    pip install -r requirements.txt\n"
        )
        sys.exit(1)

    from core.app_controller import AppController

    try:
        controller = AppController()
        controller.run()
    except RuntimeError as e:
        print(f"\n[ERROR] {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")
    except Exception:
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
