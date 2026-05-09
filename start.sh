#!/usr/bin/env bash
# start.sh – Set up and launch the Gesture-Based AR Drawing App

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$PROJECT_DIR/.venv"
REQUIREMENTS="$PROJECT_DIR/requirements.txt"
MAIN="$PROJECT_DIR/main.py"

# ── 1. Python check ───────────────────────────────────────────────────────────
PYTHON=$(command -v python3 || command -v python || true)
if [[ -z "$PYTHON" ]]; then
  echo "[ERROR] Python 3 not found. Install it from https://python.org"
  exit 1
fi

PY_VERSION=$("$PYTHON" -c "import sys; print(sys.version_info.major, sys.version_info.minor)")
PY_MAJOR=$(echo "$PY_VERSION" | cut -d' ' -f1)
PY_MINOR=$(echo "$PY_VERSION" | cut -d' ' -f2)

if [[ "$PY_MAJOR" -lt 3 || ( "$PY_MAJOR" -eq 3 && "$PY_MINOR" -lt 9 ) ]]; then
  echo "[ERROR] Python 3.9+ is required. Found: $("$PYTHON" --version)"
  exit 1
fi

echo "[INFO] Using $("$PYTHON" --version)"

# ── 2. Virtual environment ────────────────────────────────────────────────────
if [[ ! -d "$VENV_DIR" ]]; then
  echo "[INFO] Creating virtual environment at .venv …"
  "$PYTHON" -m venv "$VENV_DIR"
fi

# Activate
# shellcheck source=/dev/null
source "$VENV_DIR/bin/activate"

# ── 3. Dependencies ───────────────────────────────────────────────────────────
echo "[INFO] Installing / verifying dependencies …"
pip install --quiet --upgrade pip
pip install --quiet -r "$REQUIREMENTS"

# Quick import smoke-test
python3 - <<'PYCHECK'
import sys
missing = []
for pkg in ("cv2", "mediapipe", "numpy"):
    try:
        __import__(pkg)
    except ImportError:
        missing.append(pkg)
if missing:
    print(f"[ERROR] Failed to import: {', '.join(missing)}")
    sys.exit(1)
print("[INFO] All dependencies verified.")
PYCHECK

# ── 4. Hand landmarker model ──────────────────────────────────────────────────
MODEL_PATH="$PROJECT_DIR/hand_landmarker.task"
MODEL_URL="https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"

if [[ ! -f "$MODEL_PATH" ]]; then
  echo "[INFO] Downloading hand landmarker model (~28 MB) …"
  if command -v curl &>/dev/null; then
    curl -L --progress-bar "$MODEL_URL" -o "$MODEL_PATH" || {
      echo "[ERROR] curl download failed."
      rm -f "$MODEL_PATH"
      exit 1
    }
  elif command -v wget &>/dev/null; then
    wget -q --show-progress "$MODEL_URL" -O "$MODEL_PATH" || {
      echo "[ERROR] wget download failed."
      rm -f "$MODEL_PATH"
      exit 1
    }
  else
    echo "[ERROR] Neither curl nor wget found. Manually download the model:"
    echo "  $MODEL_URL"
    echo "Save it to: $MODEL_PATH"
    exit 1
  fi
  echo "[INFO] Model ready."
else
  echo "[INFO] Hand landmarker model already present."
fi

# ── 5. Camera permission reminder (macOS) ─────────────────────────────────────
if [[ "$(uname)" == "Darwin" ]]; then
  echo "[INFO] macOS detected. Make sure your terminal has Camera permission."
  echo "       System Settings → Privacy & Security → Camera"
fi

# ── 6. Launch ─────────────────────────────────────────────────────────────────
echo ""
echo "┌──────────────────────────────────────────────────┐"
echo "│        Gesture-Based AR Drawing App               │"
echo "│                                                   │"
echo "│  Gestures:                                        │"
echo "│    Index finger up (others folded) → Draw         │"
echo "│    Thumb + index pinch             → Select/Move  │"
echo "│    Index + middle spread           → Resize       │"
echo "│                                                   │"
echo "│  Keys: C=Clear  Z=Undo  N=Color  S=Save  Q=Quit  │"
echo "└──────────────────────────────────────────────────┘"
echo ""

cd "$PROJECT_DIR"
exec python3 "$MAIN"
