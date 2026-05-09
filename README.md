# ✋ Gesture-Based AR Drawing App

Draw glowing neon shapes in the air using only your hand — no mouse, no touchscreen, no stylus.

Built with **Python · OpenCV · MediaPipe**.

---

## What it looks like

- Black canvas with neon glowing strokes
- A cyan skeleton of your hand rendered live on screen
- Draw by raising your index finger, select/move shapes by pinching

---

## Features

| Feature | Description |
|---|---|
| ✏️ Air drawing | Raise your index finger to draw freehand strokes |
| 👌 Select & move | Pinch near a shape to grab and drag it |
| 🤏 Resize | Spread index + middle finger to scale a selected shape |
| 🖐️ Hand skeleton | Live glowing bone overlay of all 21 hand landmarks |
| 💡 Neon glow | All strokes rendered with a multi-layer Gaussian glow |
| 🎨 Color cycling | Press `N` to switch between 7 neon colors |
| ↩️ Undo / Clear | `Z` undoes the last stroke, `C` clears everything |
| 📸 Screenshot | `S` saves a PNG of the current canvas |

---

## Requirements

- Python 3.9+
- A webcam
- macOS / Linux / Windows

---

## Quick Start

```bash
git clone https://github.com/aicoach123/hands-free-mouse.git
cd hands-free-mouse
./start.sh
```

`start.sh` does everything automatically:
1. Checks your Python version
2. Creates a virtual environment (`.venv`)
3. Installs all dependencies
4. Downloads the MediaPipe hand model (~28 MB, first run only)
5. Launches the app

> **macOS users** — make sure your Terminal app has Camera permission:
> System Settings → Privacy & Security → Camera

---

## Keyboard Shortcuts

| Key | Action |
|-----|--------|
| `C` | Clear canvas |
| `Z` | Undo last stroke |
| `S` | Save screenshot as PNG |
| `N` | Cycle to next color |
| `D` | Delete selected shape |
| `Q` / `ESC` | Quit |

---

## Hand Gestures

| Gesture | How to do it | What it does |
|---------|-------------|--------------|
| **Draw** | Raise only your index finger (others folded) | Draws a line as you move |
| **Stop drawing** | Lower your index finger or open your hand | Saves the stroke |
| **Select** | Pinch thumb + index near a shape | Highlights the nearest shape |
| **Move** | Pinch and hold, then drag | Moves the selected shape |
| **Resize** | Raise index + middle finger and spread them apart | Scales the selected shape |
| **Deselect** | Open your hand fully | Releases the selection |

---

## Project Structure

```
hands-free-mouse/
│
├── main.py                  # Entry point — run this to start the app
├── config.py                # All tunable settings in one place
├── requirements.txt         # Python dependencies
├── start.sh                 # One-command setup & launch script
│
├── core/                    # Main application modules
│   ├── app_controller.py    # State machine — the brain of the app
│   ├── hand_tracker.py      # MediaPipe wrapper — detects hand landmarks
│   ├── gesture_detector.py  # Converts landmarks into gesture names
│   ├── drawing_canvas.py    # Manages strokes and renders the scene
│   ├── drawable_object.py   # A single saved stroke as a movable object
│   ├── object_selector.py   # Hit-testing, move, resize logic
│   └── shape_recognizer.py  # (Unused in drawing) Shape geometry library
│
└── utils/
    └── smoother.py          # Exponential Moving Average finger smoother
```

---

## How the Code Works — Module by Module

### `main.py`
The entry point. Checks that dependencies are installed, then creates and runs an `AppController`. Nothing else happens here.

---

### `config.py`
**Every tunable number lives here.** If the app feels wrong, this is the first file to edit.

```python
MP_MIN_DETECTION_CONF = 0.50   # Lower = detects hand in worse lighting
PINCH_THRESHOLD       = 45     # Pixel distance to count as a pinch
SMOOTHER_ALPHA        = 0.35   # 0.05 = very smooth, 1.0 = raw/jittery
STROKE_THICKNESS      = 4      # Drawing line width
```

---

### `core/hand_tracker.py`
Wraps MediaPipe's `HandLandmarker`. Each frame it:
1. Converts the BGR camera frame to RGB
2. Runs the ML model to find 21 hand landmarks
3. Returns a `HandResult` containing pixel coordinates of every joint

It also draws the glowing skeleton overlay using a 3-layer Gaussian blur glow effect.

**Key class:** `HandResult` — a snapshot of one hand's 21 landmark positions.

---

### `core/gesture_detector.py`
Reads a `HandResult` and returns a `Gesture` enum:

```
IDLE     – hand is relaxed / no clear gesture
DRAW     – index finger extended, all others folded
PINCH    – thumb tip and index tip are close together
RESIZE   – index + middle fingers both up and spread wide
```

Detection is purely geometric — it measures finger tip positions relative to their knuckle joints. No ML beyond the landmark detection.

---

### `core/drawing_canvas.py`
Owns two things:
- `_objects` — the list of all completed `DrawableObject` strokes
- `_active` — the current in-progress stroke (a list of points being added live)

On every frame, `render()` is called:
1. Draws all completed objects onto a black layer
2. Draws the active stroke on top
3. Applies the neon glow (Gaussian blur stacked 3 times)
4. Returns the composited frame

---

### `core/drawable_object.py`
Represents one completed stroke. Stores:
- `points` — the raw pixel path recorded while drawing
- `tx, ty` — translation offset (changed when user moves it)
- `scale` — size multiplier (changed when user resizes it)
- `selected` — whether to draw a bounding box and corner handles

The transform is applied at render time, not baked into the points, so move/resize can be undone without data loss.

---

### `core/object_selector.py`
Handles the selection interaction:
- **`try_select(x, y)`** — finds the stroke whose points are closest to `(x, y)` within `SELECT_RADIUS` pixels
- **`update_move(x, y)`** — computes the delta from the last pinch position and shifts the object
- **`update_resize(dist)`** — scales the object proportionally to the change in finger spread distance

---

### `core/app_controller.py`
The state machine. At any moment the app is in one of five states:

```
IDLE → (index up) → DRAWING
DRAWING → (pinch) → IDLE → SELECT
SELECT → (pinch hold + move) → MOVE
SELECT → (two-finger spread) → RESIZE
MOVE / RESIZE → (release) → SELECT
```

On every frame it:
1. Reads the camera
2. Runs hand tracking
3. Detects the gesture
4. Transitions state if needed
5. Renders the scene
6. Handles keyboard input

---

### `utils/smoother.py`
Applies **Exponential Moving Average (EMA)** to the finger tip position:

```
smoothed = smoothed + alpha × (raw - smoothed)
```

`alpha = 0.35` means each new position moves the estimate 35% toward the raw value. This removes jitter without adding noticeable lag. Also includes a **jitter gate** that ignores movements smaller than 4 pixels.

---

## Tuning the App

| Problem | Fix in `config.py` |
|---|---|
| Hand not detected | Lower `MP_MIN_DETECTION_CONF` to `0.3` |
| Drawing too jittery | Lower `SMOOTHER_ALPHA` to `0.15` |
| Drawing too laggy | Raise `SMOOTHER_ALPHA` to `0.6` |
| Accidental tiny strokes | Raise `MIN_STROKE_LENGTH` to `30` |
| Pinch triggers too easily | Raise `PINCH_THRESHOLD` to `60` |
| Pinch too hard to trigger | Lower `PINCH_THRESHOLD` to `30` |
| Lines too thin | Raise `STROKE_THICKNESS` to `6` |

---

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| `opencv-python` | ≥ 4.8 | Camera capture and rendering |
| `mediapipe` | ≥ 0.10 | Hand landmark detection (ML model) |
| `numpy` | ≥ 1.24 | Array math for geometry calculations |

---

## How to Extend This

**Add a new gesture**
1. Add a new value to the `Gesture` enum in `gesture_detector.py`
2. Add a detection method `_is_your_gesture(hand)` using landmark distances
3. Call it inside `GestureDetector.detect()`
4. Handle the new gesture in `AppController._handle_gesture()`

**Change the glow color**
Edit the `COLORS` list in `config.py` — colors are in BGR format (Blue, Green, Red).

**Show the camera feed**
In `app_controller.py`, change:
```python
black = np.zeros_like(frame)
output = self._canvas.render(black)
```
to:
```python
output = self._canvas.render(frame)
```

**Add a new tool (e.g. eraser)**
1. Add a new `AppState` in `app_controller.py`
2. Detect the gesture that activates it
3. In the new state, call `canvas.remove_object()` instead of `add_point()`

---

## Troubleshooting

**"Hand: NOT DETECTED" shown on screen**
- Improve lighting — point a light at your hand, not behind it
- Keep your hand 30–60 cm from the camera, fully in frame
- Lower `MP_MIN_DETECTION_CONF` to `0.3` in `config.py`

**App opens but camera is black**
- Grant Camera permission: System Settings → Privacy & Security → Camera
- Try changing `CAMERA_INDEX = 1` in `config.py` if you have multiple cameras

**`mediapipe` import error**
```bash
source .venv/bin/activate
pip install -r requirements.txt
```

**Strokes appear in wrong position**
The frame is horizontally mirrored (`cv2.flip(frame, 1)`) so the canvas feels like a mirror. This is intentional.
