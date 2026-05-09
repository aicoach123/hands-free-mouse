# ── Gesture-Based AR Drawing App ─────────────────────────────────────────────
# config.py  –  All tuneable constants in one place.
# ─────────────────────────────────────────────────────────────────────────────

# ── Camera ────────────────────────────────────────────────────────────────────
CAMERA_INDEX       = 0
FRAME_WIDTH        = 1280
FRAME_HEIGHT       = 720

# ── MediaPipe Hand Tracking ───────────────────────────────────────────────────
MP_MAX_HANDS           = 1          # number of hands to track simultaneously
MP_MIN_DETECTION_CONF  = 0.50       # lowered – more permissive in poor lighting
MP_MIN_TRACKING_CONF   = 0.50

# ── Gesture thresholds ────────────────────────────────────────────────────────
# Distance (pixels) between thumb tip and index tip to count as a pinch
PINCH_THRESHOLD        = 45
# Minimum finger-up fraction required to enter DRAWING mode
DRAW_FINGER_THRESHOLD  = 0.6        # not used yet – reserved for future grip detection

# ── Smoothing ─────────────────────────────────────────────────────────────────
# Exponential moving average alpha:  1 = no smoothing, 0.05 = heavy smoothing
SMOOTHER_ALPHA         = 0.35
# Ignore finger movements smaller than this (pixels) to kill micro-jitter
JITTER_MIN_DIST        = 4

# ── Stroke / drawing ──────────────────────────────────────────────────────────
DEFAULT_COLOR          = (0, 255, 180)   # neon cyan-green in BGR
STROKE_THICKNESS       = 4
# Minimum stroke length (pixels) before it is saved as an object (anti-ghost)
MIN_STROKE_LENGTH      = 15

# ── Glow effect ───────────────────────────────────────────────────────────────
GLOW_LAYERS            = 3    # how many blur passes to stack
GLOW_KERNEL_SIZE       = 21   # blur kernel (must be odd)

# ── Selection ─────────────────────────────────────────────────────────────────
# Max pixel distance from pinch midpoint to nearest stroke point to select it
SELECT_RADIUS          = 40
# Padding added to the bounding box visualisation
BBOX_PADDING           = 12
# Corner handle size
HANDLE_RADIUS          = 8

# ── Resize ────────────────────────────────────────────────────────────────────
# Minimum number of frames between resize snapshots (rate-limits scale jitter)
RESIZE_SAMPLE_FRAMES   = 3

# ── Colour palette (BGR) ─────────────────────────────────────────────────────
COLORS = [
    (0,   255, 180),   # 0 – neon cyan-green   (default)
    (255,  50,  50),   # 1 – neon blue
    ( 50, 255,  50),   # 2 – neon green
    ( 50,  50, 255),   # 3 – neon red
    (255, 200,   0),   # 4 – neon yellow
    (255,   0, 200),   # 5 – neon magenta
    (200, 200, 200),   # 6 – white
]

# ── UI ────────────────────────────────────────────────────────────────────────
WINDOW_TITLE   = "AR Hand Drawing"
HUD_FONT_SCALE = 0.65
HUD_THICKNESS  = 2
HUD_COLOR      = (220, 220, 220)

# ── Shape snapping ────────────────────────────────────────────────────────────
# Minimum confidence (0-1) to snap a stroke to a known shape.
# Lower = more aggressive snapping. Raise if you see false snaps.
SHAPE_SNAP_CONFIDENCE = 0.68

# Keyboard shortcuts
KEY_CLEAR       = ord('c')
KEY_UNDO        = ord('z')
KEY_SAVE        = ord('s')
KEY_NEXT_COLOR  = ord('n')
KEY_TOGGLE_SNAP = ord('t')   # toggle shape-snapping on/off
KEY_QUIT        = ord('q')
