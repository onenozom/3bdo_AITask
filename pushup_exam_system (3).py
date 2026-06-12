"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          AI PUSH-UP EXAM SYSTEM  —  Production Edition                      ║
║  OpenCV · YOLOv8 Pose · NumPy · SQLite3 · Tkinter                          ║
║                                                                              ║
║  Counting technique ported from utils.py / main.py reference project:       ║
║   • align_points_to_fixed_reference_line  (body normalisation)              ║
║   • getAngle   (shoulder-elbow-wrist joint angle)                           ║
║   • draw_pushup_bar  (vertical UP/DOWN progress bar)                        ║
║   • draw_pts / draw_connection  (skeleton rendering)                        ║
║   • draw_counter  (nose/elbow Y-position counting logic)                    ║
║   • process_side   (L / R / F side processing)                              ║
╚══════════════════════════════════════════════════════════════════════════════╝

Install:
    pip install opencv-python ultralytics numpy

Run:
    python pushup_exam_system.py

Keys  (inside the CV window):
    SPACE  → start exam
    Q      → quit
    R      → reset
"""

# ──────────────────────────────────────────────────────────────────────────────
#  IMPORTS
# ──────────────────────────────────────────────────────────────────────────────
import cv2
import numpy as np
import sqlite3
import math
import time
import tkinter as tk
from datetime import datetime
from collections import deque

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("[WARN] ultralytics not installed — pip install ultralytics")


# ──────────────────────────────────────────────────────────────────────────────
#  CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────
EXAM_DURATION    = 120          # seconds
PASS_THRESHOLD   = 20           # reps needed to PASS
CAMERA_INDEX     = 0
FRAME_W          = 1280
FRAME_H          = 720
PANEL_W          = 320          # right info panel width
DB_PATH          = "pushup_exam.db"

# ── YOLOv8 Pose keypoint indices (COCO) ──────────────────────────────────────
KP = dict(
    NOSE=0,
    L_SHOULDER=5,  R_SHOULDER=6,
    L_ELBOW=7,     R_ELBOW=8,
    L_WRIST=9,     R_WRIST=10,
    L_HIP=11,      R_HIP=12,
    L_KNEE=13,     R_KNEE=14,
    L_ANKLE=15,    R_ANKLE=16,
)

# Skeleton body connections (index pairs inside a side_indices list)
CONNECTION_BODY     = [(1, 2), (2, 3), (1, 4), (4, 5), (5, 6), (1, 6)]
CONNECTION_RELATIVE = [(2, 3), (3, 4), (4, 5), (2, 5)]

# Colors (BGR)
C_GREEN   = (0, 230, 80)
C_RED     = (0, 60, 255)
C_YELLOW  = (0, 220, 255)
C_WHITE   = (255, 255, 255)
C_DARK    = (18, 18, 28)
C_ACCENT  = (0, 200, 255)
C_PANEL   = (22, 26, 38)
C_PINK    = (255, 0, 255)
C_MAGENTA = (255, 0, 255)


# ══════════════════════════════════════════════════════════════════════════════
#  ── UTILS  (ported 1-to-1 from your utils.py, integrated here) ──────────────
# ══════════════════════════════════════════════════════════════════════════════

def rotate_point(pt, center, angle_deg):
    """Rotate a 2-D point around a centre by angle_deg degrees.
    Accepts (x, y) or (x, y, conf) — only first two values are used."""
    angle_rad = math.radians(angle_deg)
    x, y   = pt[0], pt[1]          # safe slice: ignores conf if present
    cx, cy = center[0], center[1]
    cos_a, sin_a = math.cos(angle_rad), math.sin(angle_rad)
    xs, ys = x - cx, y - cy
    return (xs * cos_a - ys * sin_a + cx,
            xs * sin_a + ys * cos_a + cy)


def align_points_to_fixed_reference_line(
        points, pt1, pt2, frame, mode,
        fixed_start, fixed_y=50, fixed_length=400, padding=15):
    """
    Normalise body keypoints onto a fixed reference line so the skeleton
    is always the same scale/orientation regardless of how far away the
    person is standing or which side they face.

    Ported directly from utils.py → align_points_to_fixed_reference_line.
    """
    h, w = frame.shape[:2]

    # Strip confidence channel if present (YOLOv8 gives x,y,conf)
    pt1 = (float(pt1[0]), float(pt1[1]))
    pt2 = (float(pt2[0]), float(pt2[1]))
    points = [(float(p[0]), float(p[1])) for p in points]

    # ── Step 1: original line vector ─────────────────────────────────────────
    dx, dy   = pt2[0] - pt1[0], pt2[1] - pt1[1]
    orig_len = math.hypot(dx, dy)
    if orig_len < 1e-6:
        return [(padding, padding)] * len(points)   # degenerate guard
    center   = ((pt1[0] + pt2[0]) / 2, (pt1[1] + pt2[1]) / 2)

    # ── Step 2: rotate to horizontal ─────────────────────────────────────────
    angle   = -math.degrees(math.atan2(dy, dx))
    rot     = [rotate_point(p, center, angle) for p in points]
    rot_pt1 = rotate_point(pt1, center, angle)
    rot_pt2 = rotate_point(pt2, center, angle)
    rot_ctr = ((rot_pt1[0] + rot_pt2[0]) / 2, (rot_pt1[1] + rot_pt2[1]) / 2)

    # ── Step 3: scale to fixed_length ────────────────────────────────────────
    scale  = fixed_length / orig_len
    scaled = [(rot_ctr[0] + (x - rot_ctr[0]) * scale,
               rot_ctr[1] + (y - rot_ctr[1]) * scale) for x, y in rot]

    # ── Step 4: shift to fixed position ──────────────────────────────────────
    if mode == 'F':
        scaled_pt1 = (rot_ctr[0] + (rot_pt1[0] - rot_ctr[0]) * scale,
                      rot_ctr[1] + (rot_pt1[1] - rot_ctr[1]) * scale)
        shift_x = fixed_start[0] - scaled_pt1[0]
        shift_y = fixed_start[1] - scaled_pt1[1]
    else:
        shift_x = w / 2 - rot_ctr[0]
        shift_y = fixed_y - rot_ctr[1]

    shifted = [(x + shift_x, y + shift_y) for x, y in scaled]

    # ── Step 5: clamp inside frame ────────────────────────────────────────────
    return [(max(padding, min(w - padding, x)),
             max(padding, min(h - padding, y))) for x, y in shifted]


def get_angle(img, pt1, pt2, pt3, color=(255, 255, 0), thickness=2, font_scale=0.55):
    """
    Compute the joint angle at pt2 formed by pt1→pt2→pt3.
    Draws the angle label on `img`.
    Returns (img, angle_deg).

    Ported from utils.py → getAngle.
    """
    a, b, c = np.array(pt1[:2]), np.array(pt2[:2]), np.array(pt3[:2])
    v1 = a - b
    v2 = c - b
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return img, 0
    dot   = np.clip(np.dot(v1 / n1, v2 / n2), -1.0, 1.0)
    angle = int(round(np.degrees(np.arccos(dot))))
    cv2.putText(img, f'{angle}°',
                (int(pt2[0]) + 13, int(pt2[1])),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness, cv2.LINE_AA)
    return img, angle


def draw_line(img, pt1, pt2, color=(255, 255, 255)):
    """Draw a thick line between two float-coordinate points (accepts x,y or x,y,conf)."""
    cv2.line(img,
             (int(pt1[0]), int(pt1[1])),
             (int(pt2[0]), int(pt2[1])),
             color, 3, cv2.LINE_AA)
    return img


def draw_pts(img, points):
    """
    Draw keypoint circles (green fill + magenta border).
    Ported from utils.py → draw_pts.
    """
    for pt in points:
        x, y = int(pt[0]), int(pt[1])   # safe: ignores conf if present
        cv2.circle(img, (x, y), 7,  (0, 255, 0),  -1)          # green filled
        cv2.circle(img, (x, y), 10, C_MAGENTA,      2)          # magenta border
    return img


def draw_connection(img, points, connection):
    """
    Draw skeleton lines between indexed point pairs.
    Last connection is drawn red; others white.
    Ported from utils.py → draw_connection.
    """
    for k, (i, j) in enumerate(connection):
        if i < len(points) and j < len(points):
            color = (0, 0, 255) if k == len(connection) - 1 else (255, 255, 255)
            img = draw_line(img, points[i], points[j], color)
    return img


def draw_pushup_bar(frame, angle, min_angle=70, max_angle=180):
    """
    Vertical progress bar:  red top half = UP phase,  green bottom half = DOWN phase.
    Ported from utils.py → draw_pushup_bar.
    """
    angle      = max(min(angle, max_angle), min_angle)
    bar_x      = frame.shape[1] - 70   # right edge of camera panel
    bar_w      = 28
    bar_h      = 200
    bar_y      = (frame.shape[0] - bar_h) // 2
    mid_angle  = (min_angle + max_angle) // 2
    half_h     = bar_h // 2

    # background
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                  (230, 230, 230), -1)

    if angle < mid_angle:           # DOWN phase → green
        ratio = (mid_angle - angle) / (mid_angle - min_angle)
        fill  = int(half_h * ratio)
        cv2.rectangle(frame,
                      (bar_x, bar_y + half_h),
                      (bar_x + bar_w, bar_y + half_h + fill),
                      (0, 255, 0), -1)
    else:                           # UP phase → red
        ratio = (angle - mid_angle) / (max_angle - mid_angle)
        fill  = int(half_h * ratio)
        cv2.rectangle(frame,
                      (bar_x, bar_y + half_h - fill),
                      (bar_x + bar_w, bar_y + half_h),
                      (0, 0, 255), -1)

    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                  (50, 50, 50), 2)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, "UP",   (bar_x - 2, bar_y - 10),
                font, 0.5, (0, 0, 255), 2)
    cv2.putText(frame, "DOWN", (bar_x - 8, bar_y + bar_h + 22),
                font, 0.5, (0, 255, 0), 2)
    return frame


def draw_counter_badge(img, counter):
    """
    Pink quarter-circle badge in the top-left corner with the rep count.
    Ported from utils.py → draw_counter (badge section only).
    """
    cv2.ellipse(img, (0, 0), (110, 110), 0, 0, 90, C_PINK, -1)

    if counter < 10:
        scale, thick, pos = 2.0, 4, (18, 68)
    elif counter < 100:
        scale, thick, pos = 2.0, 4, (4,  68)
    else:
        scale, thick, pos = 1.2, 3, (4,  62)

    cv2.putText(img, str(counter), pos,
                cv2.FONT_HERSHEY_COMPLEX, scale, C_WHITE, thick, cv2.LINE_AA)
    return img


def count_pushup(angle, nose_y, elbow_y, counter, stage):
    """
    Push-up counting logic using:
      • Elbow angle (shoulder–elbow–wrist) for phase detection
      • Relative nose / elbow Y for DOWN confirmation
    Ported from utils.py → draw_counter (logic section).

    Returns (counter, stage).
    """
    # Going DOWN: elbow bends (<95°) and elbow is above nose in frame
    if angle < 95 and elbow_y < nose_y and stage == 'up':
        stage = 'down'

    # Going UP: elbow extends (>130°) — count the rep
    elif angle > 130 and stage == 'down':
        counter += 1
        stage = 'up'

    return counter, stage


# ══════════════════════════════════════════════════════════════════════════════
#  PROCESS SIDE  (mirrors main.py → process_side)
# ══════════════════════════════════════════════════════════════════════════════

def process_side(frame, p, side_indices, relative_indices,
                 anchor_idx, counter, stage,
                 fixed_start, fixed_length, mode, pt1, pt2):
    """
    Full pipeline for one body side:
      1. Extract keypoints for this side.
      2. Draw raw skeleton on live frame.
      3. Compute shoulder–elbow–wrist angle.
      4. Align / normalise to fixed reference line.
      5. Draw aligned skeleton.
      6. Draw push-up bar.
      7. Update counter with nose/elbow logic.

    Mirrors main.py → process_side.
    """
    # Guard: all required indices must exist and be non-zero
    all_idx = side_indices + relative_indices + [anchor_idx, anchor_idx+2, anchor_idx+4]
    if max(all_idx) >= len(p):
        return frame, counter, stage
    if any(np.all(p[i] == 0) for i in [anchor_idx, anchor_idx+2, anchor_idx+4]):
        return frame, counter, stage

    # 1. Extract keypoints
    side_pts     = [p[i] for i in side_indices]
    relative_pts = [p[i] for i in relative_indices]

    # 2. Draw raw skeleton
    frame = draw_pts(frame, side_pts)
    frame = draw_connection(frame, side_pts, CONNECTION_BODY)

    # 3. Joint angle  (shoulder → elbow → wrist)
    frame, angle_deg = get_angle(frame, p[anchor_idx], p[anchor_idx+2], p[anchor_idx+4])

    # 4. Align to fixed reference
    aligned_pts = align_points_to_fixed_reference_line(
        relative_pts, pt1, pt2, frame, mode,
        fixed_start=fixed_start, fixed_length=fixed_length
    )

    # 5. Draw aligned skeleton (skip first two helper points → draw from [2:])
    frame = draw_pts(frame, aligned_pts[2:])
    frame = draw_connection(frame, aligned_pts, CONNECTION_RELATIVE)

    # 6. Push-up progress bar
    frame = draw_pushup_bar(frame, angle_deg)

    # 7. Count using nose/elbow Y-position logic
    #    aligned_pts[0] = nose,  aligned_pts[1] = elbow
    nose_y  = aligned_pts[0][1]
    elbow_y = aligned_pts[1][1]
    counter, stage = count_pushup(angle_deg, nose_y, elbow_y, counter, stage)

    return frame, counter, stage


# ══════════════════════════════════════════════════════════════════════════════
#  DATABASE MANAGER
# ══════════════════════════════════════════════════════════════════════════════

class DatabaseManager:
    """SQLite persistence — auto-creates table on first run."""

    def __init__(self, path=DB_PATH):
        self.path = path
        self._init()

    def _init(self):
        with sqlite3.connect(self.path) as con:
            con.execute("""
                CREATE TABLE IF NOT EXISTS exam_results (
                    id           INTEGER PRIMARY KEY AUTOINCREMENT,
                    pushup_count INTEGER NOT NULL,
                    status       TEXT    NOT NULL,
                    exam_date    TEXT    NOT NULL,
                    exam_time    TEXT    NOT NULL,
                    duration_s   INTEGER NOT NULL
                )
            """)
        print(f"[DB] Ready → {self.path}")

    def save(self, count: int, status: str, duration_s: int) -> int:
        now = datetime.now()
        with sqlite3.connect(self.path) as con:
            cur = con.execute(
                "INSERT INTO exam_results VALUES (NULL,?,?,?,?,?)",
                (count, status,
                 now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S"),
                 duration_s)
            )
        print(f"[DB] Saved id={cur.lastrowid}  count={count}  status={status}")
        return cur.lastrowid

    def all_results(self):
        with sqlite3.connect(self.path) as con:
            return con.execute(
                "SELECT * FROM exam_results ORDER BY id DESC"
            ).fetchall()


# ══════════════════════════════════════════════════════════════════════════════
#  INFO PANEL RENDERER
# ══════════════════════════════════════════════════════════════════════════════

class PanelRenderer:
    """Builds the right-side dark information panel as a numpy image."""

    def __init__(self, w=PANEL_W, h=FRAME_H):
        self.w, self.h = w, h

    def build(self, counter, time_left, stage,
              angle, body_ok, exam_active, exam_done, final_status, fps) -> np.ndarray:
        p = np.full((self.h, self.w, 3), C_PANEL, dtype=np.uint8)

        # subtle grid
        for y in range(0, self.h, 40):
            cv2.line(p, (0, y), (self.w, y), (30, 34, 50), 1)
        for x in range(0, self.w, 40):
            cv2.line(p, (x, 0), (x, self.h), (30, 34, 50), 1)

        # top accent bar
        cv2.rectangle(p, (0, 0), (self.w, 4), C_ACCENT, -1)

        y = 30
        self._ctext(p, "PUSH-UP EXAM", y, C_WHITE, 0.72, 2);      y += 22
        self._ctext(p, "AI ASSESSMENT SYSTEM", y, C_ACCENT, 0.40); y += 32
        cv2.line(p, (14, y), (self.w-14, y), (60, 65, 90), 1);    y += 18

        # ── metric cards ─────────────────────────────────────────────────────
        self._card(p, "PUSH-UPS", str(counter), y,
                   C_GREEN if counter >= PASS_THRESHOLD else C_ACCENT); y += 72

        mins, secs = int(time_left)//60, int(time_left)%60
        t_col = C_GREEN if time_left > 30 else (C_YELLOW if time_left > 10 else C_RED)
        self._card(p, "TIME LEFT", f"{mins}:{secs:02d}", y, t_col); y += 72

        s_col = C_GREEN if stage == 'up' else C_RED
        self._card(p, "STAGE", stage.upper(), y, s_col);           y += 72

        f_col = C_GREEN if body_ok else C_RED
        self._card(p, "POSTURE", "GOOD" if body_ok else "BAD", y, f_col); y += 72

        cv2.line(p, (14, y), (self.w-14, y), (60, 65, 90), 1);    y += 14

        # ── angle bar ────────────────────────────────────────────────────────
        self._angle_bar(p, angle, y);                               y += 48

        # ── progress / result ─────────────────────────────────────────────────
        if exam_done and final_status:
            passed = final_status == "PASSED"
            rc = C_GREEN if passed else C_RED
            cv2.rectangle(p, (10, y), (self.w-10, y+60), rc, -1)
            cv2.rectangle(p, (10, y), (self.w-10, y+60), C_WHITE, 1)
            self._ctext(p, "RESULT",      y+16, C_WHITE, 0.45)
            self._ctext(p, final_status,  y+46, C_WHITE, 0.90, 2)
            y += 68
            if not passed:
                needed = PASS_THRESHOLD - counter
                self._ctext(p, f"needed {needed} more", y,
                            (160,160,160), 0.40)
        elif not exam_active and not exam_done:
            self._ctext(p, "SPACE = start exam", y+14, C_YELLOW, 0.46)
        else:
            prog = min(counter / PASS_THRESHOLD, 1.0)
            self._progress(p, prog, y+8)

        # ── FPS + hint ────────────────────────────────────────────────────────
        cv2.putText(p, f"FPS {fps:.0f}", (10, self.h-22),
                    cv2.FONT_HERSHEY_DUPLEX, 0.38, (90,90,110), 1, cv2.LINE_AA)
        self._ctext(p, "[Q] Quit  [R] Reset  [S] Stop", self.h-8,
                    (80,80,100), 0.36)
        return p

    # ── helpers ───────────────────────────────────────────────────────────────
    def _ctext(self, img, text, y, color, scale=0.55, thick=1):
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, thick)
        x = (self.w - tw) // 2
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_DUPLEX,
                    scale, (0,0,0), thick+2, cv2.LINE_AA)
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_DUPLEX,
                    scale, color, thick, cv2.LINE_AA)

    def _card(self, img, label, value, y, color):
        m, h = 12, 64
        cv2.rectangle(img, (m, y), (self.w-m, y+h), (32,36,52), -1)
        cv2.rectangle(img, (m, y), (self.w-m, y+h), color, 1)
        cv2.rectangle(img, (m, y), (m+4,     y+h), color, -1)
        cv2.putText(img, label, (m+10, y+20),
                    cv2.FONT_HERSHEY_DUPLEX, 0.36, (140,145,175), 1, cv2.LINE_AA)
        vs = 0.90 if len(value) <= 5 else 0.65
        cv2.putText(img, value, (m+10, y+52),
                    cv2.FONT_HERSHEY_DUPLEX, vs, color, 2, cv2.LINE_AA)

    def _angle_bar(self, img, angle, y):
        m = 14
        bw = self.w - m*2
        bh = 14
        filled = int(bw * min(angle / 180.0, 1.0))
        col = C_GREEN if angle >= 160 else C_RED
        cv2.putText(img, f"BODY ANGLE  {angle:.0f}deg",
                    (m, y+10), cv2.FONT_HERSHEY_DUPLEX,
                    0.36, (140,145,175), 1, cv2.LINE_AA)
        cv2.rectangle(img, (m, y+14), (m+bw, y+14+bh), (45,48,65), -1)
        if filled > 0:
            cv2.rectangle(img, (m, y+14), (m+filled, y+14+bh), col, -1)
        tx = m + int(bw * 160 / 180)
        cv2.line(img, (tx, y+12), (tx, y+30), C_WHITE, 1)

    def _progress(self, img, prog, y):
        m = 14
        bw = self.w - m*2
        bh = 16
        filled = int(bw * prog)
        col = C_GREEN if prog >= 1.0 else C_ACCENT
        cv2.putText(img, f"PROGRESS  {int(prog*100)}%",
                    (m, y-4), cv2.FONT_HERSHEY_DUPLEX,
                    0.36, (140,145,175), 1, cv2.LINE_AA)
        cv2.rectangle(img, (m, y+4), (m+bw, y+4+bh), (45,48,65), -1)
        if filled > 0:
            cv2.rectangle(img, (m, y+4), (m+filled, y+4+bh), col, -1)


# ══════════════════════════════════════════════════════════════════════════════
#  EXAM CONTROLLER  — main processing loop
# ══════════════════════════════════════════════════════════════════════════════

class ExamController:
    def __init__(self, side='L'):
        """
        side: 'L' = left, 'R' = right, 'F' = front (both sides).
        """
        self.side   = side.upper()
        self.db     = DatabaseManager()
        self.panel  = PanelRenderer()

        # State
        self.counter      = 0
        self.stage        = 'up'
        self.exam_active  = False
        self.exam_done    = False
        self.start_time   = 0.0
        self.time_left    = float(EXAM_DURATION)
        self.final_status = ""
        self.last_angle   = 0.0
        self.body_ok      = False

        # FPS
        self._fps_buf = deque(maxlen=30)
        self._fps     = 0.0

        # YOLO
        self.model = None

    # ── model / camera ────────────────────────────────────────────────────────
    def load_model(self):
        if not YOLO_AVAILABLE:
            print("[MODEL] ultralytics unavailable.")
            return False
        try:
            print("[MODEL] Loading yolov8n-pose.pt …")
            self.model = YOLO("yolov8n-pose.pt")
            print("[MODEL] OK")
            return True
        except Exception as e:
            print(f"[MODEL] {e}")
            return False

    # ── exam lifecycle ────────────────────────────────────────────────────────
    def _start(self):
        if self.exam_active or self.exam_done:
            return
        self.counter      = 0
        self.stage        = 'up'
        self.start_time   = time.time()
        self.time_left    = float(EXAM_DURATION)
        self.final_status = ""
        self.exam_active  = True
        self.exam_done    = False
        print("[EXAM] Started")

    def _end(self, reason="timer"):
        if not self.exam_active:
            return
        self.exam_active = False
        self.exam_done   = True
        status = "PASSED" if self.counter >= PASS_THRESHOLD else "FAILED"
        self.final_status = status
        dur = int(time.time() - self.start_time)
        self.db.save(self.counter, status, dur)
        print(f"[EXAM] Ended ({reason}) → {self.counter} reps → {status}")

    def _reset(self):
        self.counter      = 0
        self.stage        = 'up'
        self.exam_active  = False
        self.exam_done    = False
        self.time_left    = float(EXAM_DURATION)
        self.final_status = ""
        print("[EXAM] Reset")

    # ── inference ─────────────────────────────────────────────────────────────
    def _infer(self, frame):
        """Return list of (17, 3) numpy arrays — one per person."""
        if self.model is None:
            return []
        try:
            res = self.model(frame, conf=0.45, verbose=False)
            out = []
            for r in res:
                if r.keypoints is not None:
                    for kps in r.keypoints.data:
                        out.append(kps.cpu().numpy())
            return out
        except Exception as e:
            print(f"[INFER] {e}")
            return []

    # ── FPS tick ─────────────────────────────────────────────────────────────
    def _tick_fps(self):
        now = time.time()
        self._fps_buf.append(now)
        if len(self._fps_buf) >= 2:
            self._fps = (len(self._fps_buf)-1) / max(
                self._fps_buf[-1] - self._fps_buf[0], 1e-9)

    # ── main run ─────────────────────────────────────────────────────────────
    def run(self):
        cap = cv2.VideoCapture(CAMERA_INDEX)
        if not cap.isOpened():
            print("[CAM] Cannot open camera.")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
        cap.set(cv2.CAP_PROP_FPS, 30)

        self.load_model()
        win = "Push-Up Exam System"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, FRAME_W + PANEL_W, FRAME_H)

        print("[INFO] SPACE=start  Q=quit  R=reset  S=stop")

        while True:
            ret, frame = cap.read()
            if not ret:
                print("[CAM] Frame error.")
                break

            frame = cv2.flip(frame, 1)
            frame = cv2.resize(frame, (FRAME_W, FRAME_H))
            self._tick_fps()

            # ── Timer update ─────────────────────────────────────────────────
            if self.exam_active:
                elapsed = time.time() - self.start_time
                self.time_left = max(0.0, EXAM_DURATION - elapsed)
                if self.time_left <= 0:
                    self._end("timer")

            # ── YOLO inference ───────────────────────────────────────────────
            persons = self._infer(frame) if (self.exam_active or not self.exam_done) else []

            if persons:
                p = persons[0]      # use first detected person

                # ── side processing (mirrors main.py) ────────────────────────
                # LEFT side  (or FRONT uses both)
                if self.side in ('L', 'F') and len(p) > 15:
                    pt1 = p[KP['L_SHOULDER']]
                    pt2 = p[KP['L_ANKLE']]
                    frame, self.counter, self.stage = process_side(
                        frame, p,
                        side_indices=[0, 5, 7, 9, 11, 13, 15],
                        relative_indices=[0, 7, 5, 11, 13, 15],
                        anchor_idx=5,           # L_SHOULDER=5  L_ELBOW=7  L_WRIST=9
                        counter=self.counter,
                        stage=self.stage,
                        fixed_start=(FRAME_W - 500, 50),
                        fixed_length=400,
                        mode=self.side,
                        pt1=pt1, pt2=pt2,
                    )

                # RIGHT side  (or FRONT uses both)
                if self.side in ('R', 'F') and len(p) > 16:
                    pt1 = p[KP['R_ANKLE']]
                    pt2 = p[KP['R_SHOULDER']]
                    frame, self.counter, self.stage = process_side(
                        frame, p,
                        side_indices=[0, 6, 8, 10, 12, 14, 16],
                        relative_indices=[0, 8, 6, 12, 14, 16],
                        anchor_idx=6,           # R_SHOULDER=6  R_ELBOW=8  R_WRIST=10
                        counter=self.counter,
                        stage=self.stage,
                        fixed_start=(190, 50),
                        fixed_length=400,
                        mode=self.side,
                        pt1=pt1, pt2=pt2,
                    )

                # body angle for display (shoulder-hip-ankle)
                ls = p[KP['L_SHOULDER']]; lh = p[KP['L_HIP']]; la = p[KP['L_ANKLE']]
                if not (np.all(ls[:2]==0) or np.all(lh[:2]==0) or np.all(la[:2]==0)):
                    v1 = ls[:2] - lh[:2]
                    v2 = la[:2] - lh[:2]
                    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
                    if n1 > 1e-6 and n2 > 1e-6:
                        dot = np.clip(np.dot(v1/n1, v2/n2), -1, 1)
                        self.last_angle = float(np.degrees(np.arccos(dot)))
                        self.body_ok = self.last_angle >= 160

            # ── Counter badge (pink quarter circle, top-left) ─────────────────
            if self.exam_active or self.exam_done:
                frame = draw_counter_badge(frame, self.counter)

            # ── Idle overlay ─────────────────────────────────────────────────
            if not self.exam_active and not self.exam_done:
                ov = frame.copy()
                cv2.rectangle(ov, (0,0), (FRAME_W, FRAME_H), (0,0,0), -1)
                cv2.addWeighted(ov, 0.45, frame, 0.55, 0, frame)
                cv2.putText(frame, "READY",
                            (FRAME_W//2 - 80, FRAME_H//2 - 14),
                            cv2.FONT_HERSHEY_DUPLEX, 1.6, C_ACCENT, 3, cv2.LINE_AA)
                cv2.putText(frame, f"Side: {self.side}   SPACE = begin",
                            (FRAME_W//2 - 150, FRAME_H//2 + 36),
                            cv2.FONT_HERSHEY_DUPLEX, 0.55, C_WHITE, 1, cv2.LINE_AA)

            # ── Side label ───────────────────────────────────────────────────
            side_label = {"L":"LEFT SIDE","R":"RIGHT SIDE","F":"FRONT VIEW"}[self.side]
            cv2.putText(frame, side_label, (FRAME_W - 180, FRAME_H - 14),
                        cv2.FONT_HERSHEY_DUPLEX, 0.48, C_ACCENT, 1, cv2.LINE_AA)

            # ── Info panel ───────────────────────────────────────────────────
            panel_img = self.panel.build(
                self.counter, self.time_left, self.stage,
                self.last_angle, self.body_ok,
                self.exam_active, self.exam_done,
                self.final_status, self._fps
            )

            combined = np.hstack([frame, panel_img])
            cv2.imshow(win, combined)

            # ── Key handling ─────────────────────────────────────────────────
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q'), 27):
                print("[INFO] Quit.")
                break
            elif key == 32:                         # SPACE
                self._start()
            elif key in (ord('r'), ord('R')):
                self._reset()
            elif key in (ord('s'), ord('S')):       # stop current rep session
                self._end("manual stop")

        cap.release()
        cv2.destroyAllWindows()
        self._print_history()

    def _print_history(self):
        rows = self.db.all_results()
        if not rows:
            return
        print("\n" + "═"*62)
        print("  EXAM HISTORY")
        print("═"*62)
        print(f"  {'ID':>3}  {'Date':<12} {'Time':<10} {'Reps':>4}  {'Status':<8} {'Dur':>6}")
        print("─"*62)
        for row in rows:
            rid, cnt, st, d, t, dur = row
            print(f"  {rid:>3}  {d:<12} {t:<10} {cnt:>4}  {st:<8} {dur:>5}s")
        print("═"*62 + "\n")


# ══════════════════════════════════════════════════════════════════════════════
#  TKINTER LAUNCHER
# ══════════════════════════════════════════════════════════════════════════════

class Launcher:
    """Dark-theme menu: choose camera side then launch."""

    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Push-Up Exam System")
        self.root.configure(bg="#12141E")
        self.root.resizable(False, False)
        self.chosen_side = tk.StringVar(value="L")
        self._center(860, 560)
        self._build()

    def _center(self, w, h):
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        self.root.geometry(f"{w}x{h}+{(sw-w)//2}+{(sh-h)//2}")

    def _build(self):
        # ── LEFT panel ────────────────────────────────────────────────────────
        left = tk.Frame(self.root, bg="#12141E")
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=0)
        tk.Frame(left, bg="#00C8FF", width=4).pack(side=tk.LEFT, fill=tk.Y)
        inner = tk.Frame(left, bg="#12141E")
        inner.pack(fill=tk.BOTH, expand=True, padx=28, pady=36)

        tk.Label(inner, text="AI PUSH-UP", font=("Courier",26,"bold"),
                 fg="#00C8FF", bg="#12141E").pack(anchor="w")
        tk.Label(inner, text="EXAM SYSTEM", font=("Courier",26,"bold"),
                 fg="#FFFFFF", bg="#12141E").pack(anchor="w")
        tk.Label(inner, text="YOLOv8 Pose · Elbow-Angle Counting",
                 font=("Courier",9), fg="#5A6090", bg="#12141E").pack(anchor="w", pady=(6,20))

        # metrics
        for lbl, val in [
            ("⏱  Duration",    "2 Minutes"),
            ("🎯  Target",      "20 Push-Ups"),
            ("📐  Count Logic", "Elbow angle + nose/elbow Y"),
            ("💾  Database",    "SQLite auto-save"),
        ]:
            r = tk.Frame(inner, bg="#1A1D2E")
            r.pack(fill=tk.X, pady=3, ipady=7, ipadx=8)
            tk.Label(r, text=lbl, font=("Courier",9), fg="#8090B0",
                     bg="#1A1D2E", width=24, anchor="w").pack(side=tk.LEFT, padx=6)
            tk.Label(r, text=val, font=("Courier",9,"bold"), fg="#00C8FF",
                     bg="#1A1D2E").pack(side=tk.RIGHT, padx=6)

        # side selector
        tk.Label(inner, text="Camera side:", font=("Courier",10),
                 fg="#8090B0", bg="#12141E").pack(anchor="w", pady=(18,4))
        bf = tk.Frame(inner, bg="#12141E")
        bf.pack(anchor="w")
        for txt, val in [("◀  LEFT","L"), ("FRONT  ▶◀","F"), ("▶  RIGHT","R")]:
            tk.Radiobutton(bf, text=txt, variable=self.chosen_side, value=val,
                           font=("Courier",10,"bold"), fg="#00C8FF", bg="#12141E",
                           selectcolor="#1A1D2E", activebackground="#12141E",
                           indicatoron=0, padx=10, pady=6,
                           relief=tk.FLAT, bd=1).pack(side=tk.LEFT, padx=4)

        # launch button
        btn = tk.Button(inner, text="▶  LAUNCH", font=("Courier",13,"bold"),
                        fg="#12141E", bg="#00C8FF", relief=tk.FLAT, cursor="hand2",
                        padx=20, pady=12, command=self._launch)
        btn.pack(pady=22, fill=tk.X)
        btn.bind("<Enter>", lambda e: btn.configure(bg="#00E0FF"))
        btn.bind("<Leave>", lambda e: btn.configure(bg="#00C8FF"))
        tk.Button(inner, text="✕  Quit", font=("Courier",9), fg="#5A6090",
                  bg="#12141E", relief=tk.FLAT, cursor="hand2",
                  command=self.root.destroy).pack()

        # ── RIGHT panel ───────────────────────────────────────────────────────
        right = tk.Frame(self.root, bg="#0E1018")
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        tk.Label(right, text="HOW IT WORKS", font=("Courier",10,"bold"),
                 fg="#00C8FF", bg="#0E1018").pack(pady=(36,10))

        steps = [
            ("1", "Stand sideways (or front) in webcam view."),
            ("2", "Press  [SPACE]  to start the 2-min exam."),
            ("3", "Lower until elbow < 95° + elbow above nose\n"
                  "   → stage = DOWN."),
            ("4", "Extend until elbow > 130° → stage = UP → +1 rep."),
            ("5", "Aligned skeleton shown for body normalisation.\n"
                  "   Push-up bar shows UP/DOWN phase in real time."),
            ("6", "≥ 20 reps = PASS.  Results saved to SQLite."),
        ]
        for n, d in steps:
            f = tk.Frame(right, bg="#0E1018")
            f.pack(fill=tk.X, padx=24, pady=4)
            tk.Label(f, text=n, font=("Courier",14,"bold"),
                     fg="#00C8FF", bg="#0E1018", width=2).pack(side=tk.LEFT)
            tk.Label(f, text=d, font=("Courier",8), fg="#8090B0",
                     bg="#0E1018", justify=tk.LEFT, anchor="w"
                     ).pack(side=tk.LEFT, padx=8)

        tk.Label(right, text="Q = quit   R = reset   S = stop",
                 font=("Courier",8), fg="#FFD060", bg="#0E1018"
                 ).pack(pady=(20,0))

    def _launch(self):
        side = self.chosen_side.get()
        self.root.destroy()
        ExamController(side=side).run()

    def run(self):
        self.root.mainloop()


# ══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    try:
        Launcher().run()
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted.")
    except Exception as e:
        print(f"[FATAL] {e}")
        raise
