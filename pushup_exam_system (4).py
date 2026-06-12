"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          AI PUSH-UP EXAM SYSTEM  —  Production Edition                      ║
║  OpenCV · YOLOv8 Pose · NumPy · SQLite3 · Tkinter                          ║
║                                                                              ║
║  Counting technique (ported from utils.py / main.py):                       ║
║   • align_points_to_fixed_reference_line  – body normalisation              ║
║   • getAngle  – shoulder-elbow-wrist joint angle                            ║
║   • draw_pushup_bar  – vertical UP/DOWN progress bar                        ║
║   • draw_pts / draw_connection  – skeleton rendering                         ║
║   • count_pushup  – elbow-angle + nose/elbow-Y counting logic               ║
║   • UP POINT (green ●) and DOWN POINT (red ●) drawn on the live frame       ║
╚══════════════════════════════════════════════════════════════════════════════╝

Install:
    pip install opencv-python ultralytics numpy

Run:
    python pushup_exam_system.py

Keys (inside the CV window):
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
EXAM_DURATION   = 120       # seconds (2 minutes)
PASS_THRESHOLD  = 20        # reps needed to PASS
CAMERA_INDEX    = r"C:\Users\tanss\Downloads\vid1.mp4"  # 0 for webcam, or path to video file
FRAME_W         = 1280
FRAME_H         = 720
PANEL_W         = 320       # right info-panel width
DB_PATH         = "pushup_exam.db"

# ── YOLOv8 Pose keypoint indices (COCO 17-point) ─────────────────────────────
NOSE        = 0
L_SHOULDER  = 5;  R_SHOULDER = 6
L_ELBOW     = 7;  R_ELBOW    = 8
L_WRIST     = 9;  R_WRIST    = 10
L_HIP       = 11; R_HIP      = 12
L_KNEE      = 13; R_KNEE     = 14
L_ANKLE     = 15; R_ANKLE    = 16

# Full-body skeleton connections (pairs of keypoint indices)
SKELETON = [
    (NOSE, L_SHOULDER), (NOSE, R_SHOULDER),
    (L_SHOULDER, R_SHOULDER),
    (L_SHOULDER, L_ELBOW), (L_ELBOW, L_WRIST),
    (R_SHOULDER, R_ELBOW), (R_ELBOW, R_WRIST),
    (L_SHOULDER, L_HIP),  (R_SHOULDER, R_HIP),
    (L_HIP, R_HIP),
    (L_HIP, L_KNEE),  (L_KNEE, L_ANKLE),
    (R_HIP, R_KNEE),  (R_KNEE, R_ANKLE),
]

# Connections used for the normalised (aligned) mini-skeleton
CONNECTION_BODY     = [(1, 2), (2, 3), (1, 4), (4, 5), (5, 6), (1, 6)]
CONNECTION_RELATIVE = [(2, 3), (3, 4), (4, 5), (2, 5)]

# ── Colors (BGR) ──────────────────────────────────────────────────────────────
C_GREEN   = (0, 230, 80)
C_RED     = (30, 30, 255)
C_YELLOW  = (0, 220, 255)
C_WHITE   = (255, 255, 255)
C_ACCENT  = (0, 200, 255)
C_PANEL   = (22, 26, 38)
C_PINK    = (255, 0, 255)
C_MAGENTA = (255, 0, 255)
C_DARK    = (18, 18, 28)


# ══════════════════════════════════════════════════════════════════════════════
#  GEOMETRY UTILS  (ported 1-to-1 from utils.py)
# ══════════════════════════════════════════════════════════════════════════════

def rotate_point(pt, center, angle_deg):
    """Rotate a 2-D point around `center` by `angle_deg` degrees.
    Accepts (x, y) or (x, y, conf) — only x and y are used."""
    angle_rad = math.radians(angle_deg)
    x,  y  = float(pt[0]),     float(pt[1])
    cx, cy = float(center[0]), float(center[1])
    cos_a, sin_a = math.cos(angle_rad), math.sin(angle_rad)
    xs, ys = x - cx, y - cy
    return (xs * cos_a - ys * sin_a + cx,
            xs * sin_a + ys * cos_a + cy)


def align_points_to_fixed_reference_line(
        points, pt1, pt2, frame,
        fixed_start=(640, 50), fixed_y=50,
        fixed_length=400, padding=15):
    """
    Normalise a list of body keypoints onto a fixed horizontal reference line.

    • pt1, pt2  – the two anchor keypoints that define the body reference
                  (e.g. shoulder-mid → ankle-mid).
    • fixed_start – where the normalised skeleton is placed on screen.
    • fixed_length – standard length the skeleton is scaled to.

    All points can be (x,y) or (x,y,conf); confidence is stripped automatically.

    Ported directly from utils.py → align_points_to_fixed_reference_line.
    """
    h, w = frame.shape[:2]

    # Strip confidence channel (YOLOv8 gives x,y,conf)
    pt1    = (float(pt1[0]), float(pt1[1]))
    pt2    = (float(pt2[0]), float(pt2[1]))
    points = [(float(p[0]), float(p[1])) for p in points]

    # Step 1 – original line vector & centre
    dx, dy   = pt2[0] - pt1[0], pt2[1] - pt1[1]
    orig_len = math.hypot(dx, dy)
    if orig_len < 1e-6:
        return [(padding, padding)] * len(points)   # degenerate guard
    center = ((pt1[0] + pt2[0]) / 2, (pt1[1] + pt2[1]) / 2)

    # Step 2 – rotate so the reference line becomes horizontal
    angle   = -math.degrees(math.atan2(dy, dx))
    rot     = [rotate_point(p, center, angle) for p in points]
    rot_pt1 = rotate_point(pt1, center, angle)
    rot_pt2 = rotate_point(pt2, center, angle)
    rot_ctr = ((rot_pt1[0] + rot_pt2[0]) / 2,
               (rot_pt1[1] + rot_pt2[1]) / 2)

    # Step 3 – scale to fixed_length
    scale  = fixed_length / orig_len
    scaled = [(rot_ctr[0] + (x - rot_ctr[0]) * scale,
               rot_ctr[1] + (y - rot_ctr[1]) * scale) for x, y in rot]

    # Step 4 – shift: align rotated pt1 to fixed_start
    scaled_pt1 = (rot_ctr[0] + (rot_pt1[0] - rot_ctr[0]) * scale,
                  rot_ctr[1] + (rot_pt1[1] - rot_ctr[1]) * scale)
    shift_x = fixed_start[0] - scaled_pt1[0]
    shift_y = fixed_start[1] - scaled_pt1[1]
    shifted = [(x + shift_x, y + shift_y) for x, y in scaled]

    # Step 5 – clamp inside frame
    return [(max(padding, min(w - padding, x)),
             max(padding, min(h - padding, y))) for x, y in shifted]


def get_angle(img, pt1, pt2, pt3, color=(255, 255, 0), thickness=2, font_scale=0.6):
    """
    Compute the joint angle at pt2 (formed by vectors pt2→pt1 and pt2→pt3).
    Draws the angle label next to pt2 on `img`.
    Returns (img, angle_deg).

    Ported from utils.py → getAngle.
    """
    a = np.array([float(pt1[0]), float(pt1[1])])
    b = np.array([float(pt2[0]), float(pt2[1])])
    c = np.array([float(pt3[0]), float(pt3[1])])
    v1, v2 = a - b, c - b
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return img, 0
    dot   = np.clip(np.dot(v1 / n1, v2 / n2), -1.0, 1.0)
    angle = int(round(np.degrees(np.arccos(dot))))
    cv2.putText(img, f'{angle}deg',
                (int(pt2[0]) + 12, int(pt2[1])),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness, cv2.LINE_AA)
    return img, angle


# ══════════════════════════════════════════════════════════════════════════════
#  DRAWING UTILS  (ported from utils.py)
# ══════════════════════════════════════════════════════════════════════════════

def draw_line(img, pt1, pt2, color=(255, 255, 255), thickness=3):
    cv2.line(img,
             (int(pt1[0]), int(pt1[1])),
             (int(pt2[0]), int(pt2[1])),
             color, thickness, cv2.LINE_AA)
    return img


def draw_pts(img, points):
    """Green-filled + magenta-border keypoint circles. (utils.py → draw_pts)"""
    for pt in points:
        x, y = int(pt[0]), int(pt[1])
        cv2.circle(img, (x, y), 7,  (0, 255, 0), -1)
        cv2.circle(img, (x, y), 10, C_MAGENTA,    2)
    return img


def draw_connection(img, points, connection):
    """
    Draw skeleton lines between indexed pairs.
    Last pair is drawn red; all others white. (utils.py → draw_connection)
    """
    for k, (i, j) in enumerate(connection):
        if i < len(points) and j < len(points):
            color = (0, 0, 255) if k == len(connection) - 1 else (255, 255, 255)
            img = draw_line(img, points[i], points[j], color)
    return img


def draw_full_skeleton(img, p, conf_thr=0.3):
    """Draw the full 17-point skeleton on the live frame."""
    for (i, j) in SKELETON:
        if i < len(p) and j < len(p):
            if p[i][2] >= conf_thr and p[j][2] >= conf_thr:
                img = draw_line(img, p[i], p[j], (200, 200, 200), 2)
    for idx, kp in enumerate(p):
        if kp[2] >= conf_thr:
            x, y = int(kp[0]), int(kp[1])
            cv2.circle(img, (x, y), 5,  (0, 255, 0), -1)
            cv2.circle(img, (x, y), 8,  C_MAGENTA,    1)
    return img


def draw_pushup_bar(frame, angle, min_angle=70, max_angle=180):
    """
    Vertical progress bar on the LEFT edge of the camera frame.
      Red   upper half → UP   phase (arm extended).
      Green lower half → DOWN phase (arm bent).

    Ported from utils.py → draw_pushup_bar.
    """
    angle     = max(min(angle, max_angle), min_angle)
    bar_x     = 30
    bar_w     = 28
    bar_h     = 200
    bar_y     = (frame.shape[0] - bar_h) // 2
    mid_angle = (min_angle + max_angle) // 2
    half_h    = bar_h // 2

    cv2.rectangle(frame, (bar_x, bar_y),
                  (bar_x + bar_w, bar_y + bar_h), (230, 230, 230), -1)

    if angle < mid_angle:           # DOWN phase — green
        ratio = (mid_angle - angle) / (mid_angle - min_angle)
        fill  = int(half_h * ratio)
        cv2.rectangle(frame,
                      (bar_x, bar_y + half_h),
                      (bar_x + bar_w, bar_y + half_h + fill),
                      (0, 255, 0), -1)
    else:                           # UP phase — red
        ratio = (angle - mid_angle) / (max_angle - mid_angle)
        fill  = int(half_h * ratio)
        cv2.rectangle(frame,
                      (bar_x, bar_y + half_h - fill),
                      (bar_x + bar_w, bar_y + half_h),
                      (0, 0, 255), -1)

    cv2.rectangle(frame, (bar_x, bar_y),
                  (bar_x + bar_w, bar_y + bar_h), (50, 50, 50), 2)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, "UP",   (bar_x - 2, bar_y - 10),
                font, 0.5, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, "DOWN", (bar_x - 10, bar_y + bar_h + 22),
                font, 0.5, (0, 255, 0), 2, cv2.LINE_AA)
    return frame


def draw_counter_badge(img, counter):
    """
    Pink quarter-circle badge in the top-left corner with the rep count.
    Ported from utils.py → draw_counter (badge section).
    """
    cv2.ellipse(img, (0, 0), (120, 120), 0, 0, 90, C_PINK, -1)
    if counter < 10:
        scale, thick, pos = 2.2, 4, (20, 76)
    elif counter < 100:
        scale, thick, pos = 2.0, 4, (4,  72)
    else:
        scale, thick, pos = 1.3, 3, (4,  66)
    cv2.putText(img, str(counter), pos,
                cv2.FONT_HERSHEY_COMPLEX, scale, C_WHITE, thick, cv2.LINE_AA)
    return img


# ══════════════════════════════════════════════════════════════════════════════
#  UP-POINT & DOWN-POINT  (drawn on the live frame)
# ══════════════════════════════════════════════════════════════════════════════

def draw_up_down_points(frame, p, conf_thr=0.3):
    """
    Draw two landmark dots on the live camera frame:

      ● UP-POINT   (green)  — mid-shoulder position = where the body should be
                              when arms are fully extended (top of push-up).
      ● DOWN-POINT (red)    — mid-elbow position = where the body dips to
                              when arms are fully bent (bottom of push-up).

    These give the person an instant visual target to aim for.
    Returns (frame, up_pt, down_pt) where each is (x, y) or None.
    """
    up_pt   = None
    down_pt = None

    # ── UP POINT: midpoint between the two shoulders ──────────────────────────
    ls, rs = p[L_SHOULDER], p[R_SHOULDER]
    if ls[2] >= conf_thr and rs[2] >= conf_thr:
        ux = int((ls[0] + rs[0]) / 2)
        uy = int((ls[1] + rs[1]) / 2)
        up_pt = (ux, uy)

        # Large green circle with label
        cv2.circle(frame, up_pt, 16, C_GREEN, -1, cv2.LINE_AA)
        cv2.circle(frame, up_pt, 20, C_WHITE,  2, cv2.LINE_AA)
        cv2.putText(frame, "UP", (ux + 24, uy + 6),
                    cv2.FONT_HERSHEY_DUPLEX, 0.65, C_GREEN, 2, cv2.LINE_AA)

    # ── DOWN POINT: midpoint between the two elbows ───────────────────────────
    le, re = p[L_ELBOW], p[R_ELBOW]
    if le[2] >= conf_thr and re[2] >= conf_thr:
        dx = int((le[0] + re[0]) / 2)
        dy = int((le[1] + re[1]) / 2)
        down_pt = (dx, dy)

        # Large red circle with label
        cv2.circle(frame, down_pt, 16, C_RED,   -1, cv2.LINE_AA)
        cv2.circle(frame, down_pt, 20, C_WHITE,   2, cv2.LINE_AA)
        cv2.putText(frame, "DOWN", (dx + 24, dy + 6),
                    cv2.FONT_HERSHEY_DUPLEX, 0.65, C_RED, 2, cv2.LINE_AA)

    # ── Dashed vertical guide line between UP and DOWN ────────────────────────
    if up_pt and down_pt:
        _dashed_line(frame, up_pt, down_pt, (160, 160, 160))

    return frame, up_pt, down_pt


def _dashed_line(img, pt1, pt2, color, gap=12, dash=8, thickness=1):
    """Draw a dashed line between pt1 and pt2."""
    x1, y1 = pt1
    x2, y2 = pt2
    length  = math.hypot(x2 - x1, y2 - y1)
    if length < 1:
        return
    dx, dy  = (x2 - x1) / length, (y2 - y1) / length
    t = 0
    draw = True
    while t < length:
        if draw:
            ex = int(x1 + dx * min(t + dash, length))
            ey = int(y1 + dy * min(t + dash, length))
            cv2.line(img, (int(x1 + dx * t), int(y1 + dy * t)),
                     (ex, ey), color, thickness, cv2.LINE_AA)
        t += dash if draw else gap
        draw = not draw


# ══════════════════════════════════════════════════════════════════════════════
#  COUNTING LOGIC  (ported from utils.py → draw_counter)
# ══════════════════════════════════════════════════════════════════════════════

def count_pushup(angle, nose_y, elbow_y, counter, stage):
    """
    Push-up state machine using:
      • Shoulder-elbow-wrist angle  for phase detection.
      • Relative nose / elbow Y     for DOWN confirmation.

    DOWN transition: elbow bends (< 95°) AND elbow is above nose in frame.
    UP   transition: elbow extends (> 130°) → count the rep.

    Ported from utils.py → draw_counter (logic section).
    Returns (counter, stage).
    """
    if angle < 95 and elbow_y < nose_y and stage == 'up':
        stage = 'down'
    elif angle > 130 and stage == 'down':
        counter += 1
        stage = 'up'
    return counter, stage


# ══════════════════════════════════════════════════════════════════════════════
#  PROCESS FRAME  (unified — no L/R/F selection; works from any camera angle)
# ══════════════════════════════════════════════════════════════════════════════

def process_frame(frame, p, counter, stage):
    """
    Unified single-pass pipeline — detects from both sides simultaneously:

    1.  Draw full skeleton on live frame.
    2.  Draw UP-POINT (green ●) and DOWN-POINT (red ●) on live frame.
    3.  Compute shoulder–elbow–wrist angle for the more-confident side.
    4.  Align keypoints to a fixed reference using shoulder→ankle anchor.
    5.  Draw normalised (aligned) skeleton as a reference silhouette.
    6.  Draw the push-up progress bar.
    7.  Count reps using elbow angle + nose/elbow-Y logic.

    Returns (frame, counter, stage, angle_deg).
    """
    if p is None or len(p) < 17:
        return frame, counter, stage, 0

    conf = lambda i: float(p[i][2]) if len(p[i]) > 2 else 1.0

    # ── 1. Full skeleton ──────────────────────────────────────────────────────
    frame = draw_full_skeleton(frame, p)

    # ── 2. UP / DOWN landmark dots ────────────────────────────────────────────
    frame, up_pt, down_pt = draw_up_down_points(frame, p)

    # ── 3. Choose the more visible side for angle computation ─────────────────
    left_conf  = conf(L_SHOULDER) + conf(L_ELBOW) + conf(L_WRIST)
    right_conf = conf(R_SHOULDER) + conf(R_ELBOW) + conf(R_WRIST)

    if left_conf >= right_conf and conf(L_SHOULDER) > 0.3:
        sh, el, wr = p[L_SHOULDER], p[L_ELBOW], p[L_WRIST]
        pt1_anchor = p[L_SHOULDER]
        pt2_anchor = p[L_ANKLE]
        rel_indices = [NOSE, L_ELBOW, L_SHOULDER, L_HIP, L_KNEE, L_ANKLE]
    else:
        sh, el, wr = p[R_SHOULDER], p[R_ELBOW], p[R_WRIST]
        pt1_anchor = p[R_ANKLE]
        pt2_anchor = p[R_SHOULDER]
        rel_indices = [NOSE, R_ELBOW, R_SHOULDER, R_HIP, R_KNEE, R_ANKLE]

    # ── 3. Joint angle (shoulder → elbow → wrist) ─────────────────────────────
    angle_deg = 0
    if conf(L_SHOULDER if left_conf >= right_conf else R_SHOULDER) > 0.3:
        frame, angle_deg = get_angle(frame, sh, el, wr)

    # ── 4. Align keypoints to fixed reference line ────────────────────────────
    rel_pts  = [p[i] for i in rel_indices]
    fixed_x  = FRAME_W - 420   # place normalised skeleton on right side of camera
    aligned  = align_points_to_fixed_reference_line(
        rel_pts, pt1_anchor, pt2_anchor, frame,
        fixed_start=(fixed_x, 60), fixed_length=380
    )

    # ── 5. Draw normalised skeleton ───────────────────────────────────────────
    frame = draw_pts(frame, aligned[2:])
    frame = draw_connection(frame, aligned, CONNECTION_RELATIVE)

    # ── 6. Push-up progress bar ───────────────────────────────────────────────
    frame = draw_pushup_bar(frame, angle_deg)

    # ── 7. Count  (aligned[0]=nose, aligned[1]=elbow) ─────────────────────────
    nose_y  = aligned[0][1]
    elbow_y = aligned[1][1]
    counter, stage = count_pushup(angle_deg, nose_y, elbow_y, counter, stage)

    return frame, counter, stage, angle_deg


# ══════════════════════════════════════════════════════════════════════════════
#  DATABASE MANAGER
# ══════════════════════════════════════════════════════════════════════════════

class DatabaseManager:
    """SQLite persistence — auto-creates DB and table on first run."""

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
#  INFO PANEL RENDERER  (right side of the window)
# ══════════════════════════════════════════════════════════════════════════════

class PanelRenderer:
    """Builds the dark right-side info panel as a numpy image."""

    def __init__(self, w=PANEL_W, h=FRAME_H):
        self.w, self.h = w, h

    def build(self, counter, time_left, stage, angle,
              exam_active, exam_done, final_status, fps) -> np.ndarray:

        p = np.full((self.h, self.w, 3), C_PANEL, dtype=np.uint8)

        # Subtle grid lines
        for y in range(0, self.h, 40):
            cv2.line(p, (0, y), (self.w, y), (30, 34, 50), 1)
        for x in range(0, self.w, 40):
            cv2.line(p, (x, 0), (x, self.h), (30, 34, 50), 1)

        # Top accent stripe
        cv2.rectangle(p, (0, 0), (self.w, 5), C_ACCENT, -1)

        y = 32
        self._ct(p, "PUSH-UP EXAM",        y, C_WHITE,  0.72, 2); y += 24
        self._ct(p, "AI ASSESSMENT SYSTEM", y, C_ACCENT, 0.40);   y += 30
        cv2.line(p, (14, y), (self.w-14, y), (60, 65, 90), 1);    y += 18

        # ── Metric cards ─────────────────────────────────────────────────────
        self._card(p, "PUSH-UPS", str(counter), y,
                   C_GREEN if counter >= PASS_THRESHOLD else C_ACCENT); y += 74

        mins, secs = int(time_left) // 60, int(time_left) % 60
        t_col = (C_GREEN if time_left > 30 else
                 C_YELLOW if time_left > 10 else C_RED)
        self._card(p, "TIME LEFT", f"{mins}:{secs:02d}", y, t_col);  y += 74

        s_col = C_GREEN if stage == 'up' else C_RED
        self._card(p, "STAGE", stage.upper(), y, s_col);             y += 74

        cv2.line(p, (14, y), (self.w-14, y), (60, 65, 90), 1);      y += 16

        # ── UP / DOWN point legend ────────────────────────────────────────────
        self._legend_row(p, y); y += 50

        # ── Elbow angle bar ───────────────────────────────────────────────────
        self._angle_bar(p, angle, y); y += 52

        # ── Progress bar / Result ─────────────────────────────────────────────
        if exam_done and final_status:
            passed = final_status == "PASSED"
            rc = C_GREEN if passed else C_RED
            cv2.rectangle(p, (10, y), (self.w-10, y+66), rc, -1)
            cv2.rectangle(p, (10, y), (self.w-10, y+66), C_WHITE, 1)
            self._ct(p, "RESULT",      y+20, C_WHITE, 0.46)
            self._ct(p, final_status,  y+52, C_WHITE, 1.0, 2)
            y += 74
            if not passed:
                need = PASS_THRESHOLD - counter
                self._ct(p, f"needed {need} more", y, (160,160,160), 0.40)
        elif not exam_active and not exam_done:
            self._ct(p, "SPACE = start exam", y+16, C_YELLOW, 0.48)
        else:
            self._progress(p, min(counter / PASS_THRESHOLD, 1.0), y+8)

        # ── FPS + keyboard hint ───────────────────────────────────────────────
        cv2.putText(p, f"FPS {fps:.0f}", (10, self.h - 22),
                    cv2.FONT_HERSHEY_DUPLEX, 0.38, (90, 90, 110), 1, cv2.LINE_AA)
        self._ct(p, "[Q] Quit   [R] Reset", self.h - 8, (80, 80, 100), 0.36)
        return p

    # ── drawing helpers ───────────────────────────────────────────────────────

    def _ct(self, img, text, y, color, scale=0.55, thick=1):
        """Centred text with dark drop-shadow."""
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, thick)
        x = (self.w - tw) // 2
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_DUPLEX,
                    scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_DUPLEX,
                    scale, color, thick, cv2.LINE_AA)

    def _card(self, img, label, value, y, color):
        m, h = 12, 66
        cv2.rectangle(img, (m, y), (self.w-m, y+h), (32, 36, 52), -1)
        cv2.rectangle(img, (m, y), (self.w-m, y+h), color, 1)
        cv2.rectangle(img, (m, y), (m+4,       y+h), color, -1)
        cv2.putText(img, label, (m+10, y+20),
                    cv2.FONT_HERSHEY_DUPLEX, 0.36, (140, 145, 175), 1, cv2.LINE_AA)
        vs = 0.90 if len(value) <= 5 else 0.65
        cv2.putText(img, value, (m+10, y+54),
                    cv2.FONT_HERSHEY_DUPLEX, vs, color, 2, cv2.LINE_AA)

    def _legend_row(self, img, y):
        """Small legend explaining the UP/DOWN coloured dots."""
        m = 16
        # Green dot = UP
        cv2.circle(img, (m + 10, y + 14), 9, C_GREEN, -1, cv2.LINE_AA)
        cv2.circle(img, (m + 10, y + 14), 11, C_WHITE, 1,  cv2.LINE_AA)
        cv2.putText(img, "UP POINT  — arms extended",
                    (m + 26, y + 20), cv2.FONT_HERSHEY_DUPLEX,
                    0.34, (200, 200, 200), 1, cv2.LINE_AA)
        # Red dot = DOWN
        cv2.circle(img, (m + 10, y + 36), 9, C_RED,   -1, cv2.LINE_AA)
        cv2.circle(img, (m + 10, y + 36), 11, C_WHITE, 1,  cv2.LINE_AA)
        cv2.putText(img, "DOWN POINT — arms bent",
                    (m + 26, y + 42), cv2.FONT_HERSHEY_DUPLEX,
                    0.34, (200, 200, 200), 1, cv2.LINE_AA)

    def _angle_bar(self, img, angle, y):
        m  = 14
        bw = self.w - m * 2
        bh = 14
        filled = int(bw * min(angle / 180.0, 1.0))
        col = C_GREEN if angle >= 130 else C_RED
        cv2.putText(img, f"ELBOW ANGLE  {angle:.0f}deg",
                    (m, y + 10), cv2.FONT_HERSHEY_DUPLEX,
                    0.36, (140, 145, 175), 1, cv2.LINE_AA)
        cv2.rectangle(img, (m, y+14), (m+bw, y+14+bh), (45, 48, 65), -1)
        if filled > 0:
            cv2.rectangle(img, (m, y+14), (m+filled, y+14+bh), col, -1)
        # Threshold marker at 130° (UP) and 95° (DOWN)
        for thresh, tc in [(130, C_GREEN), (95, C_RED)]:
            tx = m + int(bw * thresh / 180)
            cv2.line(img, (tx, y+12), (tx, y+30), tc, 1)

    def _progress(self, img, prog, y):
        m  = 14
        bw = self.w - m * 2
        bh = 16
        filled = int(bw * prog)
        col = C_GREEN if prog >= 1.0 else C_ACCENT
        cv2.putText(img, f"PROGRESS  {int(prog * 100)}%",
                    (m, y - 4), cv2.FONT_HERSHEY_DUPLEX,
                    0.36, (140, 145, 175), 1, cv2.LINE_AA)
        cv2.rectangle(img, (m, y+4), (m+bw, y+4+bh), (45, 48, 65), -1)
        if filled > 0:
            cv2.rectangle(img, (m, y+4), (m+filled, y+4+bh), col, -1)


# ══════════════════════════════════════════════════════════════════════════════
#  EXAM CONTROLLER  — orchestrates camera, inference, exam lifecycle
# ══════════════════════════════════════════════════════════════════════════════

class ExamController:

    def __init__(self):
        self.db    = DatabaseManager()
        self.panel = PanelRenderer()
        self.model = None

        # Exam state
        self.counter      = 0
        self.stage        = 'up'
        self.exam_active  = False
        self.exam_done    = False
        self.start_time   = 0.0
        self.time_left    = float(EXAM_DURATION)
        self.final_status = ""
        self.last_angle   = 0.0

        # FPS
        self._fps_buf = deque(maxlen=30)
        self._fps     = 0.0

    # ── Model ─────────────────────────────────────────────────────────────────
    def load_model(self):
        if not YOLO_AVAILABLE:
            print("[MODEL] ultralytics unavailable — install it first.")
            return False
        try:
            print("[MODEL] Loading yolov8n-pose.pt …")
            self.model = YOLO("yolov8n-pose.pt")
            print("[MODEL] OK")
            return True
        except Exception as e:
            print(f"[MODEL] {e}")
            return False

    # ── Exam lifecycle ────────────────────────────────────────────────────────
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
        self.last_angle   = 0.0
        print("[EXAM] Reset")

    # ── Inference ─────────────────────────────────────────────────────────────
    def _infer(self, frame):
        """Return list of (17, 3) numpy arrays — one per detected person."""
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

    # ── FPS ───────────────────────────────────────────────────────────────────
    def _tick_fps(self):
        now = time.time()
        self._fps_buf.append(now)
        if len(self._fps_buf) >= 2:
            self._fps = (len(self._fps_buf) - 1) / max(
                self._fps_buf[-1] - self._fps_buf[0], 1e-9)

    # ── Main loop ─────────────────────────────────────────────────────────────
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
        print("[INFO] SPACE=start  Q=quit  R=reset")

        while True:
            ret, frame = cap.read()
            if not ret:
                print("[CAM] Frame error.")
                break

            frame = cv2.flip(frame, 1)
            frame = cv2.resize(frame, (FRAME_W, FRAME_H))
            self._tick_fps()

            # ── Timer ─────────────────────────────────────────────────────────
            if self.exam_active:
                elapsed = time.time() - self.start_time
                self.time_left = max(0.0, EXAM_DURATION - elapsed)
                if self.time_left <= 0:
                    self._end("timer")

            # ── YOLO inference ────────────────────────────────────────────────
            persons = self._infer(frame) if (self.exam_active or not self.exam_done) else []

            if persons:
                p = persons[0]      # use first detected person

                # ── Unified frame processing (no L/R/F selection) ─────────────
                frame, self.counter, self.stage, self.last_angle = process_frame(
                    frame, p, self.counter, self.stage
                )

            # ── Counter badge (pink quarter circle) ───────────────────────────
            if self.exam_active or self.exam_done:
                frame = draw_counter_badge(frame, self.counter)

            # ── Idle overlay ──────────────────────────────────────────────────
            if not self.exam_active and not self.exam_done:
                ov = frame.copy()
                cv2.rectangle(ov, (0, 0), (FRAME_W, FRAME_H), (0, 0, 0), -1)
                cv2.addWeighted(ov, 0.45, frame, 0.55, 0, frame)
                cv2.putText(frame, "READY",
                            (FRAME_W // 2 - 90, FRAME_H // 2 - 16),
                            cv2.FONT_HERSHEY_DUPLEX, 1.8, C_ACCENT, 3, cv2.LINE_AA)
                cv2.putText(frame, "Press SPACE to begin the exam",
                            (FRAME_W // 2 - 200, FRAME_H // 2 + 40),
                            cv2.FONT_HERSHEY_DUPLEX, 0.6, C_WHITE, 1, cv2.LINE_AA)
                cv2.putText(frame, "● = UP POINT (green)   ● = DOWN POINT (red)",
                            (FRAME_W // 2 - 220, FRAME_H // 2 + 76),
                            cv2.FONT_HERSHEY_DUPLEX, 0.46, (180, 180, 180), 1, cv2.LINE_AA)

            # ── Info panel ────────────────────────────────────────────────────
            panel_img = self.panel.build(
                self.counter, self.time_left, self.stage,
                self.last_angle,
                self.exam_active, self.exam_done,
                self.final_status, self._fps
            )

            combined = np.hstack([frame, panel_img])
            cv2.imshow(win, combined)

            # ── Key handling ──────────────────────────────────────────────────
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q'), 27):
                print("[INFO] Quit.")
                break
            elif key == 32:                         # SPACE → start
                self._start()
            elif key in (ord('r'), ord('R')):       # R → reset
                self._reset()

        cap.release()
        cv2.destroyAllWindows()
        self._print_history()

    # ── Console history ───────────────────────────────────────────────────────
    def _print_history(self):
        rows = self.db.all_results()
        if not rows:
            return
        print("\n" + "═" * 62)
        print("  EXAM HISTORY")
        print("═" * 62)
        print(f"  {'ID':>3}  {'Date':<12} {'Time':<10} {'Reps':>4}  {'Status':<8} {'Dur':>6}")
        print("─" * 62)
        for row in rows:
            rid, cnt, st, d, t, dur = row
            print(f"  {rid:>3}  {d:<12} {t:<10} {cnt:>4}  {st:<8} {dur:>5}s")
        print("═" * 62 + "\n")


# ══════════════════════════════════════════════════════════════════════════════
#  TKINTER LAUNCHER
# ══════════════════════════════════════════════════════════════════════════════

class Launcher:
    """Dark-theme welcome screen — no side selector needed any more."""

    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Push-Up Exam System")
        self.root.configure(bg="#12141E")
        self.root.resizable(False, False)
        self._center(820, 520)
        self._build()

    def _center(self, w, h):
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        self.root.geometry(f"{w}x{h}+{(sw-w)//2}+{(sh-h)//2}")

    def _build(self):
        # ── LEFT info panel ───────────────────────────────────────────────────
        left = tk.Frame(self.root, bg="#12141E")
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        tk.Frame(left, bg="#00C8FF", width=4).pack(side=tk.LEFT, fill=tk.Y)
        inner = tk.Frame(left, bg="#12141E")
        inner.pack(fill=tk.BOTH, expand=True, padx=28, pady=36)

        tk.Label(inner, text="AI PUSH-UP",   font=("Courier", 26, "bold"),
                 fg="#00C8FF", bg="#12141E").pack(anchor="w")
        tk.Label(inner, text="EXAM SYSTEM",  font=("Courier", 26, "bold"),
                 fg="#FFFFFF", bg="#12141E").pack(anchor="w")
        tk.Label(inner, text="YOLOv8 Pose  ·  Elbow-Angle Counting",
                 font=("Courier", 9), fg="#5A6090", bg="#12141E"
                 ).pack(anchor="w", pady=(6, 20))

        for lbl, val in [
            ("⏱  Duration",     "2 Minutes"),
            ("🎯  Target",       "20 Push-Ups"),
            ("📐  Count Logic",  "Elbow angle + nose/elbow Y"),
            ("🟢  UP POINT",     "mid-shoulder  (arms straight)"),
            ("🔴  DOWN POINT",   "mid-elbow     (arms bent)"),
            ("💾  Database",     "SQLite auto-save"),
        ]:
            r = tk.Frame(inner, bg="#1A1D2E")
            r.pack(fill=tk.X, pady=2, ipady=6, ipadx=8)
            tk.Label(r, text=lbl, font=("Courier", 9), fg="#8090B0",
                     bg="#1A1D2E", width=22, anchor="w").pack(side=tk.LEFT, padx=6)
            tk.Label(r, text=val, font=("Courier", 9, "bold"),
                     fg="#00C8FF", bg="#1A1D2E").pack(side=tk.RIGHT, padx=6)

        # Launch button
        btn = tk.Button(inner, text="▶  LAUNCH EXAM",
                        font=("Courier", 13, "bold"),
                        fg="#12141E", bg="#00C8FF", relief=tk.FLAT,
                        cursor="hand2", padx=20, pady=12,
                        command=self._launch)
        btn.pack(pady=22, fill=tk.X)
        btn.bind("<Enter>", lambda e: btn.configure(bg="#00E0FF"))
        btn.bind("<Leave>", lambda e: btn.configure(bg="#00C8FF"))
        tk.Button(inner, text="✕  Quit", font=("Courier", 9),
                  fg="#5A6090", bg="#12141E", relief=tk.FLAT,
                  cursor="hand2", command=self.root.destroy).pack()

        # ── RIGHT instructions panel ──────────────────────────────────────────
        right = tk.Frame(self.root, bg="#0E1018")
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        tk.Label(right, text="HOW IT WORKS",
                 font=("Courier", 10, "bold"), fg="#00C8FF", bg="#0E1018"
                 ).pack(pady=(32, 10))

        steps = [
            ("1", "Face the webcam from any angle (front or side)."),
            ("2", "The system shows  ● UP POINT  (green) at your\n"
                  "   shoulder centre and  ● DOWN POINT  (red) at\n"
                  "   your elbow centre."),
            ("3", "Press  [SPACE]  to start the 2-minute exam."),
            ("4", "Perform push-ups:\n"
                  "   Elbow < 95° + elbow above nose → DOWN stage.\n"
                  "   Elbow > 130°                   → UP stage + +1 rep."),
            ("5", "The aligned skeleton normalises your body to a fixed\n"
                  "   size so the angle logic is distance-independent."),
            ("6", "≥ 20 reps = PASS.  Result saved to SQLite."),
        ]
        for n, d in steps:
            f = tk.Frame(right, bg="#0E1018")
            f.pack(fill=tk.X, padx=20, pady=4)
            tk.Label(f, text=n, font=("Courier", 14, "bold"),
                     fg="#00C8FF", bg="#0E1018", width=2).pack(side=tk.LEFT)
            tk.Label(f, text=d, font=("Courier", 8), fg="#8090B0",
                     bg="#0E1018", justify=tk.LEFT, anchor="w"
                     ).pack(side=tk.LEFT, padx=8)

        tk.Label(right, text="[Q] Quit   [R] Reset   [SPACE] Start",
                 font=("Courier", 8), fg="#FFD060", bg="#0E1018"
                 ).pack(pady=(18, 0))

    def _launch(self):
        self.root.destroy()
        ExamController().run()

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
