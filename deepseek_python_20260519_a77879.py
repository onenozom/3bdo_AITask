"""
=============================================================
  AI-Based Push-Up Exam System  –  v3.0  (HYBRID)
  Built with: OpenCV · MediaPipe/YOLO Pose · NumPy · SQLite3
=============================================================
  Features:
    1. Dual pose detection: MediaPipe (live) + YOLO (videos)
    2. Calibration system with angle-based counting
    3. Body alignment visualization with progress bar
    4. Comprehensive form checking and termination logic
    5. Video processing mode with side selection (L/R/F)
    6. Real-time performance metrics and database logging
=============================================================
"""

import cv2
import mediapipe as mp
import numpy as np
import sqlite3
import time
import datetime
import sys
import os
import math
import random
from collections import deque
from ultralytics import YOLO

# ──────────────────────────────────────────────────────────
#  CONFIGURATION
# ──────────────────────────────────────────────────────────
EXAM_DURATION       = 120      # seconds
PASS_THRESHOLD      = 20       # push-ups to pass
BODY_STRAIGHT_DEG   = 150      # body angle for form check
DIST_UP_RATIO       = 0.18     # shoulder-wrist ratio for UP
DIST_DOWN_RATIO     = 0.07     # shoulder-wrist ratio for DOWN
KNEE_FLOOR_RATIO    = 0.06     # knee on floor detection
PLANK_BREAK_ANGLE   = 125      # plank position break threshold
INVALID_FRAME_LIMIT = 20       # consecutive invalid frames to terminate
CALIB_SECONDS       = 3        # calibration duration
SMOOTH_WINDOW       = 6        # smoothing buffer size

# Mode selection
USE_MEDIAPIPE = True  # Set False to use YOLO for live detection
USE_YOLO = True       # Enable YOLO support

DB_PATH             = "pushup_exam_v3.db"
CAMERA_INDEX        = 0
CAM_WIDTH           = 1280
CAM_HEIGHT          = 720
PANEL_WIDTH         = 360

# MediaPipe indices
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW,    R_ELBOW    = 13, 14
L_WRIST,    R_WRIST    = 15, 16
L_HIP,      R_HIP      = 23, 24
L_KNEE,     R_KNEE     = 25, 26
L_ANKLE,    R_ANKLE    = 27, 28

# YOLO keypoint indices
YOLO_NOSE = 0
YOLO_L_SHOULDER, YOLO_R_SHOULDER = 5, 6
YOLO_L_ELBOW, YOLO_R_ELBOW = 7, 8
YOLO_L_WRIST, YOLO_R_WRIST = 9, 10
YOLO_L_HIP, YOLO_R_HIP = 11, 12
YOLO_L_KNEE, YOLO_R_KNEE = 13, 14
YOLO_L_ANKLE, YOLO_R_ANKLE = 15, 16

# Colors BGR
C_BG      = (18,  18,  28)
C_PANEL   = (22,  22,  35)
C_CARD    = (32,  32,  50)
C_ACCENT  = (0,  200, 255)
C_GREEN   = (0,  220,  90)
C_RED     = (30,  60, 220)
C_YELLOW  = (0,  220, 220)
C_WHITE   = (240, 240, 240)
C_GREY    = (110, 110, 120)
C_TOP     = (50, 210, 255)
C_BOTTOM  = (50, 110, 255)

# ──────────────────────────────────────────────────────────
#  MATH HELPERS
# ──────────────────────────────────────────────────────────
def angle3(a, b, c) -> float:
    """Calculate angle at point b between vectors b→a and b→c"""
    a, b, c = np.array(a, float), np.array(b, float), np.array(c, float)
    ba, bc = a - b, c - b
    denom = np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9
    return float(np.degrees(np.arccos(np.clip(np.dot(ba, bc) / denom, -1, 1))))

def mid(p1, p2):
    """Calculate midpoint between two points"""
    return ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)

def rotate_point(pt, center, angle_deg):
    """Rotate a point around a center by given angle"""
    angle_rad = math.radians(angle_deg)
    x, y = pt
    cx, cy = center
    cos_a, sin_a = math.cos(angle_rad), math.sin(angle_rad)
    x_shifted, y_shifted = x - cx, y - cy
    x_rot = x_shifted * cos_a - y_shifted * sin_a
    y_rot = x_shifted * sin_a + y_shifted * cos_a
    return (x_rot + cx, y_rot + cy)

class Smoother:
    """Simple moving average filter"""
    def __init__(self, n=SMOOTH_WINDOW):
        self.buf = deque(maxlen=n)
    
    def update(self, v) -> float:
        self.buf.append(v)
        return float(np.mean(self.buf))
    
    def clear(self):
        self.buf.clear()

# ──────────────────────────────────────────────────────────
#  DATABASE
# ──────────────────────────────────────────────────────────
class DB:
    def __init__(self, path=DB_PATH):
        self.path = path
        with sqlite3.connect(path) as c:
            c.execute("""CREATE TABLE IF NOT EXISTS results(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                pushups INTEGER, status TEXT, 
                duration REAL, mode TEXT,
                ts TEXT)""")
            c.commit()
    
    def save(self, count: int, passed: bool, duration: float, mode: str = "live"):
        st = "PASSED" if passed else "FAILED"
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        try:
            with sqlite3.connect(self.path) as c:
                c.execute("""INSERT INTO results(pushups, status, duration, mode, ts) 
                           VALUES(?,?,?,?,?)""",
                         (count, st, duration, mode, ts))
                c.commit()
            print(f"[DB] Saved → {count} | {st} | {ts}")
        except sqlite3.Error as e:
            print(f"[DB] Error: {e}")
    
    def history(self, n=5):
        with sqlite3.connect(self.path) as c:
            return c.execute(
                "SELECT * FROM results ORDER BY id DESC LIMIT ?", (n,)
            ).fetchall()

# ──────────────────────────────────────────────────────────
#  PUSH-UP ANALYSER
# ──────────────────────────────────────────────────────────
class PushUpAnalyser:
    """Core push-up detection logic with calibration"""
    
    class Phase:
        IDLE = "IDLE"
        CALIB = "CALIBRATING"
        RUNNING = "RUNNING"
    
    def __init__(self, h, w):
        self.h, self.w = h, w
        self.top_y = int(h * 0.30)
        self.bot_y = int(h * 0.75)
        self.count = 0
        self.stage = "–"
        self.good_form = True
        self.phase = self.Phase.IDLE
        
        # Smoothers
        self.sm_dist = Smoother()
        self.sm_body = Smoother()
        self.sm_sh_y = Smoother()
        
        # Calibration state
        self._calib_start = 0.0
        self._calib_sh_ys = []
        self.calib_left = 0.0
        
        # Rep state
        self._rep_reached_down = False
        self._rep_valid = True
        
        # Termination indicators
        self._invalid_frames = 0
        self.term_reason = None
        
        # Current metrics
        self.dist_ratio = 0.0
        self.body_angle = 180.0
        self.sh_y = int(h * 0.40)
        
        # YOLO-specific: elbow angle for alternative counting
        self.elbow_angle = 180.0
    
    def update_mediapipe(self, lm, exam_active: bool):
        """Update using MediaPipe landmarks"""
        # Extract keypoints (same as v2.0)
        sh_l = self._px_mp(lm, L_SHOULDER)
        sh_r = self._px_mp(lm, R_SHOULDER)
        el_l = self._px_mp(lm, L_ELBOW)
        el_r = self._px_mp(lm, R_ELBOW)
        wr_l = self._px_mp(lm, L_WRIST)
        wr_r = self._px_mp(lm, R_WRIST)
        hi_l = self._px_mp(lm, L_HIP)
        hi_r = self._px_mp(lm, R_HIP)
        an_l = self._px_mp(lm, L_ANKLE)
        an_r = self._px_mp(lm, R_ANKLE)
        
        sh_mid = mid(sh_l, sh_r)
        hi_mid = mid(hi_l, hi_r)
        an_mid = mid(an_l, an_r)
        
        # Shoulder-wrist distance ratio
        wr_mid_y = (wr_l[1] + wr_r[1]) / 2
        raw_dist = max(0, wr_mid_y - sh_mid[1]) / self.h
        self.dist_ratio = self.sm_dist.update(raw_dist)
        
        # Body angle for form check
        raw_body = angle3(sh_mid, hi_mid, an_mid)
        self.body_angle = self.sm_body.update(raw_body)
        
        self.sh_y = int(self.sm_sh_y.update(sh_mid[1]))
        self.good_form = self.body_angle >= BODY_STRAIGHT_DEG
        
        # Knee check
        kn_l = self._px_mp(lm, L_KNEE)
        kn_r = self._px_mp(lm, R_KNEE)
        kn_mid = mid(kn_l, kn_r)
        
        # Calibration
        if self.phase == self.Phase.CALIB:
            self._run_calibration(sh_mid[1])
            return False, None
        
        if not exam_active or self.phase != self.Phase.RUNNING:
            return False, None
        
        # Termination check
        term = self._check_termination(kn_mid[1], an_mid[1])
        if term:
            return False, term
        
        # Count logic
        return self._count_logic(), None
    
    def update_yolo(self, keypoints, side, exam_active: bool):
        """Update using YOLO keypoints"""
        if side == 'L':
            shoulder_idx, elbow_idx, wrist_idx = 5, 7, 9
            hip_idx, knee_idx, ankle_idx = 11, 13, 15
        else:  # 'R' or 'F' right side
            shoulder_idx, elbow_idx, wrist_idx = 6, 8, 10
            hip_idx, knee_idx, ankle_idx = 12, 14, 16
        
        sh = keypoints[shoulder_idx]
        el = keypoints[elbow_idx]
        wr = keypoints[wrist_idx]
        hi = keypoints[hip_idx]
        kn = keypoints[knee_idx]
        an = keypoints[ankle_idx]
        
        # Elbow angle (primary for YOLO counting)
        self.elbow_angle = angle3(sh, el, wr)
        
        # Shoulder-wrist distance
        raw_dist = max(0, wr[1] - sh[1]) / self.h
        self.dist_ratio = self.sm_dist.update(raw_dist)
        
        # Body angle
        raw_body = angle3(sh, hi, an)
        self.body_angle = self.sm_body.update(raw_body)
        
        self.sh_y = int(self.sm_sh_y.update(sh[1]))
        self.good_form = self.body_angle >= BODY_STRAIGHT_DEG
        
        # Calibration
        if self.phase == self.Phase.CALIB:
            self._run_calibration(sh[1])
            return False, None
        
        if not exam_active or self.phase != self.Phase.RUNNING:
            return False, None
        
        # Termination check
        term = self._check_termination(kn[1], an[1])
        if term:
            return False, term
        
        # YOLO-specific counting (using elbow angle)
        return self._count_logic_yolo(), None
    
    def _count_logic(self) -> bool:
        """Count based on distance ratio (MediaPipe mode)"""
        counted = False
        dr = self.dist_ratio
        
        is_up = dr > DIST_UP_RATIO
        is_down = dr < DIST_DOWN_RATIO
        
        if is_down and self.stage in ("UP", "–"):
            self.stage = "DOWN"
            self._rep_reached_down = True
            if not self.good_form:
                self._rep_valid = False
        
        elif is_up and self.stage == "DOWN":
            if self._rep_reached_down and self._rep_valid:
                self.count += 1
                counted = True
            self._rep_reached_down = False
            self._rep_valid = True
            self.stage = "UP"
        
        elif is_up and self.stage == "–":
            self.stage = "UP"
        
        if not self.good_form and self.stage == "DOWN":
            self._rep_valid = False
        
        return counted
    
    def _count_logic_yolo(self) -> bool:
        """Count based on elbow angle (YOLO mode)"""
        counted = False
        angle = self.elbow_angle
        
        # DOWN: elbow angle < 90 degrees
        # UP: elbow angle > 150 degrees
        is_up = angle > 150
        is_down = angle < 90
        
        if is_down and self.stage in ("UP", "–"):
            self.stage = "DOWN"
            self._rep_reached_down = True
            if not self.good_form:
                self._rep_valid = False
        
        elif is_up and self.stage == "DOWN":
            if self._rep_reached_down and self._rep_valid:
                self.count += 1
                counted = True
            self._rep_reached_down = False
            self._rep_valid = True
            self.stage = "UP"
        
        elif is_up and self.stage == "–":
            self.stage = "UP"
        
        if not self.good_form and self.stage == "DOWN":
            self._rep_valid = False
        
        return counted
    
    def _check_termination(self, kn_y: int, an_y: int):
        """Check for exam termination conditions"""
        knee_to_ankle = max(0, an_y - kn_y) / self.h
        plank_broken = self.body_angle < PLANK_BREAK_ANGLE
        knee_on_floor = knee_to_ankle < KNEE_FLOOR_RATIO
        
        if knee_on_floor:
            self._invalid_frames += 1
            self.term_reason = "knee_on_floor"
        elif plank_broken:
            self._invalid_frames += 1
            self.term_reason = "plank_broken"
        else:
            self._invalid_frames = max(0, self._invalid_frames - 2)
            if self._invalid_frames == 0:
                self.term_reason = None
        
        if self._invalid_frames >= INVALID_FRAME_LIMIT:
            return self.term_reason
        return None
    
    def _px_mp(self, lm, idx):
        """Convert MediaPipe normalized coordinates to pixels"""
        return (int(lm[idx].x * self.w), int(lm[idx].y * self.h))
    
    def start_calibration(self):
        """Start calibration phase"""
        self.phase = self.Phase.CALIB
        self._calib_start = time.time()
        self._calib_sh_ys = []
        self.calib_left = CALIB_SECONDS
        self.count = 0
        self.stage = "–"
        self._rep_reached_down = False
        self._rep_valid = True
        print("[Analyser] Calibration started")
    
    def _run_calibration(self, sh_y: int):
        """Run calibration frame update"""
        elapsed = time.time() - self._calib_start
        self.calib_left = max(0.0, CALIB_SECONDS - elapsed)
        self._calib_sh_ys.append(sh_y)
        
        if elapsed >= CALIB_SECONDS:
            self._finish_calibration()
    
    def _finish_calibration(self):
        """Complete calibration and set thresholds"""
        if self._calib_sh_ys:
            avg_y = int(np.mean(self._calib_sh_ys))
            self.top_y = max(20, avg_y - 15)
            self.bot_y = min(self.h - 20, avg_y + 110)
        self.phase = self.Phase.RUNNING
        self.stage = "–"
        print(f"[Analyser] Calibration done → top_y={self.top_y}, bot_y={self.bot_y}")
    
    def reset(self):
        """Reset all state"""
        self.count = 0
        self.stage = "–"
        self.phase = self.Phase.IDLE
        self.good_form = True
        self._rep_reached_down = False
        self._rep_valid = True
        for s in (self.sm_dist, self.sm_body, self.sm_sh_y):
            s.clear()

# ──────────────────────────────────────────────────────────
#  DRAWING FUNCTIONS
# ──────────────────────────────────────────────────────────
def draw_line(frame, y, color, label):
    """Draw dashed horizontal line"""
    h, w = frame.shape[:2]
    dash, gap = 22, 9
    x = 0
    while x < w:
        cv2.line(frame, (x, y), (min(x + dash, w), y), color, 2)
        x += dash + gap
    cv2.putText(frame, label, (8, y - 7),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

def draw_pushup_bar(frame, angle, min_angle=70, max_angle=180):
    """Draw push-up progress bar (from your YOLO implementation)"""
    angle = max(min(angle, max_angle), min_angle)
    
    bar_x, bar_width = 30, 30
    bar_height = 200
    bar_y = (frame.shape[0] - bar_height) // 2
    
    empty = (230, 230, 230)
    red, green, outline = (0, 0, 255), (0, 255, 0), (50, 50, 50)
    
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), empty, -1)
    
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, "UP", (bar_x, bar_y - 10), font, 0.6, red, 2)
    cv2.putText(frame, "DOWN", (bar_x - 10, bar_y + bar_height + 25), font, 0.6, green, 2)
    
    mid_angle = (min_angle + max_angle) // 2
    half_h = bar_height // 2
    
    if angle < mid_angle:
        ratio = (mid_angle - angle) / (mid_angle - min_angle)
        fill = int(half_h * ratio)
        cv2.rectangle(frame, (bar_x, bar_y + half_h),
                     (bar_x + bar_width, bar_y + half_h + fill), green, -1)
    else:
        ratio = (angle - mid_angle) / (max_angle - mid_angle)
        fill = int(half_h * ratio)
        cv2.rectangle(frame, (bar_x, bar_y + half_h - fill),
                     (bar_x + bar_width, bar_y + half_h), red, -1)
    
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), outline, 2)
    return frame

def draw_skeleton_mp(frame, lm, h, w, good_form):
    """Draw MediaPipe skeleton"""
    col = C_GREEN if good_form else C_RED
    
    def px(i): 
        return int(lm[i].x * w), int(lm[i].y * h)
    
    segs = [
        (L_SHOULDER, R_SHOULDER),
        (L_SHOULDER, L_ELBOW), (L_ELBOW, L_WRIST),
        (R_SHOULDER, R_ELBOW), (R_ELBOW, R_WRIST),
        (L_SHOULDER, L_HIP), (R_SHOULDER, R_HIP),
        (L_HIP, R_HIP),
        (L_HIP, L_KNEE), (L_KNEE, L_ANKLE),
        (R_HIP, R_KNEE), (R_KNEE, R_ANKLE),
    ]
    for a, b in segs:
        if lm[a].visibility > 0.4 and lm[b].visibility > 0.4:
            cv2.line(frame, px(a), px(b), col, 2, cv2.LINE_AA)
    
    dots = [L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW,
            L_WRIST, R_WRIST, L_HIP, R_HIP,
            L_KNEE, R_KNEE, L_ANKLE, R_ANKLE]
    for i in dots:
        if lm[i].visibility > 0.4:
            cv2.circle(frame, px(i), 5, col, -1, cv2.LINE_AA)
            cv2.circle(frame, px(i), 7, C_WHITE, 1, cv2.LINE_AA)

def draw_skeleton_yolo(frame, keypoints, good_form):
    """Draw YOLO skeleton"""
    col = C_GREEN if good_form else C_RED
    
    connections = [
        (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
        (5, 11), (6, 12), (11, 12),
        (11, 13), (13, 15), (12, 14), (14, 16)
    ]
    
    for a, b in connections:
        if a < len(keypoints) and b < len(keypoints):
            pt1 = (int(keypoints[a][0]), int(keypoints[a][1]))
            pt2 = (int(keypoints[b][0]), int(keypoints[b][1]))
            cv2.line(frame, pt1, pt2, col, 2, cv2.LINE_AA)
    
    for i in range(len(keypoints)):
        if i in [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]:
            pt = (int(keypoints[i][0]), int(keypoints[i][1]))
            cv2.circle(frame, pt, 5, col, -1, cv2.LINE_AA)
            cv2.circle(frame, pt, 7, C_WHITE, 1, cv2.LINE_AA)

def draw_fps(frame, fps):
    """Draw FPS counter"""
    cv2.putText(frame, f"FPS {fps:.0f}",
                (8, frame.shape[0] - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, C_GREY, 1, cv2.LINE_AA)

# ──────────────────────────────────────────────────────────
#  RIGHT PANEL (from v2.0)
# ──────────────────────────────────────────────────────────
def card(panel, x, y, w, h, title, val, vcol=C_WHITE, sub=""):
    """Draw a card on the panel"""
    cv2.rectangle(panel, (x, y), (x + w, y + h), C_CARD, -1)
    cv2.rectangle(panel, (x, y), (x + w, y + h), C_ACCENT, 1)
    cv2.putText(panel, title.upper(), (x + 10, y + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, C_GREY, 1, cv2.LINE_AA)
    cv2.putText(panel, str(val), (x + 10, y + h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 1.05, vcol, 2, cv2.LINE_AA)
    if sub:
        tx = x + 10 + len(str(val)) * 20
        cv2.putText(panel, sub, (tx, y + h - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, C_GREY, 1, cv2.LINE_AA)

def build_panel(analyser, time_left, exam_active, result, panel_w, panel_h):
    """Build the right panel UI"""
    p = np.full((panel_h, panel_w, 3), C_PANEL, dtype=np.uint8)
    
    # Header
    cv2.rectangle(p, (0, 0), (panel_w, 58), C_BG, -1)
    cv2.putText(p, "PUSH-UP EXAM", (12, 26),
                cv2.FONT_HERSHEY_DUPLEX, 0.72, C_ACCENT, 1, cv2.LINE_AA)
    cv2.putText(p, "AI Fitness Assessment v3", (12, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, C_GREY, 1, cv2.LINE_AA)
    cv2.line(p, (0, 58), (panel_w, 58), C_ACCENT, 1)
    
    cw = panel_w - 24
    ch = 68
    mg = 10
    x0 = 12
    
    # Count
    card(p, x0, 66, cw, ch, "Push-Ups",
         analyser.count,
         C_ACCENT if analyser.count < PASS_THRESHOLD else C_GREEN,
         f"/ {PASS_THRESHOLD}")
    
    # Timer
    tl = max(0.0, time_left)
    t_str = f"{int(tl)//60}:{int(tl)%60:02d}"
    t_col = C_GREEN if tl > 30 else C_YELLOW if tl > 10 else C_RED
    card(p, x0, 66 + (ch + mg), cw, ch, "Remaining", t_str, t_col)
    
    # Stage
    sc = C_GREEN if analyser.stage == "UP" else (
         C_YELLOW if analyser.stage == "DOWN" else C_GREY)
    card(p, x0, 66 + (ch + mg) * 2, cw, ch, "Stage", analyser.stage, sc)
    
    # Form
    form_txt = "GOOD FORM" if analyser.good_form else "BAD  FORM"
    form_col = C_GREEN if analyser.good_form else C_RED
    card(p, x0, 66 + (ch + mg) * 3, cw, ch, "Posture", form_txt, form_col)
    
    # Result overlay
    if result is not None:
        passed = result["passed"]
        ry = panel_h - 120
        bg = (10, 60, 10) if passed else (10, 10, 60)
        cv2.rectangle(p, (0, ry), (panel_w, panel_h), bg, -1)
        cv2.line(p, (0, ry), (panel_w, ry), C_GREEN if passed else C_RED, 2)
        verdict = "PASSED ✓" if passed else "FAILED ✗"
        vcol = C_GREEN if passed else C_RED
        cv2.putText(p, verdict, (x0, ry + 50),
                    cv2.FONT_HERSHEY_DUPLEX, 1.1, vcol, 2, cv2.LINE_AA)
        cv2.putText(p, f"Count: {result['count']} push-ups",
                    (x0, ry + 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, C_WHITE, 1, cv2.LINE_AA)
        cv2.putText(p, "SPACE to restart",
                    (x0, ry + 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, C_GREY, 1, cv2.LINE_AA)
    
    return p

# ──────────────────────────────────────────────────────────
#  EXAM CONTROLLER
# ──────────────────────────────────────────────────────────
class Exam:
    def __init__(self):
        self.db = DB()
        self.active = False
        self.finished = False
        self._t_start = 0.0
        self.result = None
        self.mode = "live"  # "live" or "video"
    
    @property
    def time_left(self):
        if not self.active:
            return float(EXAM_DURATION)
        return max(0.0, EXAM_DURATION - (time.time() - self._t_start))
    
    def start(self, mode="live"):
        self.active = True
        self.finished = False
        self._t_start = time.time()
        self.result = None
        self.mode = mode
    
    def finish(self, count, reason="timer"):
        if self.finished:
            return
        self.active = False
        self.finished = True
        duration = time.time() - self._t_start
        passed = count >= PASS_THRESHOLD
        self.result = {"count": count, "passed": passed, "reason": reason}
        self.db.save(count, passed, duration, self.mode)
    
    def reset(self):
        self.active = False
        self.finished = False
        self.result = None

# ──────────────────────────────────────────────────────────
#  MAIN - UNIFIED INTERFACE
# ──────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  AI Push-Up Exam System  v3.0  (HYBRID)")
    print("  SPACE = Start Live | L/R/F = Video Mode")
    print("  Q/ESC = Quit")
    print("=" * 60)
    
    # Initialize models
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=0.55,
        min_tracking_confidence=0.55,
    )
    
    yolo_model = None
    if USE_YOLO:
        try:
            yolo_model = YOLO('yolov8n-pose.pt')
            print(f"[YOLO] Model loaded on: {yolo_model.device}")
        except Exception as e:
            print(f"[YOLO] Failed to load: {e}")
    
    # Camera setup
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("[ERROR] Cannot open camera.")
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
    
    ret, frame0 = cap.read()
    if not ret:
        print("[ERROR] Cannot read from camera.")
        cap.release()
        sys.exit(1)
    h, w = frame0.shape[:2]
    
    analyser = PushUpAnalyser(h, w)
    exam = Exam()
    
    fps_t, fps_n, fps_disp = time.time(), 0, 0.0
    
    # Mode state
    current_mode = "menu"  # "menu", "live", "video_L", "video_R", "video_F"
    video_cap = None
    bg_img = None
    
    # Load background if available
    if os.path.exists('bg.png'):
        bg_img = cv2.imread('bg.png')
    
    win = "PushUp Counter v3.0"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, w + PANEL_WIDTH, h)
    
    while True:
        # Handle video mode
        if current_mode.startswith("video") and video_cap is not None:
            ret, frame = video_cap.read()
            if not ret:
                print("[VIDEO] End of video")
                exam.finish(analyser.count, "video_end")
                current_mode = "menu"
                video_cap.release()
                video_cap = None
                analyser.reset()
                exam.reset()
                continue
        elif current_mode == "menu":
            # Show menu background
            if bg_img is not None:
                frame = bg_img.copy()
                frame = cv2.resize(frame, (w, h))
            else:
                frame = np.zeros((h, w, 3), dtype=np.uint8)
                cv2.putText(frame, "Push-Up Counter v3.0", (w//4, h//2),
                           cv2.FONT_HERSHEY_DUPLEX, 1.5, C_ACCENT, 2, cv2.LINE_AA)
                cv2.putText(frame, "SPACE: Live  |  L/R/F: Videos  |  Q: Quit",
                           (w//6, h//2 + 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, C_WHITE, 1, cv2.LINE_AA)
        else:
            # Live mode
            ret, frame = cap.read()
            if not ret:
                continue
            frame = cv2.flip(frame, 1)
        
        # Process frame based on mode
        if current_mode == "live":
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = pose.process(rgb)
            
            if res.pose_landmarks:
                lm = res.pose_landmarks.landmark
                counted, term = analyser.update_mediapipe(lm, exam.active)
                
                if counted:
                    print(f"[COUNT] Push-up #{analyser.count}")
                if term and exam.active:
                    print(f"[EXAM] Terminated: {term}")
                    exam.finish(analyser.count, reason=term)
                
                draw_skeleton_mp(frame, lm, h, w, analyser.good_form)
                draw_pushup_bar(frame, analyser.body_angle)
            else:
                cv2.putText(frame, "No person detected",
                           (w//4, h//2),
                           cv2.FONT_HERSHEY_DUPLEX, 0.8, C_RED, 1, cv2.LINE_AA)
        
        elif current_mode.startswith("video") and yolo_model is not None:
            results = yolo_model.predict(frame, conf=0.5, verbose=False)
            if len(results) > 0 and results[0].keypoints is not None:
                keypoints = results[0].keypoints.xy[0].cpu().numpy()
                
                side = current_mode.split('_')[1]  # 'L', 'R', or 'F'
                
                if side == 'F':
                    # Process both sides for front view
                    counted_l, _ = analyser.update_yolo(keypoints, 'L', exam.active)
                    counted_r, _ = analyser.update_yolo(keypoints, 'R', exam.active)
                    counted = counted_l or counted_r
                else:
                    counted, term = analyser.update_yolo(keypoints, side, exam.active)
                    if term and exam.active:
                        print(f"[EXAM] Terminated: {term}")
                        exam.finish(analyser.count, reason=term)
                
                if counted:
                    print(f"[COUNT] Push-up #{analyser.count}")
                
                draw_skeleton_yolo(frame, keypoints, analyser.good_form)
                draw_pushup_bar(frame, analyser.elbow_angle)
        
        # Draw reference lines
        if current_mode != "menu":
            draw_line(frame, analyser.top_y, C_TOP, "TOP (start pos)")
            draw_line(frame, analyser.bot_y, C_BOTTOM, "BOTTOM")
        
        # Exam time check
        if exam.active and exam.time_left <= 0:
            exam.finish(analyser.count, "timer")
        
        # FPS
        fps_n += 1
        if time.time() - fps_t >= 1.0:
            fps_disp = fps_n / (time.time() - fps_t)
            fps_n, fps_t = 0, time.time()
        draw_fps(frame, fps_disp)
        
        # Panel
        panel = build_panel(analyser, exam.time_left, exam.active, exam.result, PANEL_WIDTH, h)
        
        # Display
        display = np.hstack([frame, panel])
        cv2.imshow(win, display)
        
        # Key handling
        key = cv2.waitKey(1) & 0xFF
        
        if key in (ord('q'), 27):
            print("[APP] Quit.")
            break
        
        elif key == ord(' '):
            # Start live mode
            if current_mode != "live" or exam.finished:
                if video_cap is not None:
                    video_cap.release()
                    video_cap = None
                analyser.reset()
                exam.reset()
                current_mode = "live"
                analyser.start_calibration()
                print("[APP] Live calibration started!")
        
        elif key in [ord('l'), ord('L')] and yolo_model is not None:
            # Start left video
            video_path = get_random_video('L')
            if video_path:
                video_cap = cv2.VideoCapture(video_path)
                analyser.reset()
                exam.reset()
                current_mode = "video_L"
                exam.start("video")
                print(f"[VIDEO L] Playing: {video_path}")
        
        elif key in [ord('r'), ord('R')] and yolo_model is not None:
            # Start right video
            video_path = get_random_video('R')
            if video_path:
                video_cap = cv2.VideoCapture(video_path)
                analyser.reset()
                exam.reset()
                current_mode = "video_R"
                exam.start("video")
                print(f"[VIDEO R] Playing: {video_path}")
        
        elif key in [ord('f'), ord('F')] and yolo_model is not None:
            # Start front video
            video_path = get_random_video('F')
            if video_path:
                video_cap = cv2.VideoCapture(video_path)
                analyser.reset()
                exam.reset()
                current_mode = "video_F"
                exam.start("video")
                print(f"[VIDEO F] Playing: {video_path}")
        
        # Auto-start exam after calibration
        if (analyser.phase == PushUpAnalyser.Phase.RUNNING 
                and not exam.active and not exam.finished):
            exam.start("live")
            print("[EXAM] Started!")
    
    # Cleanup
    if video_cap is not None:
        video_cap.release()
    cap.release()
    if yolo_model is not None:
        del yolo_model
    pose.close()
    cv2.destroyAllWindows()
    
    # Show history
    rows = exam.db.history(5)
    if rows:
        print("\n── Last 5 Results ──────────────")
        for r in rows:
            print(f"  #{r[0]}  {r[1]:>3} push-ups  {r[2]:>8}  {r[3]}")
    print("Goodbye!")

def get_random_video(folder_name):
    """Get random video from specified folder"""
    folder_path = os.path.join('Videos', folder_name)
    if not os.path.exists(folder_path):
        print(f"[ERROR] Folder not found: {folder_path}")
        return None
    video_files = [f for f in os.listdir(folder_path) 
                   if f.endswith(('.mp4', '.avi', '.mov'))]
    if not video_files:
        print(f"[ERROR] No videos in: {folder_path}")
        return None
    selected_video = random.choice(video_files)
    return os.path.join(folder_path, selected_video)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        cv2.destroyAllWindows()
        print("\nInterrupted.")
    except Exception as e:
        cv2.destroyAllWindows()
        print(f"\n[FATAL] {e}")
        raise