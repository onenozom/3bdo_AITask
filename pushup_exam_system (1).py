"""
╔══════════════════════════════════════════════════════════════════════════════╗
║              AI-POWERED PUSH-UP EXAM SYSTEM                                 ║
║  OpenCV · YOLOv8 Pose · NumPy · SQLite3 · Tkinter GUI                      ║
╚══════════════════════════════════════════════════════════════════════════════╝

Dependencies:
    pip install opencv-python ultralytics numpy

Usage:
    python pushup_exam_system.py

Controls:
    [SPACE]  → Start exam
    [Q]      → Quit application
    [R]      → Reset / New exam
"""

import cv2
import numpy as np
import sqlite3
import time
import threading
import tkinter as tk
from tkinter import font as tkfont
from datetime import datetime
from collections import deque
import sys
import os

# ─── Try importing YOLOv8 (ultralytics) ─────────────────────────────────────
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("[WARNING] ultralytics not found. Install: pip install ultralytics")
    print("[INFO]    Running in DEMO mode with simulated data.\n")


# ═══════════════════════════════════════════════════════════════════════════════
#  CONSTANTS & CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

EXAM_DURATION        = 120          # seconds (2 minutes)
PASS_THRESHOLD       = 20           # push-ups needed to pass
BODY_ANGLE_THRESHOLD = 160.0        # degrees — straight body threshold
CAMERA_INDEX         = r"C:\Users\tanss\Downloads\Project\-AI-Push-Up-Counter-Using-YOLOv8-Pose-Estimation-main\example\R\02.mp4"            # webcam index
FRAME_WIDTH          = 640
FRAME_HEIGHT         = 480
DB_PATH              = "pushup_exam.db"

# YOLOv8 pose keypoint indices (COCO format)
KP_NOSE          = 0
KP_LEFT_SHOULDER = 5
KP_RIGHT_SHOULDER= 6
KP_LEFT_ELBOW    = 7
KP_RIGHT_ELBOW   = 8
KP_LEFT_WRIST    = 9
KP_RIGHT_WRIST   = 10
KP_LEFT_HIP      = 11
KP_RIGHT_HIP     = 12
KP_LEFT_KNEE     = 13
KP_RIGHT_KNEE    = 14
KP_LEFT_ANKLE    = 15
KP_RIGHT_ANKLE   = 16

# Skeleton connections to draw
SKELETON_CONNECTIONS = [
    (KP_LEFT_SHOULDER,  KP_RIGHT_SHOULDER),
    (KP_LEFT_SHOULDER,  KP_LEFT_ELBOW),
    (KP_LEFT_ELBOW,     KP_LEFT_WRIST),
    (KP_RIGHT_SHOULDER, KP_RIGHT_ELBOW),
    (KP_RIGHT_ELBOW,    KP_RIGHT_WRIST),
    (KP_LEFT_SHOULDER,  KP_LEFT_HIP),
    (KP_RIGHT_SHOULDER, KP_RIGHT_HIP),
    (KP_LEFT_HIP,       KP_RIGHT_HIP),
    (KP_LEFT_HIP,       KP_LEFT_KNEE),
    (KP_LEFT_KNEE,      KP_LEFT_ANKLE),
    (KP_RIGHT_HIP,      KP_RIGHT_KNEE),
    (KP_RIGHT_KNEE,     KP_RIGHT_ANKLE),
]

# Color palette (BGR)
COLOR_GREEN      = (0, 230, 80)
COLOR_RED        = (0, 60, 255)
COLOR_YELLOW     = (0, 220, 255)
COLOR_WHITE      = (255, 255, 255)
COLOR_DARK       = (18, 18, 28)
COLOR_ACCENT     = (0, 200, 255)
COLOR_PANEL_BG   = (22, 26, 38)
COLOR_LINE_TOP   = (0, 230, 80)
COLOR_LINE_BOT   = (0, 60, 255)
COLOR_SKELETON   = (255, 200, 50)
COLOR_JOINT      = (255, 255, 255)


# ═══════════════════════════════════════════════════════════════════════════════
#  DATABASE MANAGER
# ═══════════════════════════════════════════════════════════════════════════════

class DatabaseManager:
    """Handles all SQLite operations for storing exam results."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        """Create database and table if they don't exist."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS exam_results (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                pushup_count INTEGER NOT NULL,
                status      TEXT    NOT NULL,
                exam_date   TEXT    NOT NULL,
                exam_time   TEXT    NOT NULL,
                duration_s  INTEGER NOT NULL
            )
        """)
        conn.commit()
        conn.close()
        print(f"[DB] Database ready at '{self.db_path}'")

    def save_result(self, pushup_count: int, status: str, duration_s: int):
        """Save a completed exam result."""
        now = datetime.now()
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO exam_results (pushup_count, status, exam_date, exam_time, duration_s)
            VALUES (?, ?, ?, ?, ?)
        """, (
            pushup_count,
            status,
            now.strftime("%Y-%m-%d"),
            now.strftime("%H:%M:%S"),
            duration_s
        ))
        conn.commit()
        last_id = cursor.lastrowid
        conn.close()
        print(f"[DB] Result saved → ID={last_id}, count={pushup_count}, status={status}")
        return last_id

    def get_all_results(self):
        """Retrieve all exam records."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM exam_results ORDER BY id DESC")
        rows = cursor.fetchall()
        conn.close()
        return rows


# ═══════════════════════════════════════════════════════════════════════════════
#  POSE ANALYSER
# ═══════════════════════════════════════════════════════════════════════════════

class PoseAnalyser:
    """
    Analyses pose keypoints to:
      - Calculate body straightness angle.
      - Determine shoulder height relative to reference lines.
      - Track push-up stages (UP / DOWN).
      - Validate and count push-ups.
    """

    def __init__(self, frame_height: int):
        self.frame_height = frame_height

        # Reference lines (y-coordinates, set dynamically on first detection)
        self.top_line_y    = int(frame_height * 0.30)   # ~30% from top
        self.bottom_line_y = int(frame_height * 0.65)   # ~65% from top
        self.lines_set     = False

        # State machine
        self.stage         = "WAITING"   # WAITING → UP → DOWN → UP ...
        self.pushup_count  = 0
        self.body_straight = False
        self.body_angle    = 0.0
        self.shoulder_y    = 0

        # Flags for valid push-up tracking
        self._reached_bottom = False
        self._reached_top    = False

    # ── Geometry helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _angle_between(a, b, c) -> float:
        """
        Calculate the angle at point B formed by vectors BA and BC.
        Points are (x, y) tuples.
        """
        a, b, c = np.array(a), np.array(b), np.array(c)
        ba = a - b
        bc = c - b
        cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
        cosine = np.clip(cosine, -1.0, 1.0)
        return float(np.degrees(np.arccos(cosine)))

    @staticmethod
    def _midpoint(p1, p2):
        return ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)

    @staticmethod
    def _valid_kp(kp, conf_threshold=0.3):
        """Return True if keypoint confidence is sufficient."""
        return kp[2] >= conf_threshold if len(kp) > 2 else True

    # ── Main analysis ─────────────────────────────────────────────────────────

    def analyse(self, keypoints) -> dict:
        """
        Process a list of 17 keypoints [x, y, conf] and return analysis dict.
        Updates internal state (stage, count).
        """
        result = {
            "pushup_count":  self.pushup_count,
            "stage":         self.stage,
            "body_straight": False,
            "body_angle":    0.0,
            "shoulder_y":    0,
            "valid_kps":     [],
            "collapsed":     False,
        }

        if keypoints is None or len(keypoints) < 17:
            return result

        kps = keypoints  # shape: (17, 3) — x, y, confidence

        # Extract key points
        ls = kps[KP_LEFT_SHOULDER]
        rs = kps[KP_RIGHT_SHOULDER]
        lh = kps[KP_LEFT_HIP]
        rh = kps[KP_RIGHT_HIP]
        la = kps[KP_LEFT_ANKLE]
        ra = kps[KP_RIGHT_ANKLE]

        # Check sufficient confidence
        required = [ls, rs, lh, rh, la, ra]
        if not all(self._valid_kp(k) for k in required):
            return result

        # Midpoints for body-line calculation
        shoulder_mid = self._midpoint(ls[:2], rs[:2])
        hip_mid      = self._midpoint(lh[:2], rh[:2])
        ankle_mid    = self._midpoint(la[:2], ra[:2])

        # Body straightness angle (shoulder → hip → ankle)
        self.body_angle = self._angle_between(shoulder_mid, hip_mid, ankle_mid)
        self.body_straight = self.body_angle >= BODY_ANGLE_THRESHOLD

        # Shoulder Y position (vertical centre)
        self.shoulder_y = int(shoulder_mid[1])

        # Set reference lines based on first valid detection
        if not self.lines_set:
            self._set_reference_lines(self.shoulder_y, int(ankle_mid[1]))
            self.lines_set = True

        # Collapse detection: hip drops below ankle level (body on floor)
        hip_y   = int(hip_mid[1])
        ankle_y = int(ankle_mid[1])
        collapsed = (hip_y >= ankle_y - 10)

        # ── Stage machine ─────────────────────────────────────────────────────
        if self.body_straight and not collapsed:
            if self.shoulder_y <= self.top_line_y:
                # Shoulder at TOP position
                self._reached_top = True
                if self._reached_bottom and self._reached_top:
                    # Full range-of-motion completed → count!
                    if self.stage == "DOWN":
                        self.pushup_count += 1
                        self._reached_bottom = False
                        self._reached_top    = False
                self.stage = "UP"

            elif self.shoulder_y >= self.bottom_line_y:
                # Shoulder at BOTTOM position
                self._reached_bottom = True
                self.stage = "DOWN"

        elif collapsed:
            # Body collapsed — exam should end
            result["collapsed"] = True

        # Build list of valid keypoint indices for drawing
        valid_kps = [i for i, k in enumerate(kps) if self._valid_kp(k)]

        # Populate result
        result.update({
            "pushup_count":  self.pushup_count,
            "stage":         self.stage,
            "body_straight": self.body_straight,
            "body_angle":    self.body_angle,
            "shoulder_y":    self.shoulder_y,
            "valid_kps":     valid_kps,
            "collapsed":     result["collapsed"],
        })
        return result

    def _set_reference_lines(self, shoulder_y: int, ankle_y: int):
        """
        Dynamically set top/bottom lines based on detected body.
        Top line  = shoulder height when standing (UP position).
        Bottom line = 60% down toward ankle (DOWN position).
        """
        span = ankle_y - shoulder_y
        self.top_line_y    = max(10, shoulder_y - int(span * 0.05))
        self.bottom_line_y = shoulder_y + int(span * 0.40)

    def reset(self):
        """Reset analyser for a new exam."""
        self.stage         = "WAITING"
        self.pushup_count  = 0
        self.body_straight = False
        self.body_angle    = 0.0
        self.shoulder_y    = 0
        self._reached_bottom = False
        self._reached_top    = False
        self.lines_set     = False


# ═══════════════════════════════════════════════════════════════════════════════
#  FRAME RENDERER
# ═══════════════════════════════════════════════════════════════════════════════

class FrameRenderer:
    """Draws all overlays on the camera frame and renders the info panel."""

    def __init__(self, frame_w: int, frame_h: int, panel_w: int):
        self.frame_w = frame_w
        self.frame_h = frame_h
        self.panel_w = panel_w
        self.total_w = frame_w + panel_w

        # FPS tracking
        self._fps_times = deque(maxlen=30)
        self._fps = 0.0

    def tick_fps(self):
        """Call once per frame to update FPS counter."""
        now = time.time()
        self._fps_times.append(now)
        if len(self._fps_times) >= 2:
            elapsed = self._fps_times[-1] - self._fps_times[0]
            self._fps = (len(self._fps_times) - 1) / max(elapsed, 1e-9)

    # ── Camera frame overlays ─────────────────────────────────────────────────

    def draw_camera_overlays(self, frame, keypoints, analysis: dict,
                              top_line_y: int, bottom_line_y: int) -> np.ndarray:
        """Draw skeleton, lines, and status indicators on the camera frame."""
        h, w = frame.shape[:2]

        # Dark vignette border
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)

        # ── Reference lines ───────────────────────────────────────────────────
        # Top line (green) — UP target
        cv2.line(frame, (0, top_line_y), (w, top_line_y),
                 COLOR_LINE_TOP, 2, cv2.LINE_AA)
        self._label(frame, "  UP", (8, top_line_y - 6), COLOR_LINE_TOP, scale=0.55)

        # Bottom line (red) — DOWN target
        cv2.line(frame, (0, bottom_line_y), (w, bottom_line_y),
                 COLOR_LINE_BOT, 2, cv2.LINE_AA)
        self._label(frame, "  DOWN", (8, bottom_line_y - 6), COLOR_LINE_BOT, scale=0.55)

        # ── Skeleton ──────────────────────────────────────────────────────────
        if keypoints is not None and len(keypoints) == 17:
            kps = keypoints
            good = analysis["body_straight"]
            skel_color = COLOR_GREEN if good else COLOR_RED

            # Draw connections
            for (i, j) in SKELETON_CONNECTIONS:
                if i < len(kps) and j < len(kps):
                    pi, pj = kps[i], kps[j]
                    if pi[2] >= 0.3 and pj[2] >= 0.3:
                        pt1 = (int(pi[0]), int(pi[1]))
                        pt2 = (int(pj[0]), int(pj[1]))
                        cv2.line(frame, pt1, pt2, skel_color, 2, cv2.LINE_AA)

            # Draw joints
            for idx, kp in enumerate(kps):
                if kp[2] >= 0.3:
                    cx, cy = int(kp[0]), int(kp[1])
                    # Highlight key joints larger
                    r = 6 if idx in (KP_LEFT_SHOULDER, KP_RIGHT_SHOULDER,
                                      KP_LEFT_HIP,      KP_RIGHT_HIP,
                                      KP_LEFT_ANKLE,    KP_RIGHT_ANKLE) else 4
                    cv2.circle(frame, (cx, cy), r + 2, COLOR_DARK, -1)
                    cv2.circle(frame, (cx, cy), r, skel_color, -1, cv2.LINE_AA)

            # Shoulder indicator dot
            sy = analysis["shoulder_y"]
            if sy > 0:
                mid_x = w // 2
                cv2.circle(frame, (mid_x, sy), 10, skel_color, -1, cv2.LINE_AA)
                cv2.circle(frame, (mid_x, sy), 12, COLOR_WHITE, 1, cv2.LINE_AA)

        # ── Body angle badge ──────────────────────────────────────────────────
        angle = analysis["body_angle"]
        if angle > 0:
            badge_color = COLOR_GREEN if analysis["body_straight"] else COLOR_RED
            badge_text  = f"{angle:.0f}°"
            self._badge(frame, badge_text, (w - 90, h - 30), badge_color)

        # ── FPS ───────────────────────────────────────────────────────────────
        self._label(frame, f"FPS {self._fps:.0f}", (8, h - 10), COLOR_ACCENT, scale=0.5)

        return frame

    # ── Info panel ────────────────────────────────────────────────────────────

    def build_info_panel(self, analysis: dict, time_left: float,
                          exam_active: bool, exam_done: bool,
                          final_status: str) -> np.ndarray:
        """Build the right-side info panel as a numpy image."""
        panel = np.full((self.frame_h, self.panel_w, 3),
                        COLOR_PANEL_BG, dtype=np.uint8)

        # Subtle grid lines for depth
        for y in range(0, self.frame_h, 40):
            cv2.line(panel, (0, y), (self.panel_w, y), (30, 34, 50), 1)
        for x in range(0, self.panel_w, 40):
            cv2.line(panel, (x, 0), (x, self.frame_h), (30, 34, 50), 1)

        # Top accent bar
        cv2.rectangle(panel, (0, 0), (self.panel_w, 4), COLOR_ACCENT, -1)

        y = 28
        # ── Title ─────────────────────────────────────────────────────────────
        self._center_text(panel, "PUSH-UP EXAM", y, COLOR_WHITE, scale=0.75, thickness=2)
        y += 22
        self._center_text(panel, "AI ASSESSMENT SYSTEM", y, COLOR_ACCENT, scale=0.42)
        y += 30

        cv2.line(panel, (15, y), (self.panel_w - 15, y), (60, 65, 90), 1)
        y += 18

        # ── Count card ────────────────────────────────────────────────────────
        count = analysis.get("pushup_count", 0)
        self._card(panel, "PUSH-UPS", str(count), y,
                   COLOR_ACCENT if count < PASS_THRESHOLD else COLOR_GREEN)
        y += 72

        # ── Timer card ────────────────────────────────────────────────────────
        mins  = int(time_left) // 60
        secs  = int(time_left) % 60
        timer_str = f"{mins:01d}:{secs:02d}"
        timer_color = COLOR_GREEN if time_left > 30 else (
                       COLOR_YELLOW if time_left > 10 else COLOR_RED)
        self._card(panel, "TIME LEFT", timer_str, y, timer_color)
        y += 72

        # ── Stage ─────────────────────────────────────────────────────────────
        stage = analysis.get("stage", "WAITING")
        stage_color = (COLOR_GREEN if stage == "UP" else
                        COLOR_RED   if stage == "DOWN" else
                        COLOR_YELLOW)
        self._card(panel, "STAGE", stage, y, stage_color)
        y += 72

        # ── Posture ───────────────────────────────────────────────────────────
        good = analysis.get("body_straight", False)
        posture_text  = "GOOD FORM" if good else "BAD FORM"
        posture_color = COLOR_GREEN if good else COLOR_RED
        self._card(panel, "POSTURE", posture_text, y, posture_color)
        y += 72

        cv2.line(panel, (15, y), (self.panel_w - 15, y), (60, 65, 90), 1)
        y += 18

        # ── Angle indicator bar ───────────────────────────────────────────────
        angle = analysis.get("body_angle", 0.0)
        self._angle_bar(panel, angle, y)
        y += 50

        # ── Status / Result ───────────────────────────────────────────────────
        if exam_done and final_status:
            passed = final_status == "PASSED"
            res_color = COLOR_GREEN if passed else COLOR_RED
            # Big result box
            cv2.rectangle(panel, (10, y), (self.panel_w - 10, y + 60),
                           res_color, -1)
            cv2.rectangle(panel, (10, y), (self.panel_w - 10, y + 60),
                           COLOR_WHITE, 1)
            self._center_text(panel, "RESULT", y + 16, COLOR_WHITE, scale=0.5)
            self._center_text(panel, final_status, y + 42, COLOR_WHITE,
                               scale=1.0, thickness=2)
            y += 70
            needed = PASS_THRESHOLD - count
            if not passed and needed > 0:
                self._center_text(panel, f"needed {needed} more", y,
                                   (160, 160, 160), scale=0.42)
        elif not exam_active and not exam_done:
            # Idle state — show instructions
            self._center_text(panel, "Press SPACE to start", y + 15,
                               COLOR_YELLOW, scale=0.48)
        else:
            # Progress bar
            progress = min(count / PASS_THRESHOLD, 1.0)
            self._progress_bar(panel, progress, y + 10)

        # ── Bottom hint ───────────────────────────────────────────────────────
        hint_y = self.frame_h - 20
        self._center_text(panel, "[Q] Quit   [R] Reset", hint_y,
                           (90, 90, 110), scale=0.40)

        return panel

    # ── Drawing helpers ───────────────────────────────────────────────────────

    def _label(self, img, text, pos, color, scale=0.5, thickness=1):
        cv2.putText(img, text, pos, cv2.FONT_HERSHEY_DUPLEX,
                    scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
        cv2.putText(img, text, pos, cv2.FONT_HERSHEY_DUPLEX,
                    scale, color, thickness, cv2.LINE_AA)

    def _center_text(self, img, text, y, color, scale=0.6, thickness=1):
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, thickness)
        x = (self.panel_w - tw) // 2
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_DUPLEX,
                    scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_DUPLEX,
                    scale, color, thickness, cv2.LINE_AA)

    def _badge(self, img, text, pos, color):
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 0.6, 1)
        x, y = pos
        cv2.rectangle(img, (x - 4, y - 18), (x + tw + 4, y + 4), color, -1)
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_DUPLEX,
                    0.6, COLOR_DARK, 1, cv2.LINE_AA)

    def _card(self, img, label: str, value: str, y: int, color):
        """Draw a metric card."""
        margin = 12
        card_h  = 64
        cv2.rectangle(img, (margin, y), (self.panel_w - margin, y + card_h),
                       (32, 36, 52), -1)
        cv2.rectangle(img, (margin, y), (self.panel_w - margin, y + card_h),
                       color, 1)
        # Left accent stripe
        cv2.rectangle(img, (margin, y), (margin + 4, y + card_h), color, -1)
        # Label
        cv2.putText(img, label, (margin + 12, y + 20),
                    cv2.FONT_HERSHEY_DUPLEX, 0.38, (140, 145, 175), 1, cv2.LINE_AA)
        # Value — scale down if long
        val_scale = 0.9 if len(value) <= 4 else 0.65
        cv2.putText(img, value, (margin + 12, y + 52),
                    cv2.FONT_HERSHEY_DUPLEX, val_scale, color, 2, cv2.LINE_AA)

    def _angle_bar(self, img, angle: float, y: int):
        """Draw body angle progress bar."""
        margin = 15
        bar_w  = self.panel_w - margin * 2
        bar_h  = 14
        filled = int(bar_w * min(angle / 180.0, 1.0))
        color  = COLOR_GREEN if angle >= BODY_ANGLE_THRESHOLD else COLOR_RED

        cv2.putText(img, f"BODY ANGLE  {angle:.0f}°",
                    (margin, y + 10), cv2.FONT_HERSHEY_DUPLEX,
                    0.38, (140, 145, 175), 1, cv2.LINE_AA)
        # Track
        cv2.rectangle(img, (margin, y + 16), (margin + bar_w, y + 16 + bar_h),
                       (45, 48, 65), -1)
        # Fill
        if filled > 0:
            cv2.rectangle(img, (margin, y + 16), (margin + filled, y + 16 + bar_h),
                           color, -1)
        # Threshold marker
        thresh_x = margin + int(bar_w * BODY_ANGLE_THRESHOLD / 180.0)
        cv2.line(img, (thresh_x, y + 14), (thresh_x, y + 32), COLOR_WHITE, 1)

    def _progress_bar(self, img, progress: float, y: int):
        """Draw push-up progress toward goal."""
        margin = 15
        bar_w  = self.panel_w - margin * 2
        bar_h  = 16
        filled = int(bar_w * progress)
        color  = COLOR_GREEN if progress >= 1.0 else COLOR_ACCENT

        cv2.putText(img, f"PROGRESS  {int(progress*100)}%",
                    (margin, y - 4), cv2.FONT_HERSHEY_DUPLEX,
                    0.38, (140, 145, 175), 1, cv2.LINE_AA)
        cv2.rectangle(img, (margin, y + 4), (margin + bar_w, y + 4 + bar_h),
                       (45, 48, 65), -1)
        if filled > 0:
            cv2.rectangle(img, (margin, y + 4), (margin + filled, y + 4 + bar_h),
                           color, -1)


# ═══════════════════════════════════════════════════════════════════════════════
#  EXAM CONTROLLER
# ═══════════════════════════════════════════════════════════════════════════════

class ExamController:
    """
    Main controller: manages exam state machine, coordinates
    YOLO inference, pose analysis, rendering, and database saves.
    """

    def __init__(self):
        self.db       = DatabaseManager(DB_PATH)
        self.analyser = PoseAnalyser(FRAME_HEIGHT)
        self.renderer = FrameRenderer(FRAME_WIDTH, FRAME_HEIGHT, panel_w=300)

        # Exam state
        self.exam_active  = False
        self.exam_done    = False
        self.start_time   = 0.0
        self.time_left    = float(EXAM_DURATION)
        self.final_status = ""
        self.last_analysis: dict = {}

        # YOLO model
        self.model = None

        # Webcam
        self.cap = None

        # Thread control
        self._running = False
        self._lock    = threading.Lock()

    # ── Model loading ─────────────────────────────────────────────────────────

    def load_model(self):
        """Load YOLOv8 pose model (downloads on first run ~6 MB)."""
        if not YOLO_AVAILABLE:
            print("[INFO] Demo mode — no YOLO model loaded.")
            return False
        try:
            print("[MODEL] Loading YOLOv8n-pose ...")
            self.model = YOLO("yolov8n-pose.pt")
            print("[MODEL] Loaded successfully.")
            return True
        except Exception as e:
            print(f"[MODEL] Failed to load: {e}")
            return False

    # ── Camera ────────────────────────────────────────────────────────────────

    def open_camera(self) -> bool:
        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        if not self.cap.isOpened():
            print("[CAM] Cannot open webcam.")
            return False
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        print("[CAM] Camera opened.")
        return True

    # ── Exam control ──────────────────────────────────────────────────────────

    def start_exam(self):
        if self.exam_active or self.exam_done:
            return
        self.analyser.reset()
        self.start_time   = time.time()
        self.time_left    = float(EXAM_DURATION)
        self.final_status = ""
        self.exam_active  = True
        self.exam_done    = False
        print("[EXAM] Started.")

    def reset_exam(self):
        self.exam_active  = False
        self.exam_done    = False
        self.time_left    = float(EXAM_DURATION)
        self.final_status = ""
        self.analyser.reset()
        print("[EXAM] Reset.")

    def _end_exam(self, reason: str = "timer"):
        if not self.exam_active:
            return
        self.exam_active = False
        self.exam_done   = True
        count = self.analyser.pushup_count
        self.final_status = "PASSED" if count >= PASS_THRESHOLD else "FAILED"
        duration_s = int(time.time() - self.start_time)
        self.db.save_result(count, self.final_status, duration_s)
        print(f"[EXAM] Ended ({reason}) → {count} push-ups → {self.final_status}")

    # ── Inference ─────────────────────────────────────────────────────────────

    def _infer(self, frame) -> list:
        """
        Run YOLOv8 pose inference.
        Returns list of (17, 3) keypoint arrays (one per detected person).
        """
        if self.model is None:
            return []
        try:
            results = self.model(frame, verbose=False, conf=0.4)
            persons = []
            for r in results:
                if r.keypoints is not None:
                    for kps in r.keypoints.data:
                        persons.append(kps.cpu().numpy())  # (17, 3)
            return persons
        except Exception as e:
            print(f"[INFER] Error: {e}")
            return []

    # ── Main loop ─────────────────────────────────────────────────────────────

    def run(self):
        """Main processing loop — runs in the main thread."""
        if not self.open_camera():
            print("[ERROR] Exiting — no camera.")
            return

        self.load_model()

        window_name = "Push-Up Exam System"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name,
                          self.renderer.total_w,
                          FRAME_HEIGHT)

        print("[INFO] Press SPACE to start exam, Q to quit, R to reset.")

        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("[CAM] Frame read failed.")
                break

            # Mirror for natural feel
            frame = cv2.flip(frame, 1)
            frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))

            self.renderer.tick_fps()

            # ── Update timer ─────────────────────────────────────────────────
            if self.exam_active:
                elapsed = time.time() - self.start_time
                self.time_left = max(0.0, EXAM_DURATION - elapsed)
                if self.time_left <= 0:
                    self._end_exam("timer")

            # ── Pose inference ───────────────────────────────────────────────
            persons = self._infer(frame) if (self.exam_active or not self.exam_done) else []

            keypoints = None
            analysis  = self.analyser.analyse(None)  # default empty

            if persons:
                # Use the first detected person
                kps_raw = persons[0]
                analysis = self.analyser.analyse(kps_raw)
                keypoints = kps_raw

                # Collapse = instant exam end
                if self.exam_active and analysis.get("collapsed"):
                    self._end_exam("collapse")

                self.last_analysis = analysis

            # ── Draw overlays ────────────────────────────────────────────────
            frame = self.renderer.draw_camera_overlays(
                frame, keypoints, analysis,
                self.analyser.top_line_y,
                self.analyser.bottom_line_y
            )

            # ── Idle overlay ─────────────────────────────────────────────────
            if not self.exam_active and not self.exam_done:
                overlay = frame.copy()
                cv2.rectangle(overlay, (0, 0), (FRAME_WIDTH, FRAME_HEIGHT),
                               (0, 0, 0), -1)
                cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)
                cv2.putText(frame, "READY", (FRAME_WIDTH // 2 - 60, FRAME_HEIGHT // 2 - 10),
                            cv2.FONT_HERSHEY_DUPLEX, 1.4, COLOR_ACCENT, 2, cv2.LINE_AA)
                cv2.putText(frame, "Press SPACE to begin",
                            (FRAME_WIDTH // 2 - 110, FRAME_HEIGHT // 2 + 30),
                            cv2.FONT_HERSHEY_DUPLEX, 0.5, COLOR_WHITE, 1, cv2.LINE_AA)

            # ── Build info panel ─────────────────────────────────────────────
            display_analysis = analysis if persons else self.last_analysis
            if not display_analysis:
                display_analysis = {"pushup_count": 0, "stage": "WAITING",
                                    "body_straight": False, "body_angle": 0.0}

            panel = self.renderer.build_info_panel(
                display_analysis,
                self.time_left,
                self.exam_active,
                self.exam_done,
                self.final_status
            )

            # ── Composite ────────────────────────────────────────────────────
            combined = np.hstack([frame, panel])
            cv2.imshow(window_name, combined)

            # ── Key handling ─────────────────────────────────────────────────
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                print("[INFO] Quitting.")
                break
            elif key == ord(' ') or key == 32:
                if not self.exam_active and not self.exam_done:
                    self.start_exam()
            elif key == ord('r') or key == ord('R'):
                self.reset_exam()

        # Cleanup
        self.cap.release()
        cv2.destroyAllWindows()
        self._print_history()

    def _print_history(self):
        """Print exam history table to console."""
        rows = self.db.get_all_results()
        if not rows:
            return
        print("\n" + "═" * 62)
        print("  EXAM HISTORY")
        print("═" * 62)
        print(f"  {'ID':>3}  {'Date':<12} {'Time':<10} {'Count':>5}  {'Status':<8} {'Duration':>8}")
        print("─" * 62)
        for row in rows:
            rid, count, status, date, t, dur = row
            print(f"  {rid:>3}  {date:<12} {t:<10} {count:>5}  {status:<8} {dur:>6}s")
        print("═" * 62 + "\n")


# ═══════════════════════════════════════════════════════════════════════════════
#  TKINTER LAUNCHER GUI
# ═══════════════════════════════════════════════════════════════════════════════

class LauncherGUI:
    """
    Simple Tkinter launcher with dark theme.
    Shows instructions and a start button before the main OpenCV window.
    """

    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Push-Up Exam System")
        self.root.configure(bg="#12141E")
        self.root.resizable(False, False)
        self._center(900, 600)
        self._build_ui()

    def _center(self, w, h):
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        x  = (sw - w) // 2
        y  = (sh - h) // 2
        self.root.geometry(f"{w}x{h}+{x}+{y}")

    def _build_ui(self):
        # ── Left panel ────────────────────────────────────────────────────────
        left = tk.Frame(self.root, bg="#12141E", width=420)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=0, pady=0)

        # Accent strip
        tk.Frame(left, bg="#00C8FF", width=4).pack(side=tk.LEFT, fill=tk.Y)

        inner_left = tk.Frame(left, bg="#12141E")
        inner_left.pack(fill=tk.BOTH, expand=True, padx=30, pady=40)

        tk.Label(inner_left, text="AI PUSH-UP", font=("Courier", 28, "bold"),
                 fg="#00C8FF", bg="#12141E").pack(anchor="w")
        tk.Label(inner_left, text="EXAM SYSTEM", font=("Courier", 28, "bold"),
                 fg="#FFFFFF", bg="#12141E").pack(anchor="w")
        tk.Label(inner_left, text="Powered by YOLOv8 Pose + OpenCV",
                 font=("Courier", 10), fg="#5A6090", bg="#12141E").pack(anchor="w", pady=(8, 30))

        # Stats
        stats = [
            ("⏱  Duration",   "2 Minutes"),
            ("🎯  Target",     "20 Push-Ups"),
            ("📐  Form Check", "≥ 160° Body Angle"),
            ("💾  Database",   "SQLite Auto-Save"),
        ]
        for label, value in stats:
            row = tk.Frame(inner_left, bg="#1A1D2E")
            row.pack(fill=tk.X, pady=3, ipady=8, ipadx=10)
            tk.Label(row, text=label, font=("Courier", 10), fg="#8090B0",
                     bg="#1A1D2E", anchor="w", width=20).pack(side=tk.LEFT, padx=8)
            tk.Label(row, text=value, font=("Courier", 10, "bold"), fg="#00C8FF",
                     bg="#1A1D2E").pack(side=tk.RIGHT, padx=8)

        # Start button
        btn = tk.Button(
            inner_left,
            text="▶  LAUNCH EXAM",
            font=("Courier", 13, "bold"),
            fg="#12141E", bg="#00C8FF",
            relief=tk.FLAT,
            cursor="hand2",
            padx=20, pady=12,
            command=self._launch
        )
        btn.pack(pady=30, fill=tk.X)
        btn.bind("<Enter>", lambda e: btn.configure(bg="#00E0FF"))
        btn.bind("<Leave>", lambda e: btn.configure(bg="#00C8FF"))

        tk.Button(inner_left, text="✕  Quit", font=("Courier", 10),
                  fg="#5A6090", bg="#12141E", relief=tk.FLAT,
                  cursor="hand2", command=self.root.destroy).pack()

        # ── Right panel ───────────────────────────────────────────────────────
        right = tk.Frame(self.root, bg="#0E1018", width=480)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        tk.Label(right, text="HOW IT WORKS",
                 font=("Courier", 11, "bold"), fg="#00C8FF", bg="#0E1018"
                 ).pack(pady=(40, 12))

        steps = [
            ("1", "Position yourself for push-ups in\nfront of the webcam."),
            ("2", "Press  [SPACE]  to begin the 2-minute\ncountdown."),
            ("3", "Perform push-ups. Your body must reach\nBOTH the green (UP) and red (DOWN) lines."),
            ("4", "Keep your body straight (≥ 160°).\nBad form push-ups won't be counted."),
            ("5", "Score ≥ 20 = PASS.  Results are saved\nautomatically to the database."),
        ]

        for num, desc in steps:
            f = tk.Frame(right, bg="#0E1018")
            f.pack(fill=tk.X, padx=30, pady=5)
            tk.Label(f, text=num, font=("Courier", 16, "bold"),
                     fg="#00C8FF", bg="#0E1018", width=2).pack(side=tk.LEFT)
            tk.Label(f, text=desc, font=("Courier", 9), fg="#8090B0",
                     bg="#0E1018", justify=tk.LEFT, anchor="w"
                     ).pack(side=tk.LEFT, padx=10)

        # Keyboard shortcuts
        tk.Label(right, text="KEYBOARD SHORTCUTS",
                 font=("Courier", 10, "bold"), fg="#5A6090", bg="#0E1018"
                 ).pack(pady=(30, 8))
        for k, v in [("[SPACE]", "Start exam"), ("[Q]", "Quit"), ("[R]", "Reset")]:
            f = tk.Frame(right, bg="#0E1018")
            f.pack()
            tk.Label(f, text=k, font=("Courier", 10, "bold"), fg="#FFD060",
                     bg="#0E1018", width=9).pack(side=tk.LEFT)
            tk.Label(f, text=v, font=("Courier", 10), fg="#8090B0",
                     bg="#0E1018").pack(side=tk.LEFT)

    def _launch(self):
        self.root.destroy()
        controller = ExamController()
        controller.run()

    def run(self):
        self.root.mainloop()


# ═══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    try:
        gui = LauncherGUI()
        gui.run()
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")
    except Exception as e:
        print(f"[FATAL] {e}")
        raise
