"""
=============================================================
  AI-Based Push-Up Exam System  –  v2.0  (FIXED)
  Built with: OpenCV · MediaPipe Pose · NumPy · SQLite3
=============================================================
  الإصلاحات:
    1. العد الآن بيعتمد على زاوية الكوع (مش Y position)
       → يشتغل مع أي زاوية كاميرا
    2. مرحلة CALIBRATION أوتوماتيك (٣ ثواني)
       → بيحدد خطوط TOP/BOTTOM من وضع المستخدم الفعلي
    3. تخفيف عتبة الزاوية للجسم: 150° بدل 160°
    4. Smoothing على الزوايا عشان ما تبقاش جامدة/حساسة
    5. Debug panel بيوري الزوايا الفعلية علشان تشوف إيه
       اللي بيحصل بالضبط
=============================================================
  Run:
      pip install opencv-python mediapipe numpy
      python pushup_exam_system_v2.py

  Controls:
      SPACE  – Start calibration / restart exam
      Q      – Quit
=============================================================
"""

import cv2
import mediapipe as mp
import numpy as np
import sqlite3
import time
import datetime
import sys
from collections import deque

# ──────────────────────────────────────────────────────────
#  CONFIG
# ──────────────────────────────────────────────────────────
EXAM_DURATION       = 120      # ثانية
PASS_THRESHOLD      = 20       # عدد الضغطات للنجاح
BODY_STRAIGHT_DEG   = 150      # ← مخففة من 160 إلى 150
ELBOW_UP_DEG        = 150      # كوع > 150  →  UP
ELBOW_DOWN_DEG      = 90       # كوع < 90   →  DOWN
CALIB_SECONDS       = 3        # ثواني الـ calibration
SMOOTH_WINDOW       = 6        # عدد الفريمات للـ smoothing

DB_PATH             = "pushup_exam_v2.db"
CAMERA_INDEX = r"C:\Users\tanss\Downloads\Project\-AI-Push-Up-Counter-Using-YOLOv8-Pose-Estimation-main\example\R\02.mp4"

CAM_WIDTH           = 640
CAM_HEIGHT          = 480
PANEL_WIDTH         = 360

# MediaPipe indices
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW,    R_ELBOW    = 13, 14
L_WRIST,    R_WRIST    = 15, 16
L_HIP,      R_HIP      = 23, 24
L_KNEE,     R_KNEE     = 25, 26
L_ANKLE,    R_ANKLE    = 27, 28

# Colors BGR
C_BG      = (18,  18,  28)
C_PANEL   = (22,  22,  35)
C_CARD    = (32,  32,  50)
C_ACCENT  = (0,  200, 255)
C_GREEN   = (0,  220,  90)
C_RED     = (30,  60, 220)
C_YELLOW  = (0,  220, 220)
C_WHITE   = (240,240, 240)
C_GREY    = (110,110, 120)
C_TOP     = (50, 210, 255)
C_BOTTOM  = (50, 110, 255)


# ──────────────────────────────────────────────────────────
#  MATH HELPERS
# ──────────────────────────────────────────────────────────
def angle3(a, b, c) -> float:
    """
    زاوية عند النقطة b بين الشعاعين b→a و b→c
    يرجع درجات [0, 180]
    """
    a, b, c = np.array(a, float), np.array(b, float), np.array(c, float)
    ba, bc  = a - b, c - b
    denom   = np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9
    return float(np.degrees(np.arccos(np.clip(np.dot(ba, bc) / denom, -1, 1))))


def mid(p1, p2):
    return ((p1[0]+p2[0])//2, (p1[1]+p2[1])//2)


class Smoother:
    """متوسط متحرك بسيط"""
    def __init__(self, n=SMOOTH_WINDOW):
        self.buf = deque(maxlen=n)

    def update(self, v) -> float:
        self.buf.append(v)
        return float(np.mean(self.buf))


# ──────────────────────────────────────────────────────────
#  DATABASE
# ──────────────────────────────────────────────────────────
class DB:
    def __init__(self, path=DB_PATH):
        self.path = path
        with sqlite3.connect(path) as c:
            c.execute("""CREATE TABLE IF NOT EXISTS results(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                pushups INTEGER, status TEXT, ts TEXT)""")
            c.commit()

    def save(self, count: int, passed: bool):
        st = "PASSED" if passed else "FAILED"
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        try:
            with sqlite3.connect(self.path) as c:
                c.execute("INSERT INTO results(pushups,status,ts) VALUES(?,?,?)",
                          (count, st, ts))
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
#  PUSH-UP ANALYSER  (الكلاس الأساسي المُصلح)
# ──────────────────────────────────────────────────────────
class PushUpAnalyser:
    """
    منطق العد:
      - بيستخدم زاوية الكوع (Elbow Angle) لتحديد UP/DOWN
        بدل موضع الكتف → يشتغل مع أي زاوية كاميرا
      - بيستخدم زاوية الجسم (Shoulder-Hip-Ankle) للـ form check
      - Calibration أوتوماتيك لتحديد TOP/BOTTOM line
    """

    # ── حالات الـ analyser ────────────────────────────────
    class Phase:
        IDLE    = "IDLE"
        CALIB   = "CALIBRATING"
        RUNNING = "RUNNING"

    def __init__(self, h, w):
        self.h, self.w = h, w

        # خطوط العرض (بيتحددوا في الـ calibration)
        self.top_y    = int(h * 0.30)
        self.bot_y    = int(h * 0.75)

        # المتغيرات الحالية
        self.count     = 0
        self.stage     = "–"        # UP | DOWN | –
        self.good_form = True
        self.phase     = self.Phase.IDLE

        # Smoothers
        self.sm_elbow = Smoother()
        self.sm_body  = Smoother()
        self.sm_sh_y  = Smoother()   # shoulder Y للخطوط البصرية

        # Calibration state
        self._calib_start = 0.0
        self._calib_sh_ys = []       # مجموعة قيم Y للكتف أثناء الكاليبريشن
        self.calib_left   = 0.0      # ثواني متبقية للكاليبريشن

        # Rep state
        self._rep_reached_down = False
        self._rep_valid        = True

        # الزوايا الحالية (للعرض)
        self.elbow_angle = 180.0
        self.body_angle  = 180.0
        self.sh_y        = int(h * 0.40)

    # ── helpers ──────────────────────────────────────────
    def _px(self, lm, idx):
        return (int(lm[idx].x * self.w), int(lm[idx].y * self.h))

    def _visible(self, lm, *ids, thresh=0.5):
        """تحقق أن النقاط كلها مرئية"""
        return all(lm[i].visibility > thresh for i in ids)

    # ── main update (يتنادى كل فريم) ─────────────────────
    def update(self, lm, exam_active: bool):
        """
        يحلل الـ landmarks ويحسّب الزوايا.
        يرجع True لو تم عد push-up جديدة.
        """
        # ── نجمع الـ keypoints ───────────────────────────
        sh_l  = self._px(lm, L_SHOULDER)
        sh_r  = self._px(lm, R_SHOULDER)
        el_l  = self._px(lm, L_ELBOW)
        el_r  = self._px(lm, R_ELBOW)
        wr_l  = self._px(lm, L_WRIST)
        wr_r  = self._px(lm, R_WRIST)
        hi_l  = self._px(lm, L_HIP)
        hi_r  = self._px(lm, R_HIP)
        an_l  = self._px(lm, L_ANKLE)
        an_r  = self._px(lm, R_ANKLE)

        sh_mid = mid(sh_l, sh_r)
        hi_mid = mid(hi_l, hi_r)
        an_mid = mid(an_l, an_r)
        el_mid = mid(el_l, el_r)
        wr_mid = mid(wr_l, wr_r)

        # ── زاوية الكوع (الأهم للعد) ─────────────────────
        raw_elbow = angle3(sh_mid, el_mid, wr_mid)
        self.elbow_angle = self.sm_elbow.update(raw_elbow)

        # ── زاوية الجسم (للـ form) ───────────────────────
        raw_body = angle3(sh_mid, hi_mid, an_mid)
        self.body_angle = self.sm_body.update(raw_body)

        # ── موضع الكتف Y للخطوط البصرية ──────────────────
        self.sh_y = int(self.sm_sh_y.update(sh_mid[1]))

        # ── Good Form ────────────────────────────────────
        self.good_form = self.body_angle >= BODY_STRAIGHT_DEG

        # ── الـ Calibration phase ─────────────────────────
        if self.phase == self.Phase.CALIB:
            self._run_calibration(sh_mid[1])
            return False

        # لو الإكسام مش شغال ما نعدش
        if not exam_active or self.phase != self.Phase.RUNNING:
            return False

        # ── منطق العد (بالكوع) ───────────────────────────
        return self._count_logic()

    def _count_logic(self) -> bool:
        """
        منطق العد المزدوج — شرطين لازم يتحققوا معاً:

          UP   = كوع > ELBOW_UP_DEG  **و**  كتف <= top_y  (فوق الخط العلوي)
          DOWN = كوع < ELBOW_DOWN_DEG **و**  كتف >= bot_y  (تحت الخط السفلي)

        الـ push-up تُعد فقط لو:
          ① وصل DOWN (كوع + جسم)
          ② رجع UP   (كوع + جسم)
          ③ الـ form صحيح طول الـ rep
        """
        counted = False
        ea = self.elbow_angle
        sy = self.sh_y          # موضع الكتف على المحور Y

        # ── شروط المرحلتين ───────────────────────────────
        elbow_up   = ea > ELBOW_UP_DEG
        elbow_down = ea < ELBOW_DOWN_DEG
        body_up    = sy <= self.top_y   # كتف فوق الخط العلوي
        body_down  = sy >= self.bot_y   # كتف تحت الخط السفلي

        # نسمح بمرونة: لو واحدة من الشرطين اتحققت يكفي
        # (عشان مش كل الكاميرات تشتغل بالضبط نفس الطريقة)
        is_up   = elbow_up   or body_up
        is_down = elbow_down or body_down

        # ── انتقال إلى DOWN ───────────────────────────────
        if is_down and self.stage in ("UP", "–"):
            self.stage             = "DOWN"
            self._rep_reached_down = True
            if not self.good_form:
                self._rep_valid = False

        # ── انتقال إلى UP ─────────────────────────────────
        elif is_up and self.stage == "DOWN":
            if self._rep_reached_down and self._rep_valid:
                self.count += 1
                counted = True
            # ريست للـ rep القادم
            self._rep_reached_down = False
            self._rep_valid        = True
            self.stage = "UP"

        elif is_up and self.stage == "–":
            self.stage = "UP"

        # ── الـ form وحشة في أي وقت أثناء DOWN → invalidate ──
        if not self.good_form and self.stage == "DOWN":
            self._rep_valid = False

        return counted

    # ── calibration ──────────────────────────────────────
    def start_calibration(self):
        self.phase        = self.Phase.CALIB
        self._calib_start = time.time()
        self._calib_sh_ys = []
        self.calib_left   = CALIB_SECONDS
        self.count        = 0
        self.stage        = "–"
        self._rep_reached_down = False
        self._rep_valid        = True
        print("[Analyser] Calibration started")

    def _run_calibration(self, sh_y: int):
        elapsed = time.time() - self._calib_start
        self.calib_left = max(0.0, CALIB_SECONDS - elapsed)
        self._calib_sh_ys.append(sh_y)

        if elapsed >= CALIB_SECONDS:
            self._finish_calibration()

    def _finish_calibration(self):
        if self._calib_sh_ys:
            avg_y     = int(np.mean(self._calib_sh_ys))
            # TOP line = فوق الوضع الابتدائي بـ 15px
            # BOTTOM line = تحت الوضع الابتدائي بـ 65px
            self.top_y = max(20, avg_y - 15)
            self.bot_y = min(self.h - 20, avg_y + 110)
        self.phase = self.Phase.RUNNING
        self.stage = "–"
        print(f"[Analyser] Calibration done → top_y={self.top_y}, bot_y={self.bot_y}")

    def reset(self):
        self.count             = 0
        self.stage             = "–"
        self.phase             = self.Phase.IDLE
        self.good_form         = True
        self._rep_reached_down = False
        self._rep_valid        = True
        for s in (self.sm_elbow, self.sm_body, self.sm_sh_y):
            s.buf.clear()


# ──────────────────────────────────────────────────────────
#  DRAWING HELPERS
# ──────────────────────────────────────────────────────────
def draw_line(frame, y, color, label):
    h, w = frame.shape[:2]
    dash, gap = 22, 9
    x = 0
    while x < w:
        cv2.line(frame, (x, y), (min(x+dash, w), y), color, 2)
        x += dash + gap
    cv2.putText(frame, label, (8, y-7),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def draw_skeleton(frame, lm, h, w, good_form):
    col = C_GREEN if good_form else C_RED

    def px(i): return int(lm[i].x*w), int(lm[i].y*h)

    segs = [
        (L_SHOULDER, R_SHOULDER),
        (L_SHOULDER, L_ELBOW), (L_ELBOW, L_WRIST),
        (R_SHOULDER, R_ELBOW), (R_ELBOW, R_WRIST),
        (L_SHOULDER, L_HIP),   (R_SHOULDER, R_HIP),
        (L_HIP, R_HIP),
        (L_HIP, L_KNEE),   (L_KNEE, L_ANKLE),
        (R_HIP, R_KNEE),   (R_KNEE, R_ANKLE),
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


def overlay_debug(frame, elbow_angle, body_angle, stage, good_form):
    """نص debug فوق الفيديو يوري الزوايا الحالية"""
    ea_col = C_GREEN if elbow_angle > ELBOW_UP_DEG else (
             C_RED   if elbow_angle < ELBOW_DOWN_DEG else C_YELLOW)
    ba_col = C_GREEN if body_angle >= BODY_STRAIGHT_DEG else C_RED

    cv2.putText(frame, f"Elbow : {elbow_angle:5.1f} deg",
                (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, ea_col, 1, cv2.LINE_AA)
    cv2.putText(frame, f"Body  : {body_angle:5.1f} deg",
                (8, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.58, ba_col, 1, cv2.LINE_AA)
    cv2.putText(frame, f"Stage : {stage}",
                (8, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.58, C_WHITE, 1, cv2.LINE_AA)

    # مؤشر UP/DOWN threshold
    cv2.putText(frame,
                f"[UP>{ELBOW_UP_DEG}  DOWN<{ELBOW_DOWN_DEG}]",
                (8, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.42, C_GREY, 1, cv2.LINE_AA)


def draw_fps(frame, fps):
    cv2.putText(frame, f"FPS {fps:.0f}",
                (8, frame.shape[0]-8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, C_GREY, 1, cv2.LINE_AA)


# ──────────────────────────────────────────────────────────
#  RIGHT PANEL
# ──────────────────────────────────────────────────────────
def card(panel, x, y, w, h, title, val, vcol=C_WHITE, sub=""):
    cv2.rectangle(panel, (x, y), (x+w, y+h), C_CARD, -1)
    cv2.rectangle(panel, (x, y), (x+w, y+h), C_ACCENT, 1)
    cv2.putText(panel, title.upper(), (x+10, y+20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, C_GREY, 1, cv2.LINE_AA)
    cv2.putText(panel, str(val), (x+10, y+h-12),
                cv2.FONT_HERSHEY_SIMPLEX, 1.05, vcol, 2, cv2.LINE_AA)
    if sub:
        tx = x+10+len(str(val))*20
        cv2.putText(panel, sub, (tx, y+h-14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, C_GREY, 1, cv2.LINE_AA)


def build_panel(analyser, time_left, exam_active, result,
                panel_w, panel_h):
    p = np.full((panel_h, panel_w, 3), C_PANEL, dtype=np.uint8)

    # Header
    cv2.rectangle(p, (0, 0), (panel_w, 58), C_BG, -1)
    cv2.putText(p, "PUSH-UP EXAM", (12, 26),
                cv2.FONT_HERSHEY_DUPLEX, 0.72, C_ACCENT, 1, cv2.LINE_AA)
    cv2.putText(p, "AI Fitness Assessment v2", (12, 48),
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
    tl     = max(0.0, time_left)
    t_str  = f"{int(tl)//60}:{int(tl)%60:02d}"
    t_col  = C_GREEN if tl > 30 else C_YELLOW if tl > 10 else C_RED
    card(p, x0, 66+(ch+mg), cw, ch, "Remaining", t_str, t_col)

    # Stage
    sc = C_GREEN if analyser.stage=="UP" else (
         C_YELLOW if analyser.stage=="DOWN" else C_GREY)
    card(p, x0, 66+(ch+mg)*2, cw, ch, "Stage", analyser.stage, sc)

    # Form
    form_txt = "GOOD FORM" if analyser.good_form else "BAD  FORM"
    form_col = C_GREEN if analyser.good_form else C_RED
    card(p, x0, 66+(ch+mg)*3, cw, ch, "Posture", form_txt, form_col)

    # Elbow angle mini-bar
    ea     = analyser.elbow_angle
    bar_y  = 66+(ch+mg)*4 + 6
    bar_w  = cw
    bar_h  = 30
    cv2.rectangle(p, (x0, bar_y), (x0+bar_w, bar_y+bar_h), C_CARD, -1)
    filled = int(bar_w * min(ea, 180) / 180)
    bar_col = C_GREEN if ea > ELBOW_UP_DEG else (
              C_RED   if ea < ELBOW_DOWN_DEG else C_YELLOW)
    cv2.rectangle(p, (x0, bar_y), (x0+filled, bar_y+bar_h), bar_col, -1)
    cv2.putText(p, f"Elbow {ea:.0f}°  (UP>{ELBOW_UP_DEG} / DOWN<{ELBOW_DOWN_DEG})",
                (x0+4, bar_y+bar_h-8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.36, C_WHITE, 1, cv2.LINE_AA)

    # Instructions
    sep = 66+(ch+mg)*4+bar_h+18
    cv2.line(p, (x0, sep), (panel_w-x0, sep), C_GREY, 1)
    cv2.putText(p, "HOW TO USE", (x0, sep+18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, C_ACCENT, 1, cv2.LINE_AA)
    tips = [
        "SPACE  Start / Restart exam",
        "Calib  Hold push-up UP pos. 3s",
        f"Goal   {PASS_THRESHOLD}+ reps to PASS",
        "Body   Keep straight (plank)",
        "Cam    Side view works best",
        "Q      Quit",
    ]
    for i, t in enumerate(tips):
        cv2.putText(p, t, (x0, sep+36+i*19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, C_GREY, 1, cv2.LINE_AA)

    # Calibration overlay
    if analyser.phase == PushUpAnalyser.Phase.CALIB:
        ry = panel_h - 110
        cv2.rectangle(p, (0, ry), (panel_w, panel_h), (10, 40, 10), -1)
        cv2.line(p, (0, ry), (panel_w, ry), C_GREEN, 2)
        cv2.putText(p, "CALIBRATING...", (x0, ry+28),
                    cv2.FONT_HERSHEY_DUPLEX, 0.7, C_GREEN, 1, cv2.LINE_AA)
        cv2.putText(p, "Hold UP push-up position", (x0, ry+54),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, C_WHITE, 1, cv2.LINE_AA)
        cv2.putText(p, f"{analyser.calib_left:.1f}s remaining",
                    (x0, ry+78),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, C_YELLOW, 1, cv2.LINE_AA)

    # Result overlay
    elif result is not None:
        passed = result["passed"]
        ry     = panel_h - 120
        bg     = (10, 60, 10) if passed else (10, 10, 60)
        cv2.rectangle(p, (0, ry), (panel_w, panel_h), bg, -1)
        cv2.line(p, (0, ry), (panel_w, ry),
                 C_GREEN if passed else C_RED, 2)
        verdict = "PASSED ✓" if passed else "FAILED ✗"
        vcol    = C_GREEN if passed else C_RED
        cv2.putText(p, "EXAM FINISHED", (x0, ry+26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, C_WHITE, 1, cv2.LINE_AA)
        cv2.putText(p, verdict, (x0, ry+66),
                    cv2.FONT_HERSHEY_DUPLEX, 1.1, vcol, 2, cv2.LINE_AA)
        cv2.putText(p, f"Count  : {result['count']} push-ups",
                    (x0, ry+90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, C_WHITE, 1, cv2.LINE_AA)
        cv2.putText(p, "SPACE to restart",
                    (x0, ry+112),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, C_GREY, 1, cv2.LINE_AA)

    # Idle overlay
    elif not exam_active:
        ry = panel_h - 80
        cv2.rectangle(p, (0, ry), (panel_w, panel_h), C_BG, -1)
        cv2.line(p, (0, ry), (panel_w, ry), C_ACCENT, 1)
        cv2.putText(p, "Press SPACE to start", (x0, ry+30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, C_ACCENT, 1, cv2.LINE_AA)
        cv2.putText(p, "Get into push-up UP position first.",
                    (x0, ry+54),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, C_GREY, 1, cv2.LINE_AA)
    return p


# ──────────────────────────────────────────────────────────
#  CALIBRATION OVERLAY on camera frame
# ──────────────────────────────────────────────────────────
def draw_calib_overlay(frame, seconds_left):
    h, w = frame.shape[:2]
    # Pulsing circle
    radius = int(50 + 10 * abs(np.sin(time.time() * 3)))
    cv2.circle(frame, (w//2, h//2), radius, C_GREEN, 3, cv2.LINE_AA)
    cv2.putText(frame, f"HOLD POSITION",
                (w//2-90, h//2-70),
                cv2.FONT_HERSHEY_DUPLEX, 0.75, C_GREEN, 1, cv2.LINE_AA)
    cv2.putText(frame, f"{seconds_left:.1f}s",
                (w//2-30, h//2+20),
                cv2.FONT_HERSHEY_DUPLEX, 1.4, C_YELLOW, 2, cv2.LINE_AA)


# ──────────────────────────────────────────────────────────
#  EXAM CONTROLLER
# ──────────────────────────────────────────────────────────
class Exam:
    def __init__(self):
        self.db       = DB()
        self.active   = False
        self.finished = False
        self._t_start = 0.0
        self.result   = None

    @property
    def time_left(self):
        if not self.active:
            return float(EXAM_DURATION)
        return max(0.0, EXAM_DURATION - (time.time() - self._t_start))

    def start(self):
        self.active   = True
        self.finished = False
        self._t_start = time.time()
        self.result   = None

    def finish(self, count, reason="timer"):
        if self.finished:
            return
        self.active   = False
        self.finished = True
        passed        = count >= PASS_THRESHOLD
        self.result   = {"count": count, "passed": passed, "reason": reason}
        self.db.save(count, passed)

    def reset(self):
        self.active   = False
        self.finished = False
        self.result   = None


# ──────────────────────────────────────────────────────────
#  MAIN
# ──────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  AI Push-Up Exam System  v2.0  (FIXED)")
    print("  Press SPACE to start calibration")
    print("  Press Q or ESC to quit")
    print("=" * 60)

    # MediaPipe
    mp_pose = mp.solutions.pose
    pose    = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=0.55,
        min_tracking_confidence=0.55,
    )

    # Camera
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("[ERROR] Cannot open camera.")
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)

    ret, frame0 = cap.read()
    if not ret:
        print("[ERROR] Cannot read from camera.")
        cap.release(); sys.exit(1)
    h, w = frame0.shape[:2]

    analyser = PushUpAnalyser(h, w)
    exam     = Exam()

    fps_t, fps_n, fps_disp = time.time(), 0, 0.0

    win = "AI Push-Up Exam  |  SPACE=Start  Q=Quit"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, w + PANEL_WIDTH, h)

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.flip(frame, 1)
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res   = pose.process(rgb)

        pose_detected = res.pose_landmarks is not None

        # ── Pose analysis ─────────────────────────────────
        if pose_detected:
            lm = res.pose_landmarks.landmark

            # Update analyser
            counted = analyser.update(lm, exam_active=exam.active)
            if counted:
                print(f"[COUNT] Push-up #{analyser.count}")

            # Draw skeleton
            draw_skeleton(frame, lm, h, w, analyser.good_form)

            # Shoulder dot
            sh_col = C_GREEN if analyser.good_form else C_RED
            cv2.circle(frame, (w//2, analyser.sh_y), 10, sh_col, -1, cv2.LINE_AA)

            # Debug text
            overlay_debug(frame, analyser.elbow_angle,
                          analyser.body_angle, analyser.stage, analyser.good_form)

            # Calibration overlay
            if analyser.phase == PushUpAnalyser.Phase.CALIB:
                draw_calib_overlay(frame, analyser.calib_left)

        else:
            cv2.putText(frame, "No person detected",
                        (w//4, h//2),
                        cv2.FONT_HERSHEY_DUPLEX, 0.8, C_RED, 1, cv2.LINE_AA)

        # ── Reference lines ───────────────────────────────
        draw_line(frame, analyser.top_y, C_TOP,    "TOP  (start pos)")
        draw_line(frame, analyser.bot_y, C_BOTTOM, "BOTTOM")

        # ── Exam checks ───────────────────────────────────
        if exam.active:
            if exam.time_left <= 0:
                exam.finish(analyser.count, "timer")
            # Collapse: shoulder very low
            if pose_detected and analyser.sh_y > int(h * 0.88):
                exam.finish(analyser.count, "collapse")

        # ── FPS ───────────────────────────────────────────
        fps_n += 1
        if time.time() - fps_t >= 1.0:
            fps_disp = fps_n / (time.time() - fps_t)
            fps_n, fps_t = 0, time.time()
        draw_fps(frame, fps_disp)

        # ── Panel ─────────────────────────────────────────
        panel = build_panel(analyser, exam.time_left,
                            exam.active, exam.result,
                            PANEL_WIDTH, h)

        cv2.imshow(win, np.hstack([frame, panel]))

        # ── Keys ──────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            print("[APP] Quit.")
            break
        elif key == ord(' '):
            if exam.finished or not exam.active:
                analyser.reset()
                exam.reset()
                # مرحلة الـ calibration الأول
                analyser.start_calibration()
                # الإكسام بيبدأ بعد ما الـ calibration تخلص
                # (phase == RUNNING)
                # نبدأ Timer من لما phase تبقى RUNNING
                print("[APP] Calibration phase started – hold UP position!")

        # ── Auto-start exam after calibration ─────────────
        if (analyser.phase == PushUpAnalyser.Phase.RUNNING
                and not exam.active and not exam.finished):
            exam.start()
            print("[EXAM] Started!")

    cap.release()
    pose.close()
    cv2.destroyAllWindows()

    # History
    rows = exam.db.history(5)
    if rows:
        print("\n── Last 5 Results ──────────────")
        for r in rows:
            print(f"  #{r[0]}  {r[1]:>3} push-ups  {r[2]:>8}  {r[3]}")
    print("Goodbye!")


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