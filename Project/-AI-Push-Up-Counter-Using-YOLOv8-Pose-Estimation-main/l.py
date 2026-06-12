# ============================================================
# AI Push-Up Exam System - Modern GUI Version
# Built with:
#   OpenCV + YOLOv8 Pose + Tkinter + SQLite3 + PIL
# ============================================================

import cv2
import sqlite3
import numpy as np
from ultralytics import YOLO
from datetime import datetime
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import math

# ============================================================
# DATABASE
# ============================================================

conn = sqlite3.connect("pushup_exam.db")
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    pushup_count INTEGER,
    status TEXT,
    exam_date TEXT
)
""")

conn.commit()

# ============================================================
# LOAD YOLO MODEL
# ============================================================

model = YOLO("yolov8n-pose.pt")

# ============================================================
# GLOBAL VARIABLES
# ============================================================

counter = 0
stage = "up"
status_text = "WAITING"
camera_running = True

# ============================================================
# ANGLE FUNCTION
# ============================================================

def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    ba = a - b
    bc = c - b

    cosine = np.dot(ba, bc) / (
        np.linalg.norm(ba) * np.linalg.norm(bc)
    )

    angle = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
    return angle

# ============================================================
# SAVE RESULT TO DATABASE
# ============================================================

def save_result(count):

    status = "PASSED" if count >= 20 else "FAILED"

    date_now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    cursor.execute("""
    INSERT INTO results (pushup_count, status, exam_date)
    VALUES (?, ?, ?)
    """, (count, status, date_now))

    conn.commit()

# ============================================================
# RESET EXAM
# ============================================================

def reset_exam():
    global counter, stage, status_text

    counter = 0
    stage = "up"
    status_text = "WAITING"

# ============================================================
# TKINTER UI
# ============================================================

root = tk.Tk()
root.title("AI Push-Up Exam System")
root.geometry("1400x750")
root.configure(bg="#0f172a")

# ============================================================
# MAIN FRAME
# ============================================================

main_frame = tk.Frame(root, bg="#0f172a")
main_frame.pack(fill="both", expand=True)

# ============================================================
# LEFT SIDE - CAMERA
# ============================================================

left_frame = tk.Frame(main_frame, bg="black")
left_frame.pack(side="left", fill="both", expand=True)

camera_label = tk.Label(left_frame, bg="black")
camera_label.pack(fill="both", expand=True)

# ============================================================
# RIGHT SIDE - INFO PANEL
# ============================================================

right_frame = tk.Frame(main_frame, bg="#111827", width=350)
right_frame.pack(side="right", fill="y")

title_label = tk.Label(
    right_frame,
    text="Push-Up Exam",
    font=("Arial", 24, "bold"),
    fg="white",
    bg="#111827"
)
title_label.pack(pady=25)

# ============================================================
# COUNTER CARD
# ============================================================

counter_frame = tk.Frame(
    right_frame,
    bg="#1e293b",
    bd=0
)
counter_frame.pack(padx=20, pady=20, fill="x")

counter_title = tk.Label(
    counter_frame,
    text="Push-Up Count",
    font=("Arial", 18),
    fg="#cbd5e1",
    bg="#1e293b"
)
counter_title.pack(pady=(20, 10))

counter_label = tk.Label(
    counter_frame,
    text="0",
    font=("Arial", 48, "bold"),
    fg="#22c55e",
    bg="#1e293b"
)
counter_label.pack(pady=(0, 20))

# ============================================================
# STATUS CARD
# ============================================================

status_frame = tk.Frame(
    right_frame,
    bg="#1e293b",
    bd=0
)
status_frame.pack(padx=20, pady=20, fill="x")

status_title = tk.Label(
    status_frame,
    text="Exam Status",
    font=("Arial", 18),
    fg="#cbd5e1",
    bg="#1e293b"
)
status_title.pack(pady=(20, 10))

status_label = tk.Label(
    status_frame,
    text="WAITING",
    font=("Arial", 30, "bold"),
    fg="#facc15",
    bg="#1e293b"
)
status_label.pack(pady=(0, 20))

# ============================================================
# INSTRUCTIONS
# ============================================================

instructions = tk.Label(
    right_frame,
    text="""
Instructions:
• Do at least 20 push-ups
• Keep body straight
• Press Q to finish
• Press R to reset
""",
    justify="left",
    font=("Arial", 14),
    fg="#e2e8f0",
    bg="#111827"
)

instructions.pack(padx=20, pady=20)

# ============================================================
# BUTTONS
# ============================================================

button_frame = tk.Frame(right_frame, bg="#111827")
button_frame.pack(pady=20)

reset_button = tk.Button(
    button_frame,
    text="Reset",
    font=("Arial", 14, "bold"),
    bg="#2563eb",
    fg="white",
    width=12,
    height=2,
    bd=0,
    command=reset_exam
)
reset_button.grid(row=0, column=0, padx=10)

# ============================================================
# CAMERA
# ============================================================

cap = cv2.VideoCapture(0)

# ============================================================
# UPDATE FRAME FUNCTION
# ============================================================

def update_frame():

    global counter, stage, status_text

    ret, frame = cap.read()

    if not ret:
        root.after(10, update_frame)
        return

    frame = cv2.resize(frame, (950, 720))

    # ========================================================
    # YOLO POSE DETECTION
    # ========================================================

    results = model.predict(frame, verbose=False)

    try:

        keypoints = results[0].keypoints.xy[0].cpu().numpy()

        # LEFT SIDE
        shoulder = keypoints[5]
        elbow = keypoints[7]
        wrist = keypoints[9]

        # ====================================================
        # DRAW POINTS
        # ====================================================

        for pt in [shoulder, elbow, wrist]:

            cv2.circle(
                frame,
                (int(pt[0]), int(pt[1])),
                8,
                (0, 255, 0),
                -1
            )

        cv2.line(
            frame,
            (int(shoulder[0]), int(shoulder[1])),
            (int(elbow[0]), int(elbow[1])),
            (255, 255, 255),
            4
        )

        cv2.line(
            frame,
            (int(elbow[0]), int(elbow[1])),
            (int(wrist[0]), int(wrist[1])),
            (255, 255, 255),
            4
        )

        # ====================================================
        # CALCULATE ANGLE
        # ====================================================

        angle = calculate_angle(
            shoulder,
            elbow,
            wrist
        )

        # ====================================================
        # DISPLAY ANGLE
        # ====================================================

        cv2.putText(
            frame,
            f"{int(angle)} deg",
            (int(elbow[0]), int(elbow[1]) - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

        # ====================================================
        # PUSH-UP LOGIC
        # ====================================================

        if angle < 90 and stage == "up":
            stage = "down"

        if angle > 150 and stage == "down":
            counter += 1
            stage = "up"

        # ====================================================
        # STATUS
        # ====================================================

        if counter >= 20:
            status_text = "PASSED"
            status_color = "#22c55e"
        else:
            status_text = "FAILED"
            status_color = "#ef4444"

        # ====================================================
        # UPDATE UI
        # ====================================================

        counter_label.config(text=str(counter))
        status_label.config(
            text=status_text,
            fg=status_color
        )

        # ====================================================
        # OVERLAY
        # ====================================================

        cv2.rectangle(frame, (0, 0), (280, 110), (15, 23, 42), -1)

        cv2.putText(
            frame,
            f"Count: {counter}",
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            3
        )

        cv2.putText(
            frame,
            f"Status: {status_text}",
            (20, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0) if status_text == "PASSED" else (0, 0, 255),
            2
        )

    except:
        pass

    # ========================================================
    # CONVERT IMAGE FOR TKINTER
    # ========================================================

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    img = Image.fromarray(frame_rgb)

    imgtk = ImageTk.PhotoImage(image=img)

    camera_label.imgtk = imgtk
    camera_label.configure(image=imgtk)

    root.after(10, update_frame)

# ============================================================
# KEYBOARD EVENTS
# ============================================================

def on_key_press(event):

    global camera_running

    if event.keysym.lower() == "q":

        save_result(counter)

        print("Result Saved Successfully")

    elif event.keysym.lower() == "r":

        reset_exam()

root.bind("<Key>", on_key_press)

# ============================================================
# START
# ============================================================

update_frame()

root.mainloop()

# ============================================================
# RELEASE
# ============================================================

cap.release()
cv2.destroyAllWindows()
conn.close()