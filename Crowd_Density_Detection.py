import tkinter as tk
from tkinter import Label, Button, filedialog
import cv2
from PIL import Image, ImageTk
from ultralytics import YOLO
import numpy as np

model = YOLO('yolov8n.pt') 

def process_frame(frame):
    results = model(frame)
    detections = results[0].boxes
    person_detections = [box for box in detections if int(box.cls) == 0]
    crowd_count = len(person_detections)

    for detection in person_detections:
        x1, y1, x2, y2 = map(int, detection.xyxy[0])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    cv2.putText(
        frame,
        f"Crowd Density: {crowd_count}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 0, 0),
        2,
    )
    return frame, crowd_count

class CrowdDensityApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Real-Time Crowd Density Estimation")

        self.video_source = None
        self.cap = None
        self.running = False
        self.is_video_file = False

        self.label = Label(root, text="Real-Time Crowd Density Estimation", font=("Arial", 16))
        self.label.pack()

        self.canvas = tk.Canvas(root, width=800, height=600)
        self.canvas.pack()

        self.start_button = Button(root, text="Start Camera", command=self.start_video)
        self.start_button.pack(side="left", padx=20, pady=10)

        self.stop_button = Button(root, text="Stop", command=self.stop_video)
        self.stop_button.pack(side="left", padx=20, pady=10)

        self.select_video_button = Button(root, text="Select Video", command=self.select_video)
        self.select_video_button.pack(side="left", padx=20, pady=10)

    def start_video(self):
        # If a video file was selected, open the webcam; otherwise, start the camera.
        if self.is_video_file:
            print(f"Video file {self.video_source} is selected. Use 'Stop' to stop playback.")
            self.cap = cv2.VideoCapture(self.video_source)
        else:
            self.cap = cv2.VideoCapture(0)  # Use webcam (0 is default webcam index)
        
        if not self.cap.isOpened():
            print("Error: Could not open video source.")
            return
        
        self.running = True
        self.update_frame()

    def stop_video(self):
        self.running = False
        if self.cap:
            self.cap.release()
        self.canvas.delete("all")

    def select_video(self):
        self.is_video_file = True
        self.video_source = filedialog.askopenfilename(
            title="Select Video File",
            filetypes=(("MP4 files", "*.mp4"), ("All files", "*.*")),
        )
        if self.video_source:
            print(f"Selected video: {self.video_source}")
            self.start_video()

    def update_frame(self):
        if not self.running:
            return
        
        ret, frame = self.cap.read()
        if ret:
            frame, count = process_frame(frame)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame)
            imgtk = ImageTk.PhotoImage(image=img)

            self.canvas.create_image(0, 0, anchor="nw", image=imgtk)
            self.root.imgtk = imgtk

        self.root.after(10, self.update_frame)

root = tk.Tk()
app = CrowdDensityApp(root)
root.mainloop()
