import cv2
import numpy as np
import mediapipe as mp
import onnxruntime as ort
import tkinter as tk
from tkinter import ttk
import win32com.client

# -----------------------------
# Load pre-trained emotion model (ONNX with DirectML GPU)
# -----------------------------
# Use DirectML execution provider for GPU acceleration on Windows
session_options = ort.SessionOptions()
session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

# Try DirectML (GPU), fall back to CPU if unavailable
providers = ['DmlExecutionProvider', 'CPUExecutionProvider']
emotion_session = ort.InferenceSession("emotion_model.onnx", sess_options=session_options, providers=providers)

# Print which provider is being used
print(f"ONNX Runtime using: {emotion_session.get_providers()}")

input_name = emotion_session.get_inputs()[0].name
output_name = emotion_session.get_outputs()[0].name
emotions = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

# -----------------------------
# MediaPipe Face Detection
# -----------------------------
mp_face_detection = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils

face_detection = mp_face_detection.FaceDetection(
    model_selection=0,
    min_detection_confidence=0.6
)

# -----------------------------
# Get camera names (Windows)
# -----------------------------
def get_camera_devices(max_devices=5):
    """
    Returns list of (index, camera_name)
    """
    devices = []
    idx = 0
    while idx < max_devices:
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            try:
                graph = win32com.client.Dispatch("FilterGraph")
                enum = graph.EnumFilters()
                device = enum.Next(1)[0]
                name = device.Name
            except:
                name = f"Camera {idx}"

            devices.append((idx, name))
            cap.release()
        idx += 1

    return devices

# -----------------------------
# GUI camera selector
# -----------------------------
def select_camera():
    devices = get_camera_devices()

    if not devices:
        print("No camera found")
        return None

    root = tk.Tk()
    root.title("Select Webcam")

    cam_names = [name for _, name in devices]
    cam_map = {name: idx for idx, name in devices}

    selected_name = tk.StringVar(master=root, value=cam_names[0])

    ttk.Label(root, text="Select Webcam Device").pack(padx=20, pady=10)

    combo = ttk.Combobox(
        root,
        values=cam_names,
        textvariable=selected_name,
        state="readonly",
        width=45
    )
    combo.pack(padx=20, pady=5)

    def start():
        root.quit()

    ttk.Button(root, text="Start Camera", command=start).pack(pady=15)

    root.mainloop()
    root.destroy()

    return cam_map[selected_name.get()]

# -----------------------------
# Start selected camera
# -----------------------------
cam_index = select_camera()
if cam_index is None:
    exit()

cap = cv2.VideoCapture(cam_index)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# -----------------------------
# Main loop
# -----------------------------
while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("Failed to read from camera")
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_detection.process(rgb_frame)

    if results.detections:
        for detection in results.detections:
            mp_drawing.draw_detection(frame, detection)

            bboxC = detection.location_data.relative_bounding_box
            h, w, _ = frame.shape
            x1 = int(bboxC.xmin * w)
            y1 = int(bboxC.ymin * h)
            x2 = x1 + int(bboxC.width * w)
            y2 = y1 + int(bboxC.height * h)

            face_img = frame[y1:y2, x1:x2]
            if face_img.size == 0:
                continue

            # Preprocess face
            face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
            face_img = cv2.resize(face_img, (64, 64))
            face_img = face_img / 255.0
            face_img = np.expand_dims(face_img, axis=0)
            face_img = np.expand_dims(face_img, axis=-1)

            # Predict emotion (ONNX Runtime GPU inference)
            face_img = face_img.astype(np.float32)
            emotion_pred = emotion_session.run([output_name], {input_name: face_img})[0]
            emotion_label = emotions[np.argmax(emotion_pred)]

            cv2.putText(
                frame,
                emotion_label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
                cv2.LINE_AA
            )

    cv2.imshow("Face + Emotion Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
