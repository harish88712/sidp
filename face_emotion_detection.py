import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model

# -----------------------------
# Load pre-trained emotion model
# -----------------------------
# Make sure 'emotion_model.h5' is in the same folder
emotion_model = load_model("emotion_model.h5", compile=False)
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
# Start webcam
# -----------------------------
cap = cv2.VideoCapture(0)

# Optional: lower resolution for faster detection
cap.set(3, 640)  # width
cap.set(4, 480)  # height

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("Failed to read from camera")
        break

    # Convert BGR → RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_detection.process(rgb_frame)

    if results.detections:
        for detection in results.detections:
            # Draw bounding box
            mp_drawing.draw_detection(frame, detection)

            # Get bounding box coordinates
            bboxC = detection.location_data.relative_bounding_box
            h, w, _ = frame.shape
            x1 = int(bboxC.xmin * w)
            y1 = int(bboxC.ymin * h)
            x2 = x1 + int(bboxC.width * w)
            y2 = y1 + int(bboxC.height * h)

            # Crop face
            face_img = frame[y1:y2, x1:x2]
            if face_img.size == 0:
                continue

            # -----------------------------
            # Preprocess for CNN (64x64 grayscale)
            # -----------------------------
            face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
            face_img = cv2.resize(face_img, (64, 64))  # <-- match model input
            face_img = face_img / 255.0
            face_img = np.expand_dims(face_img, axis=0)  # batch
            face_img = np.expand_dims(face_img, axis=-1) # channels

            # -----------------------------
            # Predict emotion
            # -----------------------------
            emotion_pred = emotion_model.predict(face_img, verbose=0)
            emotion_label = emotions[np.argmax(emotion_pred)]

            # Draw emotion label above bounding box
            cv2.putText(frame, emotion_label, (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2, cv2.LINE_AA)

    # Show video
    cv2.imshow("Face + Emotion Detection", frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
