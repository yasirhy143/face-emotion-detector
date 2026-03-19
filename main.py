import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam

# -----------------------------
# 1️⃣ Load Pre-trained Model
# -----------------------------
model = load_model("model.hdf5", compile=False)

# Optional compile
model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# -----------------------------
# 2️⃣ Define Emotion Labels
# -----------------------------
emotion_labels = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

# -----------------------------
# 3️⃣ Load Face Detector
# -----------------------------
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# -----------------------------
# 4️⃣ Start Webcam
# -----------------------------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam")
    exit()

# -----------------------------
# 5️⃣ Real-Time Detection Loop
# -----------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Improved face detection
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)

    # Debug: print number of faces
    print("Faces detected:", len(faces))

    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]

        try:
            # Resize to match model input
            roi_gray = cv2.resize(roi_gray, (64, 64))
        except:
            continue

        roi = roi_gray / 255.0
        roi = np.reshape(roi, (1, 64, 64, 1))

        # Predict emotion
        prediction = model.predict(roi, verbose=0)
        label = emotion_labels[np.argmax(prediction)]

        # Draw rectangle and label
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, label, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    # Show frame
    cv2.imshow("Real-Time Face Emotion Detector", frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# -----------------------------
# 6️⃣ Release Resources
# -----------------------------
cap.release()
cv2.destroyAllWindows()