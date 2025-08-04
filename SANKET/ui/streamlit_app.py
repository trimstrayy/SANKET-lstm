import streamlit as st
import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model

# Setup
MODEL_PATH = "../models/lstm_model.h5"
actions = np.array(['ka', 'kha', 'ga'])  # Update with your gesture labels
sequence = []
sequence_length = 30
model = load_model(MODEL_PATH)

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

st.set_page_config(page_title="SANKET", layout="centered")
st.title("🤟 SANKET - Nepali Sign Language Recognizer")
run = st.button("Start Webcam")

FRAME_WINDOW = st.image([])

if run:
    cap = cv2.VideoCapture(0)
    with mp_hands.Hands(min_detection_confidence=0.5, min_tracking_confidence=0.5) as hands:
        while True:
            ret, frame = cap.read()
            if not ret:
                st.write("Failed to grab frame.")
                break

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(image)
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                    keypoints = []
                    for lm in hand_landmarks.landmark:
                        keypoints.extend([lm.x, lm.y, lm.z])
                    sequence.append(keypoints)
                    sequence = sequence[-sequence_length:]

                    if len(sequence) == sequence_length:
                        prediction = model.predict(np.expand_dims(sequence, axis=0))[0]
                        predicted_class = actions[np.argmax(prediction)]
                        confidence = np.max(prediction)

                        if confidence > 0.8:
                            cv2.putText(image, f'{predicted_class}', (10, 30),
                                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            FRAME_WINDOW.image(image, channels="BGR")

            if cv2.waitKey(10) & 0xFF == ord('q'):
                break

    cap.release()
