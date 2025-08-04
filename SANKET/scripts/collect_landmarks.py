import cv2
import numpy as np
import os
import mediapipe as mp
from time import time, sleep

# ========== Configuration ==========
import pathlib
DATA_DIR = str(pathlib.Path(__file__).parent.parent / "data" / "raw_landmarks")
actions = ['क', 'ख', 'ग', 'घ', 'ङ', 'च', 'छ', 'ज', 'झ', 'ञ', 'ट', 'ठ', 'ड', 'ढ', 'ण', 'त', 'थ', 'द', 'ध', 'न', 'प', 'फ', 'ब', 'भ', 'म', 'य', 'र', 'ल', 'व', 'श', 'ष', 'स', 'ह', 'क्ष', 'त्र', 'ज्ञ']  # Devanagari class labels
sequence_length = 30

# ========== MediaPipe Setup ==========
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils


# ========== Webcam ===========
cap = cv2.VideoCapture(0)
# Track which action to collect next using a progress file
progress_file = str(pathlib.Path(__file__).parent / "collect_progress.txt")
if os.path.exists(progress_file):
    with open(progress_file, "r", encoding="utf-8") as f:
        current_action_index = int(f.read().strip())
else:
    current_action_index = 0
is_capturing = False
current_sequence = []

# ========== Main Loop ==========
with mp_hands.Hands(min_detection_confidence=0.5, min_tracking_confidence=0.5) as hands:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(image)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        height, width, _ = image.shape

        # Draw top status bar
        cv2.rectangle(image, (0, 0), (width, 60), (0, 0, 0), -1)
        cv2.putText(image, f"Class: {actions[current_action_index]}  |  Press 'C' to capture  |  'Q' to quit",
                    (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                # Extract keypoints
                keypoints = []
                for lm in hand_landmarks.landmark:
                    keypoints.extend([lm.x, lm.y, lm.z])

                if is_capturing:
                    current_sequence.append(keypoints)


        key = cv2.waitKey(10) & 0xFF

        # If 'c' is pressed, start auto-capturing all sequences for the current action only
        if key == ord('c') and not is_capturing:
            action = actions[current_action_index]
            print(f"⏺️ Auto-capturing all sequences for {action}")
            for seq_num in range(30):
                current_sequence = []
                frames_captured = 0
                while frames_captured < sequence_length:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = hands.process(image)
                    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                    # Draw landmarks during auto-capture
                    if results.multi_hand_landmarks:
                        for hand_landmarks in results.multi_hand_landmarks:
                            mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                            keypoints = []
                            for lm in hand_landmarks.landmark:
                                keypoints.extend([lm.x, lm.y, lm.z])
                            current_sequence.append(keypoints)
                            frames_captured += 1
                    cv2.rectangle(image, (0, 0), (image.shape[1], 60), (0, 0, 0), -1)
                    cv2.putText(image, f"Class: {action} | Sequence: {seq_num+1}/30 | Frame: {frames_captured+1}/30", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                    cv2.imshow('SANKET - Landmark Collector', image)
                    if cv2.waitKey(10) & 0xFF == ord('q'):
                        cap.release()
                        cv2.destroyAllWindows()
                        exit()
                save_path = os.path.join(DATA_DIR, action, str(seq_num))
                os.makedirs(save_path, exist_ok=True)
                for i, frame_data in enumerate(current_sequence):
                    np.save(os.path.join(save_path, f"{i}.npy"), np.array(frame_data))
                print(f"✅ Saved sequence: {action} / {seq_num}")
            # Update progress file for next run
            current_action_index += 1
            with open(progress_file, "w", encoding="utf-8") as f:
                f.write(str(current_action_index))
            print(f"➡️ Finished {action}. Next run will collect for: {actions[current_action_index] if current_action_index < len(actions) else 'All done!'}")
            break

        # Press 'q' to quit
        if key == ord('q'):
            break

        cv2.imshow('SANKET - Landmark Collector', image)

# Cleanup
cap.release()
cv2.destroyAllWindows()
