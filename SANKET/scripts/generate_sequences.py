import os
import numpy as np

DATA_DIR = "../data/raw_landmarks"
SEQUENCE_DIR = "../data/sequences"
actions = np.array(['ka', 'kha', 'ga'])  # Must match classes used in data collection
sequence_length = 30

X, y = [], []

label_map = {label: idx for idx, label in enumerate(actions)}

for action in actions:
    for sequence in os.listdir(os.path.join(DATA_DIR, action)):
        window = []
        for frame_num in range(sequence_length):
            frame_path = os.path.join(DATA_DIR, action, sequence, f"{frame_num}.npy")
            res = np.load(frame_path)
            window.append(res)
        X.append(window)
        y.append(label_map[action])

X = np.array(X)
y = np.array(y)

np.save(os.path.join(SEQUENCE_DIR, "X.npy"), X)
np.save(os.path.join(SEQUENCE_DIR, "y.npy"), y)

print(f"Generated sequences: X shape = {X.shape}, y shape = {y.shape}")
