import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

SEQUENCE_DIR = "../data/sequences"
MODEL_PATH = "../models/lstm_model.h5"

X = np.load(f"{SEQUENCE_DIR}/X.npy")
y = np.load(f"{SEQUENCE_DIR}/y.npy")

from tensorflow.keras.utils import to_categorical
y = to_categorical(y).astype(int)

model = Sequential()
model.add(LSTM(64, return_sequences=True, activation='relu', input_shape=(30, 63)))
model.add(LSTM(128, return_sequences=False, activation='relu'))
model.add(Dense(64, activation='relu'))
model.add(Dense(y.shape[1], activation='softmax'))

model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['accuracy'])

callbacks = [
    EarlyStopping(patience=10, restore_best_weights=True),
    ModelCheckpoint(MODEL_PATH, save_best_only=True)
]

model.fit(X, y, epochs=50, validation_split=0.2, callbacks=callbacks)
print(f"Model saved to {MODEL_PATH}")
