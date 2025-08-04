
# SANKET: Nepali Sign Language Recognition System

SANKET is a deep learning-based system for recognizing Nepali sign language gestures and translating them into Nepali alphabets. It uses computer vision and LSTM neural networks to process hand landmarks and predict sign language symbols in real time.

## Project Structure

```
SANKET/
├── data/
│   ├── raw_landmarks/         # Raw hand landmark data collected from webcam
│   ├── sequences/             # Training sequences and labels (X.npy, y.npy)
├── models/
│   └── lstm_model.h5          # Trained LSTM model
├── scripts/
│   ├── collect_landmarks.py   # Collects hand landmark data for each sign
│   ├── generate_sequences.py  # Converts raw landmarks to training sequences
│   ├── train_model.py         # Trains the LSTM model
│   └── predict_live.py        # Runs live sign prediction using webcam
├── ui/
│   └── streamlit_app.py       # Streamlit web app for live demo
└── README.md
```

## How It Works

1. **Data Collection** (`collect_landmarks.py`):
   - Collects hand landmark data for each Nepali sign using a webcam and saves it as `.npy` files.
2. **Sequence Generation** (`generate_sequences.py`):
   - Converts raw landmark data into sequences suitable for LSTM training and saves them as `X.npy` and `y.npy`.
3. **Model Training** (`train_model.py`):
   - Trains an LSTM neural network on the sequences and saves the model as `lstm_model.h5`.
4. **Live Prediction** (`predict_live.py`):
   - Uses the webcam and trained model to predict Nepali sign language gestures in real time.
5. **Web UI** (`ui/streamlit_app.py`):
   - Provides a Streamlit-based web interface for live sign prediction.

## Setup Instructions

1. **Install Dependencies**
   - Python 3.8+
   - Install required packages:
     ```bash
     pip install opencv-python mediapipe tensorflow streamlit numpy
     ```

2. **Collect Data**
   - Run `collect_landmarks.py` to collect hand landmark data for each sign.

3. **Generate Sequences**
   - Run `generate_sequences.py` to create training data.

4. **Train Model**
   - Run `train_model.py` to train and save the LSTM model.

5. **Live Prediction**
   - Run `predict_live.py` for real-time sign recognition using your webcam.

6. **Web Demo**
   - Run the Streamlit app:
     ```bash
     streamlit run ui/streamlit_app.py
     ```

## Scripts Overview

- **collect_landmarks.py**: Captures hand landmarks for each sign and saves them for training.
- **generate_sequences.py**: Converts raw landmarks into sequences and labels for model training.
- **train_model.py**: Trains an LSTM model to recognize sign language gestures.
- **predict_live.py**: Uses the trained model to predict signs from live webcam input.
- **ui/streamlit_app.py**: Streamlit web app for interactive sign language recognition.

## Notes

- Ensure your webcam is working and accessible.
- Update the `actions` list in scripts to match your Nepali sign classes.
- The model and data paths are relative; adjust if needed for your environment.

## License

MIT License

