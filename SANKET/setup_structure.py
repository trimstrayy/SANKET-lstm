import os
from pathlib import Path

# Define the project structure
structure = {
    'data': {
        'raw_landmarks': {},
        'sequences': {
            'X.npy': 'dummy',
            'y.npy': 'dummy',
        },
    },
    'models': {
        'lstm_model.h5': 'dummy',
    },
    'scripts': {
        'collect_landmarks.py': '# Script to collect hand landmarks from video/images for Nepali Sign Language recognition\n\ndef collect_landmarks():\n    pass\n',
        'generate_sequences.py': '# Script to generate training sequences from raw landmarks\n\ndef generate_sequences():\n    pass\n',
        'train_model.py': '# Script to train LSTM model for sign language recognition\n\ndef train_model():\n    pass\n',
        'predict_live.py': '# Script to run live prediction using webcam and trained model\n\ndef predict_live():\n    pass\n',
    },
    'ui': {
        'streamlit_app.py': '# Streamlit UI for Nepali Sign Language recognition demo\n\ndef main():\n    pass\n',
    },
    'README.md': '# SANKET: Nepali Sign Language Recognition System\n\nThis project recognizes Nepali sign language gestures and translates them to Nepali alphabets using deep learning.\n',
}

base = Path(__file__).parent

# Recursive function to create structure
def create_structure(base_path, struct):
    for name, content in struct.items():
        path = base_path / name
        if isinstance(content, dict):
            path.mkdir(parents=True, exist_ok=True)
            create_structure(path, content)
        else:
            if content == 'dummy':
                path.touch()
            else:
                with open(path, 'w', encoding='utf-8') as f:
                    f.write(content)

if __name__ == '__main__':
    create_structure(base, structure)
    print('Project structure created successfully.')
