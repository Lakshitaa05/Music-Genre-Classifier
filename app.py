# streamlit run app.py

import streamlit as st
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
import cv2
from tensorflow.keras.models import load_model
import tempfile
import os

# Load Trained Model

model = load_model("models/music_genre_model.h5")

# Same order as encoder.classes_
GENRES = [
    'blues', 'classical', 'country', 'disco',
    'hiphop', 'jazz', 'metal', 'pop', 'reggae', 'rock'
]

st.title("🎵 Music Genre Classifier")
st.write("Upload an MP3/WAV file and get the predicted music genre.")

# Convert audio → spectrogram image

def audio_to_image(file):
    y, sr = librosa.load(file, duration=30)

    # Generate mel spectrogram
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    # Plot spectrogram into an image
    fig = plt.figure(figsize=(3, 3))
    ax = plt.axes()
    ax.axis("off")
    librosa.display.specshow(mel_db, sr=sr)

    # Save as temporary image file
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    plt.savefig(tmp.name, bbox_inches='tight', pad_inches=0)
    plt.close()

    return tmp.name

# Upload file

audio_file = st.file_uploader("Upload Audio", type=["mp3", "wav"])

if audio_file is not None:

    # Play audio
    st.audio(audio_file)

    # Convert to spectrogram
    spectrogram_path = audio_to_image(audio_file)

    # Read the image exactly like training
    img = cv2.imread(spectrogram_path)
    img = cv2.resize(img, (64, 64))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)  # Shape: (1, 64, 64, 3)

    # Predict genre
    prediction = model.predict(img)
    predicted_genre = GENRES[np.argmax(prediction)]

    st.success(f"🎧 **Predicted Genre: {predicted_genre}**")

    # Clean the temp file
    os.remove(spectrogram_path)
