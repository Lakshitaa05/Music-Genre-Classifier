# 🎵 Music Genre Classifier

A simple yet effective web app that predicts the **music genre** of an
uploaded audio file using **Mel-Spectrograms** and a **Convolutional
Neural Network (CNN)** model.

## 📌 Project Objective

The main objective of this project is to develop an intelligent system
that can automatically classify music into predefined genres based on
audio characteristics.
This project demonstrates the application of **machine learning**,
**audio signal processing**, and **deep learning** techniques in a
real-world scenario.

## 🚀 Features

-   User-friendly Streamlit web interface
-   Supports MP3 & WAV audio formats
-   Converts audio into Mel-Spectrogram images
-   Predicts genre from 10 classes:
    **Blues, Classical, Country, Disco, Hip-Hop, Jazz, Metal, Pop,
    Reggae, Rock**
-   Deep learning--based predictions using a trained CNN model

## 🛠️ Tools & Technologies Used

-   **Python**
-   **Librosa** for audio feature extraction
-   **NumPy**, **Matplotlib**, **OpenCV** for processing
-   **TensorFlow/Keras** for the CNN model
-   **Streamlit** for frontend interface

## 🧠 How It Works

1.  User uploads an audio file
2.  Audio is converted into a **Mel-Spectrogram**
3.  The spectrogram is resized and fed into the CNN model
4.  The model predicts the most likely genre
5.  The result is displayed on the web app

## 📦 Installation

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/Music-Genre-Classifier.git
cd Music-Genre-Classifier
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the App

```bash
streamlit run app.py
```

## 📁 Project Structure

    Music-Genre-Classifier/
    ├── app.py
    ├── models/
    │   └── music_genre_model.h5
    ├── requirements.txt
    └── README.md

## 🔮 Future Improvements

-   Add more genres and expand dataset
-   Improve model accuracy with CNN/CRNN architectures
-   Deploy on Streamlit Cloud or Hugging Face Spaces
-   Show audio waveform or spectrogram preview on the UI

