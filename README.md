# Real-Time Handwritten Digit Recognition

## Overview
This project is a real-time handwritten digit recognition system built using Deep Learning, TensorFlow, OpenCV, and Streamlit.

Users can draw digits directly on an interactive canvas, and the trained neural network predicts the handwritten digit in real time.

The system uses image preprocessing techniques and a TensorFlow/Keras model to classify handwritten digits from 0–9.

---

## Features

- Real-time handwritten digit prediction
- Interactive drawing canvas
- Deep learning-based digit classification
- Image preprocessing with OpenCV
- TensorFlow/Keras model inference
- Streamlit web application

---

## Technologies Used

- Python
- TensorFlow / Keras
- OpenCV
- NumPy
- Streamlit
- streamlit-drawable-canvas

---

## Project Structure

```text
.
├── app.py
├── digit.ipynb
├── model.keras
├── requirements.txt
└── README.md
```

---

## How It Works

### 1. Drawing Input
Users draw a digit on the Streamlit canvas.

### 2. Image Preprocessing
The image is:
- resized to 28×28
- converted to grayscale
- normalized
- reshaped for model prediction

### 3. Model Prediction
The processed image is passed into the trained deep learning model to predict the handwritten digit.

---

## Model Pipeline

```text
Canvas Drawing
      ↓
Image Preprocessing
      ↓
TensorFlow/Keras Model
      ↓
Digit Prediction
```

---

## Installation

### Clone the repository

```bash
git clone https://github.com/your-username/Real-Time-Handwritten-Digit-Recognition.git
cd Real-Time-Handwritten-Digit-Recognition
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the application

```bash
streamlit run app.py
```

---

## Example Prediction

Input: Handwritten digit "8"  
Output: Predicted Digit → 8

---

## Future Improvements

- Improve prediction accuracy
- Add confidence score visualization
- Support alphabet recognition
- Deploy using Streamlit Cloud
- Add CNN architecture visualization

---

## Author

**Vedant Jaiswal**

---

## License

This project is intended for educational and portfolio purposes.
