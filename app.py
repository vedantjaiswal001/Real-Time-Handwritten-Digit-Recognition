import streamlit as st
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.models import load_model
from streamlit_drawable_canvas import st_canvas

# Load the trained model
@st.cache_resource
def load_digit_model():
    model = load_model("model.keras", compile=False)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model

model = load_digit_model()

# Streamlit UI
st.title("✍️ Real-Time Handwritten Digit Recognition")

st.write("📝 **Draw a digit below and get real-time predictions!**")

# Create a canvas for drawing
canvas_result = st_canvas(
    fill_color="black",  # Background color
    stroke_width=10,  # Pen thickness
    stroke_color="white",  # Digit color
    background_color="black",  # Canvas background
    height=280,  # Canvas size
    width=280,
    drawing_mode="freedraw",
    key="canvas",
)

# Function to process drawn image
def preprocess_canvas(canvas):
    canvas = cv2.resize(canvas, (28, 28))  # Resize to 28x28
    canvas = cv2.cvtColor(canvas, cv2.COLOR_RGBA2GRAY)  # Convert to grayscale
    canvas = canvas.astype("float32") / 255.0  # Normalize
    canvas = np.expand_dims(canvas, axis=0)  # Add batch dimension
    canvas = np.expand_dims(canvas, axis=-1)  # Add channel dimension
    return canvas

# Predict when user draws
if canvas_result.image_data is not None:
    img = canvas_result.image_data.astype(np.uint8)  # Convert to NumPy array
    
    # Check if the image is empty (all black pixels)
    if np.all(img == 0):
        st.write("✍️ **Draw something to see the prediction!**")
    else:
        img = preprocess_canvas(img)  # Preprocess
        prediction = model.predict(img)  # Make prediction
        predicted_digit = np.argmax(prediction)  # Get the highest probability digit

        st.write(f"### 🎯 Predicted Digit: **{predicted_digit}**")
