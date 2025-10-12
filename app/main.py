import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import json
import os

# --- Configuration and Model Loading ---

# Get the absolute path of the current file's directory
working_dir = os.path.dirname(os.path.abspath(__file__))

# Define paths to the model and class indices
model_path = os.path.join(working_dir, 'trained_model', 'plant_disease_model.keras')
class_indices_path = os.path.join(working_dir, 'class_indices.json')

# Load the trained model
try:
    model = tf.keras.models.load_model(model_path)
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# Load the class indices
try:
    with open(class_indices_path) as f:
        class_indices = json.load(f)
except FileNotFoundError:
    st.error(f"File not found: {class_indices_path}. Make sure 'class_indices.json' is in the 'app' directory.")
    st.stop()
except json.JSONDecodeError:
    st.error(f"Error decoding JSON from {class_indices_path}. Make sure the file is a valid JSON.")
    st.stop()


# --- Image Preprocessing Function ---

def load_and_preprocess_image(image, target_size=(224, 224)):
    """
    Loads an image, resizes it to the target size, and preprocesses it for the model.
    """
    # Convert the PIL image to a numpy array
    img_array = np.array(image)
    
    # Resize the image
    img_array = tf.image.resize(img_array, target_size)
    
    # Rescale pixel values from [0, 255] to [0, 1]
    img_array = img_array / 255.0
    
    # Add a batch dimension (model expects a batch of images)
    img_array = np.expand_dims(img_array, axis=0)
    
    return img_array


# --- Streamlit Web App Interface ---

st.title('🌿 Plant Disease Classifier')

# File uploader allows user to upload an image
uploaded_file = st.file_uploader("Choose a plant leaf image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display the uploaded image
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image', use_column_width=True)
    
    # Add a button to classify the image
    if st.button('Classify'):
        with st.spinner('Classifying...'):
            # Preprocess the image and make a prediction
            processed_image = load_and_preprocess_image(image)
            prediction = model.predict(processed_image)
            
            # Get the index of the highest probability
            predicted_class_index = np.argmax(prediction, axis=1)[0]
            
            # Get the class name using the index
            # The video's method requires converting the index to a string for the lookup
            predicted_class_name = class_indices.get(str(predicted_class_index), "Unknown Class")

            # Display the prediction
            st.success(f'Prediction: {predicted_class_name.replace("___", " - ")}')