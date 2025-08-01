import streamlit as st
from PIL import Image
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import requests
import os
import google.generativeai as genai

genai.configure(api_key='AIzaSyAPUWBdEabp0A1XkPNSoS6LQZMa6HNB_vI')

model = tf.keras.models.load_model('model/plant_disease_model.h5')

disease_classes = [
    'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
    'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 'Cherry_(including_sour)___healthy',
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 'Corn_(maize)___Common_rust_',
    'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy', 'Grape___Black_rot',
    'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Grape___healthy',
    'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot', 'Peach___healthy',
    'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 'Potato___Early_blight', 'Potato___Late_blight',
    'Potato___healthy', 'Raspberry___healthy', 'Soybean___healthy', 'Squash___Powdery_mildew',
    'Strawberry___Leaf_scorch', 'Strawberry___healthy', 'Tomato___Bacterial_spot', 'Tomato___Early_blight',
    'Tomato___Late_blight', 'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot', 'Tomato___Spider_mites Two-spotted_spider_mite',
    'Tomato___Target_Spot', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus',
    'Tomato___healthy'
]

def preprocess_image(img):
    img = img.resize((128, 128)) 
    img_array = image.img_to_array(img)  
    img_array = np.expand_dims(img_array, axis=0)  
    img_array = img_array / 255.0  
    return img_array
 
def get_treatment(disease_name):
    model = genai.GenerativeModel("gemini-1.5-flash")
    response = model.generate_content(f"Give treatment for this disease {disease_name} within 100 words")
    return response.text

st.title("Plant Disease Prediction and Treatment Recommendation")
st.write("Upload a plant leaf image to predict the disease and get treatment recommendations.")

uploaded_file = st.file_uploader("Choose a plant leaf image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded Image", use_column_width=False, width=189)

    img_array = preprocess_image(img)

    if st.button('Detect'):
        predictions = model.predict(img_array)
        predicted_class_index = np.argmax(predictions)  
        predicted_class = disease_classes[predicted_class_index]  
        st.write(f"Predicted Disease: {predicted_class}")

        if 'healthy' in predicted_class:
            st.write("Your plant is healthy and not affected by any disease.")
        else:
            treatment = get_treatment(predicted_class)
            st.write(f"Recommended Treatment: {treatment}")
