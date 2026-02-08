import streamlit as st
import numpy as np
import cv2
from PIL import Image
import os
import time
import pandas as pd

try:
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False


# Page Config
st.set_page_config(
    page_title="EdgeDefectNet-Rt",
    page_icon="ðŸ”¬",
    layout="centered" # Centered layout looks better for focus
)

# Custom CSS for a cleaner look
st.markdown("""
<style>
    .main {
        background-color: #f5f5f5;
    }
    .stMetric {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

# Constants
IMG_SIZE = 96
CLASSES = ['Normal', 'Center', 'Donut', 'Edge-Loc', 'Edge-Ring', 'Loc', 'Random', 'Scratch', 'Near-full']
MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models', 'best_model.keras')

# Load Model
@st.cache_resource
def load_model():
    if not TF_AVAILABLE:
        return None
    if not os.path.exists(MODEL_PATH):
        st.error(f"Model not found at {MODEL_PATH}. Please train the model first.")
        return None
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

model = load_model()

# Sidebar
st.sidebar.title("âš™ï¸  Configuration")
confidence_threshold = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.5)
st.sidebar.markdown("---")
st.sidebar.info("Designed for NXP i.MX RT Series Edge Deployment")

# Main Area
st.title("ðŸ”¬ EdgeDefectNet-Rt")
st.markdown("### Wafer Defect Detection System")
st.markdown("Upload a wafer map image to analyze potential manufacturing defects.")

if not TF_AVAILABLE:
    st.warning("âš ï¸  **TensorFlow Not Found**: Running in UI-only mode. Please install `tensorflow-cpu` to enable inference.")

uploaded_file = st.file_uploader("Choose a wafer image...", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    # Display Image (Centered and Large)
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Wafer Map', use_container_width=True)
    
    st.divider()
    
    # Inference
    if model and TF_AVAILABLE:
        with st.spinner('Analyzing...'):
            # Preprocess
            img_array = np.array(image.convert('L')) # Convert to grayscale
            img_resized = cv2.resize(img_array, (IMG_SIZE, IMG_SIZE))
            img_norm = img_resized.astype('float32') / 255.0
            img_batch = np.expand_dims(img_norm, axis=-1)
            img_batch = np.expand_dims(img_batch, axis=0)
            
            # Predict
            start_time = time.time()
            preds = model.predict(img_batch)
            inference_time = (time.time() - start_time) * 1000 # ms
            
            class_idx = np.argmax(preds)
            confidence = np.max(preds)
            predicted_class = CLASSES[class_idx]
            
            # Display Results using Metrics
            st.subheader("Analysis Results")
            
            m1, m2, m3 = st.columns(3)
            with m1:
                st.metric("Defect Type", predicted_class)
            with m2:
                delta_color = "normal"
                if confidence < confidence_threshold:
                    delta_color = "inverse"
                st.metric("Confidence", f"{confidence*100:.2f}%", delta_color=delta_color)
            with m3:
                st.metric("Inference Time", f"{inference_time:.2f} ms")

            # Alert based on threshold
            if confidence >= confidence_threshold:
                st.success(f"Confirmed **{predicted_class}** defect with high confidence.")
            else:
                st.warning("Low confidence prediction. Manual review recommended.")

            # Probability Chart
            st.markdown("#### Class Probabilities")
            chart_data = pd.DataFrame({
                'Defect Class': CLASSES,
                'Probability': preds[0]
            })
            st.bar_chart(chart_data.set_index('Defect Class'))

    elif not TF_AVAILABLE:
        st.info("Inference skipped (TensorFlow missing).")
