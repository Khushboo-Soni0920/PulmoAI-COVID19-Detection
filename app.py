import json
import os
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="PulmoAI | X-ray Research Demo", page_icon="🫁", layout="wide")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "pulmoai_best_model.keras")
CLASS_PATH = os.path.join(BASE_DIR, "models", "class_names.json")
IMAGE_SIZE = (224, 224)

st.title("🫁 PulmoAI")
st.subheader("Chest X-ray image classification — research prototype")
st.warning(
    "Educational/research use only. This model is not clinically validated and "
    "must not be used for diagnosis, treatment, or emergency decisions."
)

@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(CLASS_PATH, "r") as f:
        class_names = json.load(f)
    return model, class_names

if not os.path.exists(MODEL_PATH) or not os.path.exists(CLASS_PATH):
    st.error("Model files not found. Run the notebook training and save sections first.")
    st.stop()

model, class_names = load_artifacts()
uploaded = st.file_uploader("Upload a chest X-ray image", type=["png", "jpg", "jpeg"])

if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")
    left, right = st.columns([1, 1])
    with left:
        st.image(image, caption="Uploaded X-ray", use_container_width=True)
    resized = image.resize(IMAGE_SIZE)
    array = np.asarray(resized, dtype=np.float32)
    batch = np.expand_dims(array, axis=0)

    probabilities = model.predict(batch, verbose=0)[0]
    index = int(np.argmax(probabilities))
    with right:
        st.subheader("Model output")
        st.metric("Predicted class", class_names[index])
        st.metric("Model confidence", f"{probabilities[index] * 100:.1f}%")
        st.caption("Confidence is the model's output score, not a clinical probability.")
        st.write("Scores by class")
        for label, score in zip(class_names, probabilities):
            st.progress(float(score), text=f"{label}: {score * 100:.1f}%")

st.divider()
st.caption("PulmoAI is an academic demonstration. A qualified healthcare professional must interpret medical images.")
