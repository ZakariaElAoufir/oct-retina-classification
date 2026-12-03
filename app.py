import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# -----------------------
# 1. Charger le modèle
# -----------------------
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("best_model.keras")
    return model

model = load_model()

# Les classes dans l'ordre du dataset
class_names = ["CNV", "DME", "DRUSEN", "NORMAL"]

# -----------------------
# 2. Prétraitement image
# -----------------------
def preprocess_image(image):
    image = image.resize((224, 224))        # redimensionner comme l'entraînement
    image = np.array(image) / 255.0         # normalisation
    image = np.expand_dims(image, axis=0)   # batch de taille 1
    return image

# -----------------------
# 3. Interface Streamlit
# -----------------------
st.title("Classification des Images OCT – Projet Deep Learning")
st.write("Upload une image OCT pour prédire la maladie :")

uploaded_file = st.file_uploader("Choisir une image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Image chargée", width="stretch")

    # Prétraitement
    input_data = preprocess_image(image)

    # Prédiction
    predictions = model.predict(input_data)
    score = np.max(predictions)
    predicted_class = class_names[np.argmax(predictions)]

    # Résultats
    st.subheader("Résultat de la prédiction :")
    st.write(f"**Classe prédite : {predicted_class}**")
    st.write(f"**Confiance : {score * 100:.2f}%**")

    # Afficher toutes les probabilités
    st.subheader("Probabilités par classe :")
    for cls, prob in zip(class_names, predictions[0]):
        st.write(f"{cls} : {prob*100:.2f}%")
