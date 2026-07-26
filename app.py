
import streamlit as st
import joblib
import numpy as np
from tensorflow.keras.models import load_model

# Load model and vectorizer
model = load_model("models/best_model.keras")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

st.set_page_config(page_title="Email Spam Detection", page_icon="📧")

st.title("📧 Email Spam Detection using MLP")

text = st.text_area("Enter Email or SMS")

if st.button("Predict"):
    if text.strip() == "":
        st.warning("Please enter a message.")
    else:
        x = vectorizer.transform([text]).toarray()

        prediction = model.predict(x, verbose=0)[0][0]

        if prediction >= 0.5:
            st.error("🚨 Spam")
            st.write(f"Spam Probability: {prediction:.4f}")
        else:
            st.success("✅ Ham")
            st.write(f"Ham Probability: {1-prediction:.4f}")
