"""
app.py
Streamlit UI for the Fake News Detection project.

Run from the project root:
    streamlit run app/app.py
"""

import os
import sys
import streamlit as st

# Allow importing from src/ regardless of where streamlit is launched from
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from predict import predict_news

st.set_page_config(page_title="Fake News Detector", page_icon="📰")

st.title("📰 Fake News Detection System")
st.write("Paste a news headline or article below and check if it's likely REAL or FAKE.")

user_input = st.text_area("News text", height=200, placeholder="Paste headline or article here...")

if st.button("Check News"):
    if not user_input.strip():
        st.warning("Please enter some text first.")
    else:
        try:
            label, confidence = predict_news(user_input)
            if label == "REAL":
                st.success(f"✅ Prediction: REAL  ({confidence}% confidence)")
            else:
                st.error(f"🚫 Prediction: FAKE  ({confidence}% confidence)")
        except FileNotFoundError:
            st.error("Model not found. Please run `python src/train.py` first to train and save the model.")

st.markdown("---")
st.caption("IBM Project — Fake News Detection using Machine Learning")
