import joblib
import numpy as np
import streamlit as st
 
st.set_page_config(
    page_title="Ethical AI in Hiring Predictor", page_icon="⚖️"
)
st.title("Ethical AI in Hiring Predictor")
 
model = joblib.load("model.pkl")
 
# Optional: load TF-IDF vectorizer if your model expects text features
try:
  vectorizer = joblib.load("vectorizer.pkl")
except FileNotFoundError:
  vectorizer = None
 
# Add input fields here according to your dataset columns / features
if vectorizer is not None:
  resume_text = st.text_area("Resume / Candidate Text", height=180)
  if st.button("Predict Outcome"):
    features = vectorizer.transform([resume_text])
    prediction = model.predict(features)
    st.success(f"Predicted Outcome: {prediction[0]}")
else:
  experience = st.number_input("Years of Experience", min_value=0, max_value=40)
  if st.button("Predict Outcome"):
    prediction = model.predict(np.array([[experience]]))
    st.success(f"Predicted Outcome: {prediction[0]}")