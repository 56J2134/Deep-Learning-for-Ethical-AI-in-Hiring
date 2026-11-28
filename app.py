import joblib
import streamlit as st
 
st.set_page_config(
    page_title="Ethical AI in Hiring Predictor", page_icon="⚖️"
)
st.title("Ethical AI in Hiring Predictor")
 
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")
 
resume_text = st.text_area("Candidate Resume Text", height=200)
 
if st.button("Predict Outcome"):
  if not resume_text.strip():
    st.warning("Please enter resume text first.")
  else:
    features = vectorizer.transform([resume_text])
    prediction = model.predict(features)
    st.success(f"Predicted Outcome: {prediction[0]}")