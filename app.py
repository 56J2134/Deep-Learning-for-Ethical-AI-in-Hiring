import joblib
import streamlit as st
 
st.title("Ethical AI in Hiring Predictor")
 
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")
 
resume_text = st.text_area("Resume text", height=200)
 
if st.button("Predict"):
    features = vectorizer.transform([resume_text])
    prob_hire = model.predict_proba(features)[0][1]
 
    if prob_hire >= 0.5:
        st.success(f"HIRE (probability {prob_hire:.2f})")
    else:
        st.error(f"REJECT (probability {prob_hire:.2f})")
