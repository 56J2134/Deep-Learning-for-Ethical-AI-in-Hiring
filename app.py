import joblib
from scipy.sparse import hstack, csr_matrix
import streamlit as st
 
st.set_page_config(
    page_title="Ethical AI in Hiring Predictor", page_icon="⚖️"
)
st.title("Ethical AI in Hiring Predictor")
 
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")
 
years_experience = st.number_input(
    "Years of Experience", min_value=0, max_value=40, value=2, step=1
)
resume_text = st.text_area("Candidate Resume Text", height=200)
 
if st.button("Predict Outcome"):
  if not resume_text.strip():
    st.warning("Please enter resume text first.")
  else:
    text_features = vectorizer.transform([resume_text])
 
   
    expected_features = getattr(model, "n_features_in_", text_features.shape[1])
    if expected_features == text_features.shape[1]:
      features = text_features
    elif expected_features == text_features.shape[1] + 1:
      exp_feature = csr_matrix([[float(years_experience)]])
      features = hstack([text_features, exp_feature])
    else:
      st.error(
          f"Feature mismatch: model expects {expected_features} features, "
          f"but got {text_features.shape[1]} from text."
      )
      st.stop()
 
    prediction = model.predict(features)
    st.success(
        f"Predicted Outcome (Years of Experience: {years_experience}): "
        f"{prediction[0]}"
    )