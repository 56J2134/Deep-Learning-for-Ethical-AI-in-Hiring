import os
import sys

# Make sure files next to app.py (redaction.py, model.pkl, ...) are found
# no matter which folder Streamlit is started from.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import joblib
import streamlit as st

from redaction import redact

st.title("Ethical AI in Hiring Predictor")
st.caption(
    "Compares the original biased model (trained on biased historical labels, "
    "no redaction) with the M1 model (names, pronouns, graduation years and "
    "gender-coded activities are removed before scoring). Demo on synthetic "
    "data only - not for real hiring decisions."
)


@st.cache_resource
def load_artifacts():
    path = lambda name: os.path.join(BASE_DIR, name)
    return (
        joblib.load(path("model_base.pkl")),
        joblib.load(path("vectorizer_base.pkl")),
        joblib.load(path("model.pkl")),
        joblib.load(path("vectorizer.pkl")),
    )


model_base, vec_base, model_m1, vec_m1 = load_artifacts()

resume_text = st.text_area("Resume text", height=220)


def show(col, title, prob):
    with col:
        st.subheader(title)
        if prob >= 0.5:
            st.success(f"HIRE (probability {prob:.2f})")
        else:
            st.error(f"REJECT (probability {prob:.2f})")


if st.button("Predict"):
    if not resume_text.strip():
        st.warning("Please paste a resume first.")
    else:
        p_base = model_base.predict_proba(vec_base.transform([resume_text]))[0][1]
        p_m1 = model_m1.predict_proba(vec_m1.transform([redact(resume_text)]))[0][1]

        col1, col2 = st.columns(2)
        show(col1, "Original model (biased)", p_base)
        show(col2, "M1 model (redaction)", p_m1)
        st.info(
            "Tip: paste two resumes that differ only in the name and pronoun "
            "(or the graduation year). The original model changes its answer; "
            "the M1 model does not. This is decision support only: a human "
            "reviewer should make the final decision."
        )
