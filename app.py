import pickle
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

st.set_page_config(page_title="GlucoSense | Diabetes Risk Assessment", page_icon="🩺", layout="wide", initial_sidebar_state="expanded")

# ---------- Styling ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root { --ink:#eaf2f7; --muted:#9eb0bf; --panel:#111f2b; --line:rgba(166,190,207,.14); --teal:#42d6c4; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background: radial-gradient(ellipse at 85% 0%, #18384a 0%, #0b1722 42%, #08121c 100%); color:var(--ink); }
.block-container { max-width:1440px; padding-top:2rem; padding-bottom:3rem; }
[data-testid="stSidebar"] { background:#0d1b27; border-right:1px solid var(--line); }
[data-testid="stSidebar"] * { color:#dce8ef; }
.hero { padding:1.5rem 0 1.2rem 0; }
.eyebrow { color:var(--teal); font-size:.76rem; font-weight:700; letter-spacing:.18em; text-transform:uppercase; }
.hero h1 { font-family:Manrope,sans-serif; font-size:clamp(2.1rem,4vw,3.4rem); line-height:1.1; letter-spacing:-.05em; color:#f2f7fa; margin:.55rem 0; }
.hero p { color:#a9bac7; font-size:1.04rem; max-width:760px; }
.panel { background:linear-gradient(145deg,rgba(21,39,53,.96),rgba(14,29,41,.96)); border:1px solid var(--line); border-radius:20px; padding:1.35rem 1.45rem; margin-bottom:1rem; box-shadow:0 16px 45px rgba(0,0,0,.13); }
.section-kicker { color:var(--teal); font-size:.72rem; font-weight:700; letter-spacing:.14em; text-transform:uppercase; margin-bottom:.3rem; }
.panel-title { font-family:Manrope,sans-serif; color:#f1f6f9; font-weight:800; font-size:1.22rem; margin-bottom:.25rem; }
.helper { color:#9eb0bf; font-size:.88rem; margin-bottom:1rem; }
div[data-testid="stNumberInput"] label, div[data-testid="stSelectbox"] label { color:#dce8ef !important; font-weight:600 !important; }
.stNumberInput input, .stSelectbox div[data-baseweb="select"] > div { background:#0b1924 !important; color:#eff7fb !important; border-color:#2a4050 !important; border-radius:10px !important; }
.stButton > button, .stFormSubmitButton > button { background:linear-gradient(100deg,#35c9b7,#38a9bd); color:#061820; border:0; border-radius:11px; font-weight:800; padding:.72rem 1.2rem; min-height:3rem; }
.stButton > button:hover, .stFormSubmitButton > button:hover { background:linear-gradient(100deg,#59e2d0,#58c7d7); color:#061820; border:0; }
.result { border-radius:18px; padding:1.35rem 1.5rem; border:1px solid var(--line); background:#112432; }
.result h2 { color:#f4f8fa; font-family:Manrope,sans-serif; margin:.2rem 0 .5rem; }
.result p { color:#b4c5d0; margin-bottom:0; }
.small-note { color:#8fa4b3; font-size:.78rem; line-height:1.5; }
hr { border-color:var(--line); }
[data-testid="stMetric"] { background:#0c1b26; border:1px solid var(--line); border-radius:14px; padding:1rem; }
[data-testid="stMetricLabel"] { color:#a8bac7 !important; }
[data-testid="stMetricValue"] { color:#f0f7fa !important; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model("diabetes_nn_model.keras")
    with open("scaler (7).pkl", "rb") as f:
        scaler = pickle.load(f)
    return model, scaler

with st.sidebar:
    st.markdown("## 🩺 GlucoSense")
    st.caption("AI-assisted diabetes risk assessment")
    st.markdown("---")
    st.markdown("**How to use**")
    st.markdown("1. Enter the patient's details.\n2. Add the clinical measurements.\n3. Select **Assess risk** to view the model output.")
    st.markdown("---")
    st.markdown("**Model details**")
    st.caption("Neural Network · 7 input features · StandardScaler")
    st.markdown("---")
    st.markdown('<p class="small-note">For educational and informational use only. This tool is not a medical diagnosis and should not replace a qualified healthcare professional.</p>', unsafe_allow_html=True)

st.markdown('''<div class="hero"><div class="eyebrow">PREVENTION • INSIGHT • WELLNESS</div>
<h1>Understand your<br>glucose health.</h1>
<p>A simple, AI-powered assessment using health indicators and clinical measurements. Enter the details below to generate a model-based result.</p></div>''', unsafe_allow_html=True)

left, right = st.columns([1.55, 1], gap="large")
with left:
    st.markdown('''<div class="panel"><div class="section-kicker">01 / Patient profile</div><div class="panel-title">Personal details</div><div class="helper">Start with the patient's basic information.</div>''', unsafe_allow_html=True)
    with st.form("diabetes_form"):
        c1, c2 = st.columns(2)
        with c1:
            gender_label = st.selectbox("Gender", ["Female", "Male"], help="Encoded as Female = 0 and Male = 1. This must match the encoding used during model training.")
            age = st.number_input("Age (years)", min_value=1, max_value=120, value=35, step=1)
            bmi = st.number_input("BMI (kg/m²)", min_value=10.0, max_value=80.0, value=24.5, step=0.1, format="%.1f")
        with c2:
            hypertension = st.selectbox("Hypertension", ["No", "Yes"], help="Select Yes if the patient has a history of hypertension.")
            heart_disease = st.selectbox("Heart disease", ["No", "Yes"], help="Select Yes if the patient has a history of heart disease.")
            hba1c = st.number_input("HbA1c level (%)", min_value=3.0, max_value=20.0, value=5.5, step=0.1, format="%.1f")
        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown('<div class="section-kicker">02 / Clinical measurement</div><div class="panel-title">Blood glucose</div><div class="helper">Enter the measured blood glucose level in mg/dL.</div>', unsafe_allow_html=True)
        glucose = st.number_input("Blood glucose level (mg/dL)", min_value=40, max_value=500, value=110, step=1)
        submitted = st.form_submit_button("✦  Assess diabetes risk", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

with right:
    st.markdown('''<div class="panel"><div class="section-kicker">YOUR ASSESSMENT</div><div class="panel-title">Prediction overview</div><div class="helper">Your result will appear here after submitting the patient details.</div></div>''', unsafe_allow_html=True)
    if submitted:
        try:
            model, scaler = load_artifacts()
            gender = 0 if gender_label == "Female" else 1
            values = pd.DataFrame([{
                "gender": gender,
                "age": float(age),
                "hypertension": 1 if hypertension == "Yes" else 0,
                "heart_disease": 1 if heart_disease == "Yes" else 0,
                "bmi": float(bmi),
                "HbA1c_level": float(hba1c),
                "blood_glucose_level": float(glucose)
            }], columns=["gender", "age", "hypertension", "heart_disease", "bmi", "HbA1c_level", "blood_glucose_level"])
            scaled = scaler.transform(values)
            raw = np.asarray(model.predict(scaled, verbose=0)).reshape(-1)[0]
            probability = float(raw)
            if probability < 0 or probability > 1:
                st.error("The model returned a value outside the expected probability range. Check the model's final activation.")
            else:
                risk_pct = probability * 100
                positive = probability >= 0.5
                if positive:
                    st.markdown(f'''<div class="result" style="border-color:rgba(255,170,105,.45)"><div class="section-kicker" style="color:#ffb477">MODEL INDICATION</div><h2>Higher-risk prediction</h2><p>The model output is on the positive side of its 0.50 decision threshold. This is not a diagnosis.</p></div>''', unsafe_allow_html=True)
                else:
                    st.markdown(f'''<div class="result" style="border-color:rgba(66,214,196,.4)"><div class="section-kicker">MODEL INDICATION</div><h2>Lower-risk prediction</h2><p>The model output is below its 0.50 decision threshold. A lower result does not rule out diabetes.</p></div>''', unsafe_allow_html=True)
                st.markdown("### Prediction score")
                st.metric("Model output", f"{risk_pct:.1f}%")
                st.progress(min(max(probability, 0.0), 1.0))
                st.caption("Probability-like sigmoid score from the neural network; not a clinically calibrated risk estimate.")
                st.markdown("---")
                st.markdown("**Submitted measurements**")
                st.write(f"Age: {age} years  ·  BMI: {bmi:.1f}  ·  HbA1c: {hba1c:.1f}%  ·  Glucose: {glucose} mg/dL")
                st.markdown('<p class="small-note">Please discuss concerning readings or symptoms with a healthcare professional. The model may make errors and has not been established as a diagnostic device.</p>', unsafe_allow_html=True)
        except Exception as e:
            st.error(f"Could not load or run the model: {e}")
            st.info("Check that app.py, diabetes_nn_model.keras, and scaler (7).pkl are in the same project folder and that the required packages are installed.")
    else:
        st.markdown('''<div class="result"><div style="font-size:2rem">📊</div><h2>Waiting for input</h2><p>Complete the patient profile and clinical measurement, then run the assessment to see the neural network's output.</p></div>''', unsafe_allow_html=True)
        st.markdown("### What goes into the model?")
        for label, detail in [("Demographics", "Gender and age"), ("Medical history", "Hypertension and heart disease"), ("Body composition", "Body Mass Index (BMI)"), ("Blood markers", "HbA1c and blood glucose")]:
            st.markdown(f"**{label}**  \n<small style='color:#9eb0bf'>{detail}</small>", unsafe_allow_html=True)

st.markdown("---")
st.markdown('<p class="small-note" style="text-align:center">GLUCOSENSE · Neural Network prediction interface · Educational use only</p>', unsafe_allow_html=True)
