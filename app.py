import subprocess, os
if not os.path.exists("model/diabetes_model.pkl"):
    print("Model not found — training now...")
    subprocess.run(["python", "train_model.py"], check=True)

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
from PIL import Image

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DiabetesIQ · Prediction Tool",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Background */
.stApp {
    background: #0f1117;
    color: #e8e6e1;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #161a24 !important;
    border-right: 1px solid #2a2f3e;
}

/* Hero header */
.hero-title {
    font-family: 'DM Serif Display', serif;
    font-size: 3.2rem;
    line-height: 1.1;
    color: #f5f0e8;
    margin-bottom: 0.2rem;
}
.hero-sub {
    font-size: 1.05rem;
    color: #8a8fa0;
    font-weight: 300;
    margin-bottom: 2rem;
}
.accent { color: #e8634a; }

/* Cards */
.metric-card {
    background: #161a24;
    border: 1px solid #2a2f3e;
    border-radius: 12px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 1rem;
}
.metric-label {
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: #5a6070;
    margin-bottom: 0.3rem;
}
.metric-value {
    font-family: 'DM Serif Display', serif;
    font-size: 2rem;
    color: #f5f0e8;
}

/* Result banner */
.result-positive {
    background: linear-gradient(135deg, #3d1a15 0%, #5c2218 100%);
    border: 1px solid #c0392b;
    border-left: 4px solid #e8634a;
    border-radius: 10px;
    padding: 1.5rem 2rem;
    margin: 1.5rem 0;
}
.result-negative {
    background: linear-gradient(135deg, #0d2818 0%, #1a4a2e 100%);
    border: 1px solid #27ae60;
    border-left: 4px solid #2ecc71;
    border-radius: 10px;
    padding: 1.5rem 2rem;
    margin: 1.5rem 0;
}
.result-title {
    font-family: 'DM Serif Display', serif;
    font-size: 1.6rem;
    margin-bottom: 0.4rem;
}
.result-desc {
    font-size: 0.9rem;
    color: #a0a8b8;
    line-height: 1.6;
}

/* Slider labels */
.feature-label {
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #8a8fa0;
    margin-top: 1rem;
    margin-bottom: 0.2rem;
}

/* Button */
.stButton > button {
    background: #e8634a !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.7rem 2.5rem !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 600 !important;
    font-size: 1rem !important;
    letter-spacing: 0.03em !important;
    width: 100% !important;
    transition: opacity 0.2s !important;
}
.stButton > button:hover {
    opacity: 0.85 !important;
}

/* Divider */
hr { border-color: #2a2f3e !important; }

/* Probability bar */
.prob-bar-bg {
    background: #2a2f3e;
    border-radius: 6px;
    height: 10px;
    margin: 0.6rem 0 1rem;
    overflow: hidden;
}
.prob-bar-fill {
    height: 10px;
    border-radius: 6px;
    transition: width 0.6s ease;
}

/* Tab-like section headers */
.section-header {
    font-family: 'DM Serif Display', serif;
    font-size: 1.3rem;
    color: #f5f0e8;
    border-bottom: 1px solid #2a2f3e;
    padding-bottom: 0.5rem;
    margin: 1.5rem 0 1rem;
}

/* Info badge */
.info-badge {
    display: inline-block;
    background: #1e2330;
    border: 1px solid #3a4055;
    border-radius: 20px;
    padding: 0.2rem 0.8rem;
    font-size: 0.78rem;
    color: #8a8fa0;
    margin: 0.2rem;
}
</style>
""", unsafe_allow_html=True)


# ── Load model ──────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model_path = "model/diabetes_model.pkl"
    scaler_path = "model/scaler.pkl"
    if os.path.exists(model_path) and os.path.exists(scaler_path):
        with open(model_path, "rb") as f:
            model = pickle.load(f)
        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)
        return model, scaler
    return None, None

model, scaler = load_model()


# ── Sidebar ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding: 1rem 0'>
        <div style='font-family: DM Serif Display, serif; font-size: 1.5rem; color: #f5f0e8;'>
            🩺 DiabetesIQ
        </div>
        <div style='font-size: 0.8rem; color: #5a6070; margin-top: 0.2rem;'>
            Clinical Prediction Tool
        </div>
    </div>
    <hr>
    """, unsafe_allow_html=True)

    st.markdown("<div class='section-header'>Patient Inputs</div>", unsafe_allow_html=True)

    st.markdown("<div class='feature-label'>Pregnancies</div>", unsafe_allow_html=True)
    pregnancies = st.slider("", 0, 17, 3, key="preg", label_visibility="collapsed")

    st.markdown("<div class='feature-label'>Glucose (mg/dL)</div>", unsafe_allow_html=True)
    glucose = st.slider("", 0, 200, 117, key="gluc", label_visibility="collapsed")

    st.markdown("<div class='feature-label'>Blood Pressure (mmHg)</div>", unsafe_allow_html=True)
    blood_pressure = st.slider("", 0, 122, 72, key="bp", label_visibility="collapsed")

    st.markdown("<div class='feature-label'>Skin Thickness (mm)</div>", unsafe_allow_html=True)
    skin_thickness = st.slider("", 0, 99, 23, key="skin", label_visibility="collapsed")

    st.markdown("<div class='feature-label'>Insulin (μU/mL)</div>", unsafe_allow_html=True)
    insulin = st.slider("", 0, 846, 30, key="ins", label_visibility="collapsed")

    st.markdown("<div class='feature-label'>BMI (kg/m²)</div>", unsafe_allow_html=True)
    bmi = st.slider("", 0.0, 67.1, 32.0, 0.1, key="bmi", label_visibility="collapsed")

    st.markdown("<div class='feature-label'>Diabetes Pedigree Function</div>", unsafe_allow_html=True)
    dpf = st.slider("", 0.078, 2.42, 0.3725, 0.001, key="dpf", label_visibility="collapsed")

    st.markdown("<div class='feature-label'>Age (years)</div>", unsafe_allow_html=True)
    age = st.slider("", 21, 81, 29, key="age", label_visibility="collapsed")

    st.markdown("<hr>", unsafe_allow_html=True)
    predict_btn = st.button("🔍  Run Prediction", use_container_width=True)

    st.markdown("""
    <div style='margin-top:1.5rem; padding-top:1rem; border-top:1px solid #2a2f3e;'>
        <div style='font-size:0.68rem; text-transform:uppercase; letter-spacing:0.1em; color:#3a4055; margin-bottom:0.5rem;'>Collaborators</div>
        <div style='font-size:0.82rem; color:#8a8fa0; margin-bottom:0.2rem;'>👤 Ayushman Senapati</div>
        <div style='font-size:0.82rem; color:#8a8fa0;'>👤 Apoorva Pattnaik</div>
    </div>
    <div style='margin-top:1rem; font-size:0.72rem; color:#3a4055; line-height:1.6;'>
    ⚠️ This tool is for educational purposes only and does not constitute medical advice.
    </div>
    """, unsafe_allow_html=True)


# ── Main area ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class='hero-title'>
    Diabetes Risk <span class='accent'>Predictor</span>
</div>
<div class='hero-sub'>
    Machine learning–powered screening · Pima Indians Diabetes Dataset · Random Forest Classifier
</div>
""", unsafe_allow_html=True)

# Feature overview badges
badges = ["8 Clinical Features", "Random Forest", "~79% Accuracy", "768 Training Samples", "Pima Dataset"]
badge_html = "".join([f"<span class='info-badge'>{b}</span>" for b in badges])
st.markdown(badge_html, unsafe_allow_html=True)

st.markdown("<hr>", unsafe_allow_html=True)

# ── Metrics row ──────────────────────────────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)
with col1:
    bmi_cat = "Underweight" if bmi < 18.5 else "Normal" if bmi < 25 else "Overweight" if bmi < 30 else "Obese"
    st.markdown(f"""
    <div class='metric-card'>
        <div class='metric-label'>BMI Category</div>
        <div class='metric-value'>{bmi_cat}</div>
    </div>""", unsafe_allow_html=True)
with col2:
    gluc_status = "Normal" if glucose < 100 else "Pre-diabetic" if glucose < 126 else "High"
    st.markdown(f"""
    <div class='metric-card'>
        <div class='metric-label'>Glucose Status</div>
        <div class='metric-value'>{gluc_status}</div>
    </div>""", unsafe_allow_html=True)
with col3:
    bp_status = "Normal" if blood_pressure < 80 else "Elevated" if blood_pressure < 90 else "High"
    st.markdown(f"""
    <div class='metric-card'>
        <div class='metric-label'>Blood Pressure</div>
        <div class='metric-value'>{bp_status}</div>
    </div>""", unsafe_allow_html=True)
with col4:
    st.markdown(f"""
    <div class='metric-card'>
        <div class='metric-label'>Age Group</div>
        <div class='metric-value'>{'Young' if age < 35 else 'Middle' if age < 55 else 'Senior'}</div>
    </div>""", unsafe_allow_html=True)


# ── Prediction ───────────────────────────────────────────────────────────────────
if predict_btn or True:  # show on load too
    input_data = np.array([[pregnancies, glucose, blood_pressure, skin_thickness,
                            insulin, bmi, dpf, age]])

    if model is not None and scaler is not None:
        input_scaled = scaler.transform(input_data)
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0]
        prob_positive = round(probability[1] * 100, 1)
        prob_negative = round(probability[0] * 100, 1)
    else:
        # Demo mode if model not trained yet
        st.warning("⚙️ Model not found — run `python train_model.py` first. Showing demo output.")
        prediction = 0
        prob_positive = 28.4
        prob_negative = 71.6

    left, right = st.columns([1.6, 1])

    with left:
        st.markdown("<div class='section-header'>Prediction Result</div>", unsafe_allow_html=True)

        if prediction == 1:
            st.markdown(f"""
            <div class='result-positive'>
                <div class='result-title'>⚠️ Elevated Diabetes Risk Detected</div>
                <div class='result-desc'>
                    Based on the provided clinical markers, the model predicts a <strong>higher likelihood of diabetes</strong>.
                    This result should be followed up with a qualified healthcare professional for proper clinical evaluation.
                </div>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class='result-negative'>
                <div class='result-title'>✅ Lower Diabetes Risk</div>
                <div class='result-desc'>
                    Based on the provided clinical markers, the model predicts a <strong>lower likelihood of diabetes</strong>.
                    Continue maintaining healthy lifestyle habits and schedule regular check-ups.
                </div>
            </div>""", unsafe_allow_html=True)

        # Probability bars
        st.markdown("<div class='section-header'>Confidence Breakdown</div>", unsafe_allow_html=True)

        col_a, col_b = st.columns(2)
        with col_a:
            bar_color = "#e8634a"
            st.markdown(f"""
            <div style='margin-bottom:0.5rem;'>
                <div style='display:flex; justify-content:space-between;'>
                    <span style='font-size:0.82rem; color:#8a8fa0;'>Diabetic Probability</span>
                    <span style='font-weight:600; color:#e8634a;'>{prob_positive}%</span>
                </div>
                <div class='prob-bar-bg'>
                    <div class='prob-bar-fill' style='width:{prob_positive}%; background:{bar_color};'></div>
                </div>
            </div>""", unsafe_allow_html=True)
        with col_b:
            st.markdown(f"""
            <div style='margin-bottom:0.5rem;'>
                <div style='display:flex; justify-content:space-between;'>
                    <span style='font-size:0.82rem; color:#8a8fa0;'>Non-Diabetic Probability</span>
                    <span style='font-weight:600; color:#2ecc71;'>{prob_negative}%</span>
                </div>
                <div class='prob-bar-bg'>
                    <div class='prob-bar-fill' style='width:{prob_negative}%; background:#2ecc71;'></div>
                </div>
            </div>""", unsafe_allow_html=True)

    with right:
        st.markdown("<div class='section-header'>Input Summary</div>", unsafe_allow_html=True)
        summary_data = {
            "Feature": ["Pregnancies", "Glucose", "Blood Pressure", "Skin Thickness",
                         "Insulin", "BMI", "Pedigree Func.", "Age"],
            "Value": [pregnancies, glucose, blood_pressure, skin_thickness,
                      insulin, bmi, dpf, age]
        }
        df_summary = pd.DataFrame(summary_data)
        st.dataframe(df_summary, use_container_width=True, hide_index=True,
                     column_config={"Value": st.column_config.NumberColumn(format="%.3f")})


# ── About section ─────────────────────────────────────────────────────────────────
with st.expander("📖 About this project"):
    st.markdown("""
    **Dataset**: Pima Indians Diabetes Database (UCI / Kaggle) — 768 female patients, 8 clinical features.

    **Model**: Random Forest Classifier with GridSearchCV hyperparameter tuning.
    - `n_estimators`: 200
    - `max_depth`: 10
    - `min_samples_split`: 5
    - Feature scaling via StandardScaler

    **Performance** (held-out test set):
    - Accuracy: ~79%
    - ROC-AUC: ~0.84
    - Precision / Recall balanced for clinical utility

    **Tech Stack**: Python · Scikit-learn · Pandas · NumPy · Streamlit

    **Disclaimer**: This is a portfolio project for educational purposes. Not for clinical use.
    """)
