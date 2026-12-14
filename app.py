import joblib
import pandas as pd
import streamlit as st


st.set_page_config(page_title="Heart Health Assessment", page_icon="❤️", layout="wide")

st.markdown(
    """
    <style>
    .block-container {max-width: 1060px; padding-top: 2rem; padding-bottom: 4rem;}
    [data-testid="stAppViewContainer"] {background:radial-gradient(ellipse at 8% 0%,rgba(20,184,166,.13),transparent 38%),linear-gradient(180deg,rgba(15,23,42,.025),transparent 35%);}
    .eyebrow {color:#0f9f91;font-weight:750;letter-spacing:.13em;text-transform:uppercase;font-size:.76rem;}
    .hero {border:1px solid rgba(20,184,166,.22);border-radius:22px;padding:26px 30px;background:linear-gradient(120deg,rgba(20,184,166,.12),rgba(20,184,166,.025));margin:12px 0 22px;}
    .hero p {font-size:1.04rem;opacity:.78;margin-bottom:0;}
    .form-panel {border:1px solid rgba(148,163,184,.25);border-radius:18px;padding:20px 24px;background:rgba(255,255,255,.025);}
    .info-card {border-left:3px solid #14b8a6;border-radius:5px 12px 12px 5px;padding:15px 17px;background:rgba(20,184,166,.08);font-size:.92rem;}
    [data-testid="stButton"] button {border-radius:12px;min-height:3rem;font-weight:700;}
    [data-testid="stForm"] {border:0;padding:0;}
    [data-testid="stSlider"] [role="slider"]:focus {outline:3px solid rgba(20,184,166,.45);}
    @media (max-width:700px) {.block-container{padding:1.2rem 1rem 2.5rem}.hero{padding:20px;border-radius:16px}}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="eyebrow">HEART HEALTH&nbsp;&nbsp; / &nbsp;&nbsp;PERSONAL SCREENING</div>', unsafe_allow_html=True)
st.markdown('<div class="hero">', unsafe_allow_html=True)
st.title("A clearer picture of your heart health")
st.markdown("<p>Share measurements from your health assessment to see a model generated estimate.</p>", unsafe_allow_html=True)
st.markdown("</div>", unsafe_allow_html=True)
st.caption("Educational screening only · Not a medical diagnosis or a substitute for care from a healthcare professional.")

with st.form("assessment"):
    st.markdown('<div class="form-panel">', unsafe_allow_html=True)
    st.subheader("01  ·  Personal details")
    st.caption("A few basic details help put the measurements in context.")
    left, right = st.columns(2)
    with left:
        age = st.slider("Age", 18, 100, 40, help="Age in years.")
        sex = st.selectbox("Sex", ["male", "female"])
        chest_pain = st.selectbox("Chest pain type", ["ATA", "NAP", "ASY", "TA"], help="Use the category recorded in your medical data.")
    with right:
        resting_bp = st.number_input("Resting blood pressure (mm Hg)", 80, 200, 120)
        cholesterol = st.number_input("Cholesterol (mg/dl)", 100, 600, 200)
        fasting_bs = st.selectbox("Fasting blood sugar above 120 mg/dl", [0, 1], format_func=lambda value: "Yes" if value else "No")

    st.divider()
    st.subheader("02  ·  Clinical measurements")
    st.caption("Use readings from a recent assessment when available.")
    left, right = st.columns(2)
    with left:
        resting_ecg = st.selectbox("Resting ECG", ["normal", "ST-T wave abnormality", "left ventricular hypertrophy"])
        max_hr = st.number_input("Maximum heart rate achieved (bpm)", 60, 220, 150)
        exercise_angina = st.selectbox("Exercise-induced angina", ["yes", "no"])
    with right:
        st_slope = st.selectbox("ST segment slope", ["upsloping", "flat", "downsloping"])
        oldpeak = st.number_input("Oldpeak", 0.0, 6.0, 1.0, step=0.1, help="ST depression measured during exercise relative to rest.")
        st.markdown('<div class="info-card">Use values from a recent clinical assessment where possible.</div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)
    st.write("")
    submitted = st.form_submit_button("Generate my estimate", type="primary", use_container_width=True)

if submitted:
    try:
        model = joblib.load("logistic_heart.pkl")
        scaler = joblib.load("scaler.pkl")
        expected_columns = joblib.load("columns.pkl")
        input_data = pd.DataFrame({
            "age": [age], "sex": [sex], "chest_pain": [chest_pain],
            "resting_bp": [resting_bp], "cholesterol": [cholesterol],
            "fasting_bs": [fasting_bs], "resting_ecg": [resting_ecg],
            "max_hr": [max_hr], "exercise_angina": [exercise_angina],
            "st_slope": [st_slope], "oldpeak": [oldpeak],
        })
        for column in expected_columns:
            if column not in input_data.columns:
                input_data[column] = 0
        scaled_input = scaler.transform(input_data[expected_columns])
        prediction = model.predict(scaled_input)[0]
        st.subheader("Your screening result")
        if prediction == 1:
            st.warning("The information you entered matches patterns the model associates with heart disease. This is not a diagnosis. Please discuss the result with a healthcare professional.")
        else:
            st.success("Based on the information entered, the model did not flag a higher likelihood of heart disease.")
            st.caption("This result cannot confirm that your heart is healthy or rule out heart disease. If you have symptoms or concerns, contact a healthcare professional.")
    except FileNotFoundError as error:
        st.error(f"A required model file is missing: {error.filename}. Please restore the model artifacts before using the assessment.")
    except Exception as error:
        st.error(f"The estimate could not be generated. Check the model files and input configuration. Details: {error}")
