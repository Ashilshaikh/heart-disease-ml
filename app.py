import joblib
import pandas as pd
import streamlit as st


st.set_page_config(page_title="Heart Health Assessment", page_icon="♥️", layout="wide")

st.markdown(
    """
    <style>
    .block-container {max-width: 1080px; padding-top: 2.2rem; padding-bottom: 3rem;}
    [data-testid="stAppViewContainer"] {background: radial-gradient(ellipse at 10% 0%, rgba(20,184,166,.12), transparent 38%);}
    .eyebrow {color:#14b8a6; font-weight:700; letter-spacing:.12em; text-transform:uppercase; font-size:.78rem;}
    .info-card {border:1px solid rgba(148,163,184,.28); border-radius:16px; padding:18px 20px; background:rgba(148,163,184,.07);}
    [data-testid="stButton"] button {border-radius:10px; min-height:2.8rem; font-weight:650;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="eyebrow">Heart health · Risk screening</div>', unsafe_allow_html=True)
st.title("Understand your heart health")
st.write("Enter the health measurements below to generate a model estimate.")
st.info("This tool is for educational screening only. It cannot diagnose heart disease or replace advice from a qualified clinician.")

with st.form("assessment"):
    st.subheader("About you")
    left, right = st.columns(2)
    with left:
        age = st.slider("Age", 18, 100, 40, help="Age in years.")
        sex = st.selectbox("Sex", ["male", "female"])
        chest_pain = st.selectbox("Chest pain type", ["ATA", "NAP", "ASY", "TA"], help="Use the category recorded in your medical data.")
    with right:
        resting_bp = st.number_input("Resting blood pressure (mm Hg)", 80, 200, 120)
        cholesterol = st.number_input("Cholesterol (mg/dl)", 100, 600, 200)
        fasting_bs = st.selectbox("Fasting blood sugar above 120 mg/dl", [0, 1], format_func=lambda value: "Yes" if value else "No")

    st.subheader("Test measurements")
    left, right = st.columns(2)
    with left:
        resting_ecg = st.selectbox("Resting ECG", ["normal", "ST-T wave abnormality", "left ventricular hypertrophy"])
        max_hr = st.number_input("Maximum heart rate achieved (bpm)", 60, 220, 150)
        exercise_angina = st.selectbox("Exercise-induced angina", ["yes", "no"])
    with right:
        st_slope = st.selectbox("ST segment slope", ["upsloping", "flat", "downsloping"])
        oldpeak = st.number_input("Oldpeak", 0.0, 6.0, 1.0, step=0.1, help="ST depression measured during exercise relative to rest.")
        st.markdown('<div class="info-card">Use values from a recent clinical assessment where possible.</div>', unsafe_allow_html=True)

    submitted = st.form_submit_button("Estimate risk", type="primary", use_container_width=True)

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
        st.subheader("Your estimate")
        if prediction == 1:
            st.warning("The model indicates an elevated likelihood of heart disease. Discuss these results with a healthcare professional.")
        else:
            st.success("The model did not indicate elevated likelihood based on these inputs. This result does not rule out heart disease.")
    except FileNotFoundError as error:
        st.error(f"A required model file is missing: {error.filename}. Please restore the model artifacts before using the assessment.")
    except Exception as error:
        st.error(f"The estimate could not be generated. Check the model files and input configuration. Details: {error}")
