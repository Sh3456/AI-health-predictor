from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "model"


st.set_page_config(
    page_title="Heart Health Predictor",
    page_icon="🫀",
    layout="wide",
)

st.markdown(
    """
    <style>
        .block-container { max-width: 1080px; padding-top: 2rem; }
        div[data-testid="stMetric"] {
            background: #f5f8fc;
            border: 1px solid #e1e9f2;
            padding: 1rem;
            border-radius: 14px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model_files():
    """Load the model artifacts once for the Streamlit process."""
    paths = {
        "model": MODEL_DIR / "KNN_heart.pkl",
        "scaler": MODEL_DIR / "scaler.pkl",
        "columns": MODEL_DIR / "columns.pkl",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing model file(s): " + ", ".join(missing))

    model = joblib.load(paths["model"])
    scaler = joblib.load(paths["scaler"])
    columns = list(joblib.load(paths["columns"]))
    return model, scaler, columns


def make_model_row(values, columns):
    """Convert the form's original fields to the model's saved one-hot schema."""
    numeric_fields = ("Age", "RestingBP", "Cholesterol", "FastingBS", "MaxHR", "Oldpeak")
    missing_numeric = [name for name in numeric_fields if name not in columns]
    if missing_numeric:
        raise ValueError(
            "The saved columns file does not contain the expected features: "
            + ", ".join(missing_numeric)
        )

    row = {name: 0 for name in columns}
    for name in numeric_fields:
        row[name] = values[name]

    # The training data used drop-first one-hot encoding. The omitted baseline
    # categories are Female, ASY, LVH, N, and Down, so they remain all-zero.
    selected_categories = {
        "Sex": "Sex_M" if values["Sex"] == "Male" else None,
        "ChestPainType": {
            "Atypical angina": "ChestPainType_ATA",
            "Non-anginal pain": "ChestPainType_NAP",
            "Typical angina": "ChestPainType_TA",
            "Asymptomatic": None,
        }[values["ChestPainType"]],
        "RestingECG": {
            "Normal": "RestingECG_Normal",
            "ST-T wave abnormality": "RestingECG_ST",
            "Left ventricular hypertrophy": None,
        }[values["RestingECG"]],
        "ExerciseAngina": "ExerciseAngina_Y" if values["ExerciseAngina"] == "Yes" else None,
        "ST_Slope": {
            "Flat": "ST_Slope_Flat",
            "Up": "ST_Slope_Up",
            "Down": None,
        }[values["ST_Slope"]],
    }

    for feature in selected_categories.values():
        if feature is not None:
            if feature not in row:
                raise ValueError(f"Expected encoded feature {feature!r} was not found in columns.pkl.")
            row[feature] = 1

    return pd.DataFrame([[row[name] for name in columns]], columns=columns)


def is_positive_label(label):
    return str(label).strip().casefold() in {"1", "true", "yes", "positive", "heart disease"}


st.title("🫀 Heart Health Predictor")
st.write(
    "Enter the health measurements below to see the output from your saved KNN model."
)

with st.sidebar:
    st.subheader("About this app")
    st.write(
        "This app prepares the 11 patient inputs, applies the saved scaler, and sends "
        "the result to your KNN classifier."
    )
    st.caption("Model output is for learning and demonstration. It is not a medical diagnosis.")

with st.form("heart_health_form"):
    st.subheader("Patient information")
    left, right = st.columns(2)

    with left:
        age = st.number_input("Age", min_value=18, max_value=100, value=50, step=1, format="%d")
        sex = st.selectbox("Sex", ["Female", "Male"])
        resting_bp = st.number_input(
            "Resting blood pressure (mmHg)", min_value=0, max_value=300, value=120, step=1
        )
        cholesterol = st.number_input(
            "Cholesterol (mg/dL)", min_value=0, max_value=700, value=200, step=1
        )
        fasting_bs = st.selectbox(
            "Fasting blood sugar above 120 mg/dL?", ["No", "Yes"]
        )
        max_hr = st.number_input(
            "Maximum heart rate", min_value=50, max_value=250, value=150, step=1
        )

    with right:
        chest_pain_type = st.selectbox(
            "Chest pain type",
            ["Asymptomatic", "Atypical angina", "Non-anginal pain", "Typical angina"],
            help="Choose the category used by the dataset that trained this model.",
        )
        resting_ecg = st.selectbox(
            "Resting ECG",
            ["Normal", "ST-T wave abnormality", "Left ventricular hypertrophy"],
        )
        exercise_angina = st.selectbox("Exercise-induced angina?", ["No", "Yes"])
        oldpeak = st.number_input(
            "ST depression (Oldpeak)", min_value=-5.0, max_value=10.0, value=0.0, step=0.1
        )
        st_slope = st.selectbox("ST slope", ["Up", "Flat", "Down"])

    submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

if submitted:
    try:
        model, scaler, columns = load_model_files()
        values = {
            "Age": age,
            "RestingBP": resting_bp,
            "Cholesterol": cholesterol,
            "FastingBS": int(fasting_bs == "Yes"),
            "MaxHR": max_hr,
            "Oldpeak": oldpeak,
            "Sex": sex,
            "ChestPainType": chest_pain_type,
            "RestingECG": resting_ecg,
            "ExerciseAngina": exercise_angina,
            "ST_Slope": st_slope,
        }

        model_input = make_model_row(values, columns)
        scaled_input = scaler.transform(model_input)
        prediction = model.predict(scaled_input)[0]

        classes = list(getattr(model, "classes_", []))
        positive_index = next(
            (index for index, label in enumerate(classes) if is_positive_label(label)), None
        )
        positive_prediction = is_positive_label(prediction)

        st.divider()
        st.subheader("Model result")
        if positive_prediction:
            st.error("The model predicted the heart disease class.")
        elif classes:
            st.success("The model predicted the no heart disease class.")
        else:
            st.info(f"Predicted class: {prediction}")

        if positive_index is not None and hasattr(model, "predict_proba"):
            probability = float(model.predict_proba(scaled_input)[0][positive_index])
            st.metric("Model estimate for the heart disease class", f"{probability:.1%}")
            st.progress(probability)

        st.caption("This result reflects the saved model and its training data; it is not a diagnosis.")
    except Exception as exc:
        st.error("The prediction could not be completed.")
        st.code(f"{type(exc).__name__}: {exc}")
