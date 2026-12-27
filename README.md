
# Heart Health Predictor

A Streamlit app that uses a saved K-Nearest Neighbors (KNN) model to predict a heart disease class from patient measurements.

## Project files

The app expects the model files in a `model` subfolder:

```text
heart-health-predictor/
├── app.py
├── requirements.txt
└── model/
    ├── KNN_heart.pkl
    ├── scaler.pkl
    └── columns.pkl
