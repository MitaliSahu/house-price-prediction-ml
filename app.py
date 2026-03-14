# app.py
import streamlit as st
import joblib
import pandas as pd
import numpy as np

st.set_page_config(page_title="House Price Predictor", layout="centered")
st.title("🏠 House Price Prediction (Kaggle dataset)")
st.write("Enter house features on the left (sidebar) and click **Predict**. Model: RandomForestRegressor.")

# Load model + metadata
pipeline = joblib.load("house_price_pipeline.pkl")
features = joblib.load("model_features.pkl")
medians = joblib.load("model_medians.pkl")

st.sidebar.header("House features (inputs)")

# Build input form in sidebar
user_data = {}
for f in features:
    default = medians.get(f, 0.0)
    if float(default).is_integer():
        # Use int type for value and step
        value = int(default)
        step = 1
        fmt = "%d"
    else:
        # Use float type for value and step
        value = float(default)
        step = 0.1
        fmt = "%.2f"

    user_data[f] = st.sidebar.number_input(label=f, value=value, step=step, format=fmt)

if st.sidebar.button("Predict"):
    X_new = pd.DataFrame([user_data], columns=features)
    try:
        pred = pipeline.predict(X_new)[0]
        st.success(f"Estimated Sale Price: ${pred:,.2f}")
    except Exception as e:
        st.error("Prediction failed: " + str(e))

st.markdown("---")
st.subheader("Model info & top feature importances")
try:
    importances = pipeline.named_steps['model'].feature_importances_
    fi_df = pd.DataFrame({"feature": features, "importance": importances})
    fi_df = fi_df.sort_values("importance", ascending=False).reset_index(drop=True)
    st.table(fi_df.head(10))
except Exception:
    st.write("Feature importances not available.")

st.caption("Note: This is a demo model trained on a subset of features from Kaggle 'train.csv'.")


