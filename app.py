import streamlit as st
import joblib
import numpy as np
import plotly.graph_objects as go
import pandas as pd

# ================= PAGE CONFIG =================
st.set_page_config(layout="wide", page_title="AI Heart Risk System")

# ================= STYLING =================
st.markdown("""
<style>
html, body, .stApp {
    background: linear-gradient(135deg, #000000, #0c0c0c, #1a0000);
    color: white;
}

.block-container {
    padding: 2rem 4rem;
}

.stButton>button {
    background: linear-gradient(90deg, #ff0000, #ff4d4d);
    border-radius: 10px;
    border: none;
    color: white;
    font-weight: bold;
    padding: 0.6rem 2rem;
}

input {
    background-color: #111 !important;
    color: white !important;
    border-radius: 8px !important;
}
</style>
""", unsafe_allow_html=True)

# ================= LOAD ARTIFACTS =================
model = joblib.load("rf_heart_model.pkl")
scaler = joblib.load("scaler.pkl")
features = joblib.load("feature_names.pkl")
healthy_defaults = joblib.load("healthy_defaults.pkl")
highrisk_defaults = joblib.load("highrisk_defaults.pkl")

# ================= HEADER =================
st.title("AI-Powered Heart Risk Intelligence")
st.caption("Random Forest Clinical Decision Support System")

# ================= BASELINE SWITCH =================
profile_type = st.radio(
    "Baseline Profile",
    ["Healthy Profile", "High Risk Profile"],
    horizontal=True
)

defaults = healthy_defaults if profile_type == "Healthy Profile" else highrisk_defaults

# ================= INPUT SECTION =================
st.subheader("Clinical Parameters")

inputs_dict = {}
col1, col2, col3 = st.columns(3)

with col1:
    inputs_dict["age"] = st.number_input("Age", value=int(defaults["age"]), step=1)

    sex_label = st.selectbox(
        "Sex",
        ["Female", "Male"],
        index=int(defaults["sex"])
    )
    inputs_dict["sex"] = 1 if sex_label == "Male" else 0

    inputs_dict["cp"] = st.selectbox(
        "Chest Pain Type",
        [0, 1, 2, 3],
        index=int(defaults["cp"])
    )

    inputs_dict["trestbps"] = st.number_input(
        "Resting Blood Pressure",
        value=int(defaults["trestbps"]),
        step=5
    )

with col2:
    inputs_dict["chol"] = st.number_input(
        "Cholesterol",
        value=int(defaults["chol"]),
        step=5
    )

    inputs_dict["fbs"] = st.selectbox(
        "Fasting Blood Sugar > 120",
        [0, 1],
        index=int(defaults["fbs"])
    )

    inputs_dict["restecg"] = st.selectbox(
        "Resting ECG",
        [0, 1, 2],
        index=int(defaults["restecg"])
    )

    inputs_dict["thalach"] = st.number_input(
        "Max Heart Rate Achieved",
        value=int(defaults["thalach"]),
        step=5
    )

with col3:
    inputs_dict["exang"] = st.selectbox(
        "Exercise Induced Angina",
        [0, 1],
        index=int(defaults["exang"])
    )

    inputs_dict["oldpeak"] = st.number_input(
        "ST Depression",
        value=int(defaults["oldpeak"]),
        step=1
    )

    inputs_dict["slope"] = st.selectbox(
        "Slope of ST Segment",
        [0, 1, 2],
        index=int(defaults["slope"])
    )

    inputs_dict["ca"] = st.selectbox(
        "Number of Major Vessels",
        [0, 1, 2, 3, 4],
        index=int(defaults["ca"])
    )

    inputs_dict["thal"] = st.selectbox(
        "Thalassemia",
        [0, 1, 2, 3],
        index=int(defaults["thal"])
    )

# ================= PREDICTION =================
if st.button("Run AI Risk Analysis"):

    input_data = np.array([inputs_dict[f] for f in features]).reshape(1, -1)
    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]
    risk_percent = probability * 100

    st.subheader("Risk Analysis")

    colA, colB = st.columns([1, 1])

    with colA:
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=risk_percent,
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#ff4d4d"}
            }
        ))

        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            font={"color": "white"}
        )

        st.plotly_chart(fig, use_container_width=True)

    with colB:
        if risk_percent >= 70:
            st.error("High Risk — Immediate medical consultation recommended.")
        elif risk_percent >= 40:
            st.warning("Moderate Risk — Further evaluation advised.")
        else:
            st.success("Low Risk — Cardiovascular profile appears stable.")

        st.write(
            f"The model estimates a **{risk_percent:.2f}% probability** "
            "of heart disease based on the provided parameters."
        )

    # ================= FEATURE IMPORTANCE =================
    st.subheader("Model Feature Importance")

    importance_df = pd.DataFrame({
        "Feature": features,
        "Importance": model.feature_importances_
    }).sort_values(by="Importance", ascending=False)

    fig_bar = go.Figure(go.Bar(
        x=importance_df["Importance"],
        y=importance_df["Feature"],
        orientation="h",
        marker=dict(color="#ff4d4d")
    ))

    fig_bar.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="white")
    )

    st.plotly_chart(fig_bar, use_container_width=True)