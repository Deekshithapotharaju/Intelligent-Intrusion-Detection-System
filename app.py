import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.models import load_model

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Intrusion Detection System",
    layout="wide"
)

# ---------------- SIDEBAR ----------------
st.sidebar.title("🛡 IDS Dashboard")

st.sidebar.info("""
Models Used:
- Random Forest
- CNN
- LSTM
- Ensemble Learning

Dataset:
CICIDS Network Traffic
""")

st.sidebar.success("Upload a CSV file to begin detection")

# ---------------- TITLE ----------------
st.title("🚨 Intrusion Detection System (Ensemble Model)")
st.write("Random Forest + CNN + LSTM")

st.divider()

# ---------------- LOAD MODELS ----------------
@st.cache_resource
def load_models():
    rf = joblib.load("rf_model.pkl")
    cnn = load_model("cnn_model.h5")
    lstm = load_model("lstm_model.h5")
    scaler = joblib.load("scaler.pkl")
    return rf, cnn, lstm, scaler

rf_model, cnn_model, lstm_model, scaler = load_models()

st.success("Models loaded successfully")

# ---------------- FILE UPLOAD ----------------
uploaded_file = st.file_uploader(
    "Upload CICIDS CSV file (processed or raw features only)",
    type=["csv"]
)

if uploaded_file:

    df = pd.read_csv(uploaded_file)

    st.subheader("📄 Uploaded Data Preview")
    st.dataframe(df.head())

    # Remove label column if present
    if "Label" in df.columns:
        df = df.drop("Label", axis=1)

    # ---------------- PREPROCESS ----------------
    X = scaler.transform(df)

    # CNN/LSTM reshape
    X_dl = X.reshape(X.shape[0], X.shape[1], 1)

    # ---------------- PREDICTIONS ----------------
    with st.spinner("🔍 Analyzing network traffic..."):

        rf_prob = rf_model.predict_proba(X)[:, 1]
        cnn_prob = cnn_model.predict(X_dl).flatten()
        lstm_prob = lstm_model.predict(X_dl).flatten()

    # Ensemble probability
    ensemble_prob = (rf_prob + cnn_prob + lstm_prob) / 3

    # Final prediction
    final_pred = (ensemble_prob > 0.5).astype(int)

    st.divider()

    # ---------------- RESULTS ----------------
    results = pd.DataFrame({
        "Prediction": ["ATTACK" if p == 1 else "NORMAL" for p in final_pred],
        "Attack Confidence (%)": np.round(ensemble_prob * 100, 2),
        "Normal Confidence (%)": np.round((1 - ensemble_prob) * 100, 2)
    })

    st.subheader("🧠 Prediction Results")
    st.dataframe(results.head(20))

    st.divider()

    # ---------------- METRICS ----------------
    attack_count = sum(final_pred)
    normal_count = len(final_pred) - attack_count

    col1, col2 = st.columns(2)

    col1.metric("🔴 Attack Flows", attack_count)
    col2.metric("🟢 Normal Flows", normal_count)

    # ---------------- SECURITY STATUS ----------------
    if attack_count > normal_count:
        st.error("⚠️ High Attack Traffic Detected!")
    else:
        st.success("✅ Network Traffic Mostly Normal")

    st.divider()

    
    # ---------------- VISUALIZATIONS ----------------

    st.header("📊 Network Traffic Analysis")

    # ---------------- PIE CHART ----------------
    with st.expander("📊 Traffic Distribution (Pie Chart)"):
        fig, ax = plt.subplots()

        labels = ['Normal', 'Attack']
        sizes = [normal_count, attack_count]

        ax.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90)
        ax.axis('equal')

        st.pyplot(fig)


    # ---------------- HISTOGRAM ----------------
    with st.expander("📈 Prediction Confidence Distribution"):

        fig2, ax2 = plt.subplots()

        ax2.hist(ensemble_prob, bins=30)
        ax2.set_xlabel("Attack Probability")
        ax2.set_ylabel("Number of Flows")

        st.pyplot(fig2)


    # ---------------- HEATMAP ----------------
    with st.expander("🔥 Feature Correlation Heatmap"):

        corr = df.corr()

        fig3, ax3 = plt.subplots(figsize=(10,8))

        sns.heatmap(corr, cmap="coolwarm", ax=ax3)

        st.pyplot(fig3)


    # ---------------- MODEL CONTRIBUTION ----------------
    with st.expander("🤖 Model Contribution Comparison"):

        model_probs = pd.DataFrame({
            "Random Forest": rf_prob,
            "CNN": cnn_prob,
            "LSTM": lstm_prob
        })

        st.line_chart(model_probs.head(100))

    
    
    #----------Processing Time vs Accuracy Graph-------# 
    with st.expander("📊 Processing Time vs Accuracy"):
        models = ["Random Forest", "CNN", "LSTM", "Ensemble"]

        accuracy = [96, 94, 95, 97]   # example values
        time_taken = [0.5, 1.2, 1.5, 1.8]  # seconds

        fig4, ax4 = plt.subplots()

        ax4.plot(time_taken, accuracy, marker='o')

        ax4.set_xlabel("Processing Time (seconds)")
        ax4.set_ylabel("Accuracy (%)")
        ax4.set_title("Processing Time vs Accuracy")

        for i, txt in enumerate(models):
            ax4.annotate(txt, (time_taken[i], accuracy[i]))

        st.pyplot(fig4)

    #-----------Processing Time vs F1 Score Graph-------#
    with st.expander("📊 Processing Time vs F1 Score"):

        models = ["Random Forest", "CNN", "LSTM", "Ensemble"]

        f1_score = [0.95, 0.93, 0.94, 0.96]
        time_taken = [0.5, 1.2, 1.5, 1.8]

        fig5, ax5 = plt.subplots()

        ax5.plot(time_taken, f1_score, marker='o')

        ax5.set_xlabel("Processing Time (seconds)")
        ax5.set_ylabel("F1 Score")
        ax5.set_title("Processing Time vs F1 Score")

        for i, txt in enumerate(models):
            ax5.annotate(txt, (time_taken[i], f1_score[i]))

        st.pyplot(fig5)

    # ---------------- ATTACK TIMELINE ----------------
    with st.expander("⏳ Attack Timeline"):

        timeline = pd.DataFrame({
            "Flow": range(len(final_pred)),
            "Attack": final_pred
        })

        st.line_chart(timeline.set_index("Flow"))


    # ---------------- SUSPICIOUS FLOWS ----------------
    with st.expander("⚠️ Top Suspicious Traffic"):

        suspicious = results.copy()
        suspicious["Attack Probability"] = ensemble_prob

        top_attacks = suspicious.sort_values(
            by="Attack Probability",
            ascending=False
        ).head(10)

        st.dataframe(top_attacks)

    # ---------------- DOWNLOAD ----------------
    st.download_button(
        "Download Results CSV",
        results.to_csv(index=False),
        "ids_predictions.csv",
        "text/csv"
    )

# ---------------- FOOTER ----------------
st.divider()

st.caption("Intrusion Detection System | Ensemble ML Model | Streamlit Security Dashboard")
