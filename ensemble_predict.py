print("Starting Weighted Ensemble Model Evaluation...")

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report,
    confusion_matrix
)

from tensorflow.keras.models import load_model

# --------------------------------------------------
# 1. Load dataset
# --------------------------------------------------
df = pd.read_csv("cicids_processed.csv")
df.columns = df.columns.str.strip()

X = df.drop("Label", axis=1)
y = df["Label"]

print("Dataset loaded successfully")
print("Total samples :", X.shape[0])
print("Total features:", X.shape[1])

# --------------------------------------------------
# 2. Same train-test split used before
# --------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Train-test split completed")

# --------------------------------------------------
# 3. Load scaler for CNN and LSTM
# --------------------------------------------------
scaler = joblib.load("scaler.pkl")
X_test_scaled = scaler.transform(X_test)

# Reshape for deep learning models
X_test_dl = X_test_scaled.reshape(X_test_scaled.shape[0], X_test_scaled.shape[1], 1)

print("Test data scaled and reshaped for CNN/LSTM")

# --------------------------------------------------
# 4. Load trained models
# --------------------------------------------------
rf_model = joblib.load("rf_model.pkl")
cnn_model = load_model("cnn_model.h5")
lstm_model = load_model("lstm_model.h5")

print("All models loaded successfully")

# --------------------------------------------------
# 5. Get probability predictions
# --------------------------------------------------
# RF probability
rf_prob = rf_model.predict_proba(X_test)[:, 1]

# CNN probability
cnn_prob = cnn_model.predict(X_test_dl).flatten()

# LSTM probability
lstm_prob = lstm_model.predict(X_test_dl).flatten()

print("Probability predictions generated from all models")

# --------------------------------------------------
# 6. Weighted soft voting
# --------------------------------------------------
w_rf = 0.50
w_cnn = 0.30
w_lstm = 0.20

ensemble_prob = (
    (w_rf * rf_prob) +
    (w_cnn * cnn_prob) +
    (w_lstm * lstm_prob)
) / (w_rf + w_cnn + w_lstm)

# Final threshold for ensemble
ensemble_threshold = 0.55
ensemble_pred = (ensemble_prob >= ensemble_threshold).astype(int)

print(f"Using weights -> RF: {w_rf}, CNN: {w_cnn}, LSTM: {w_lstm}")
print(f"Using ensemble threshold -> {ensemble_threshold}")

# --------------------------------------------------
# 7. Evaluation
# --------------------------------------------------
acc = accuracy_score(y_test, ensemble_pred)
prec = precision_score(y_test, ensemble_pred, zero_division=0)
rec = recall_score(y_test, ensemble_pred, zero_division=0)
f1 = f1_score(y_test, ensemble_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, ensemble_prob)

print("\nWeighted Ensemble Evaluation:")
print(f"Accuracy  : {acc:.4f}")
print(f"Precision : {prec:.4f}")
print(f"Recall    : {rec:.4f}")
print(f"F1 Score  : {f1:.4f}")
print(f"ROC-AUC   : {roc_auc:.4f}")

print("\nWeighted Ensemble Classification Report:\n")
print(classification_report(y_test, ensemble_pred, zero_division=0))

cm = confusion_matrix(y_test, ensemble_pred)
print("Weighted Ensemble Confusion Matrix:\n", cm)

# --------------------------------------------------
# 8. Confusion matrix plot
# --------------------------------------------------
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Weighted Ensemble Confusion Matrix")
plt.tight_layout()
plt.show()

print("Weighted Ensemble Evaluation Completed Successfully!")