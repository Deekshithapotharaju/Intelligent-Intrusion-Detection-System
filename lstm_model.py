print("Starting LSTM model training...")

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)
from sklearn.utils.class_weight import compute_class_weight

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# Load data
df = pd.read_csv("cicids_processed.csv")
df.columns = df.columns.str.strip()

# Split features and label
print("Separating features and label...")
X = df.drop("Label", axis=1)
y = df["Label"]

print("Total samples:", X.shape[0])
print("Total features:", X.shape[1])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Load scaler
print("Loading existing scaler...")
scaler = joblib.load("scaler.pkl")
X_train = scaler.transform(X_train)
X_test = scaler.transform(X_test)
print("Feature scaling done using saved scaler")

# Compute class weights
classes = np.unique(y_train)
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)
class_weight_dict = dict(zip(classes, class_weights))
print("Class weights:", class_weight_dict)

# Reshape for LSTM
print("Reshaping data for LSTM input...")
X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)
print("Reshaping completed")

# Build LSTM model
print("Building LSTM model...")
model = Sequential([
    Input(shape=(X_train.shape[1], 1)),
    LSTM(64, return_sequences=True),
    Dropout(0.3),

    LSTM(64),
    Dropout(0.3),

    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer=Adam(learning_rate=0.0005),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print("LSTM model built successfully")
model.summary()

# Callbacks
early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    "lstm_model.h5",
    monitor='val_loss',
    save_best_only=True,
    mode='min'
)

# Train LSTM
print("Training LSTM model...")
history = model.fit(
    X_train, y_train,
    epochs=20,
    batch_size=256,
    validation_split=0.2,
    class_weight=class_weight_dict,
    callbacks=[early_stopping, checkpoint],
    verbose=1
)
print("LSTM training completed")

# Evaluation
print("Evaluating LSTM model...")
y_pred_prob = model.predict(X_test).flatten()
y_pred = (y_pred_prob >= 0.55).astype(int)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, zero_division=0)
rec = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_pred_prob)

print("\nLSTM Evaluation:")
print(f"Accuracy  : {acc:.4f}")
print(f"Precision : {prec:.4f}")
print(f"Recall    : {rec:.4f}")
print(f"F1 Score  : {f1:.4f}")
print(f"ROC-AUC   : {roc_auc:.4f}")

print("\nLSTM Classification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("LSTM Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

print("LSTM Model Execution Completed Successfully!")
print("LSTM model saved as lstm_model.h5")