import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder

# Load merged dataset
df = pd.read_csv("cicids_full.csv")
# FIX column name spacing issue
df.columns = df.columns.str.strip()

print("Original shape:", df.shape)

# Replace infinite values
df.replace([np.inf, -np.inf], np.nan, inplace=True)

# Drop rows with NaN
df.dropna(inplace=True)

print("After cleaning:", df.shape)

# Remove non-useful columns
drop_cols = [
    "Flow ID", "Source IP", "Source Port",
    "Destination IP", "Destination Port", "Timestamp"
]

df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)
print(df.columns)

# Encode labels (Binary classification)
df["Label"] = df["Label"].apply(lambda x: 0 if x == "BENIGN" else 1)

# Separate features and label
X = df.drop("Label", axis=1)
y = df["Label"]

# Normalize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Save processed dataset
processed = pd.DataFrame(X_scaled, columns=X.columns)
processed["Label"] = y.values

processed.to_csv("cicids_processed.csv", index=False)

print("Preprocessing complete")

