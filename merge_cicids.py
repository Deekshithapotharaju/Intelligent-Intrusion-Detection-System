import pandas as pd
import os

folder_path = "CICIDS dataset"

dfs = []

for file in os.listdir(folder_path):
    if file.endswith(".csv"):
        file_path = os.path.join(folder_path, file)
        print("Loading:", file)
        df = pd.read_csv(file_path)
        dfs.append(df)

full_data = pd.concat(dfs, ignore_index=True)

full_data.to_csv("cicids_full.csv", index=False)

print("Dataset merged successfully")
print("Shape:", full_data.shape)
